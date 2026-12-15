//! Small deterministic reference circuit. The only observations crossing
//! this boundary are sensory spikes, a forced motor spike and scalar feedback.
//! No token identifiers, targets, sequence windows or episode records.
use crate::{BrainError, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Left,
    Right,
}

impl Action {
    pub fn opposite(self) -> Self {
        match self {
            Self::Left => Self::Right,
            Self::Right => Self::Left,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct MotorSynapse {
    weight: f32,
    eligibility: f32,
}

#[derive(Clone, Default)]
struct Cell {
    voltage: f32,
    fired: bool,
    exposed: bool,
    outgoing: [MotorSynapse; 2],
}

pub struct Circuit {
    // Rows are sensory axons. One signed connection per hidden neuron.
    wiring: Vec<Vec<i8>>,
    hidden: Vec<Cell>,
}

impl Circuit {
    /// Build independent excitatory (+1) and inhibitory (-1) connections.
    pub fn new(inputs: usize, cells: usize, mut excitatory: impl FnMut() -> bool) -> Result<Self> {
        if inputs == 0 || cells == 0 {
            return Err(BrainError::InvalidConfig(
                "Circuit dimensions must be positive".into(),
            ));
        }
        Ok(Self {
            wiring: (0..inputs)
                .map(|_| {
                    (0..cells)
                        .map(|_| if excitatory() { 1 } else { -1 })
                        .collect()
                })
                .collect(),
            hidden: vec![Cell::default(); cells],
        })
    }

    /// Retain wiring, motor weights and exposure bits across episodes.
    pub fn reset(&mut self) {
        for cell in &mut self.hidden {
            cell.voltage = 0.0;
            cell.fired = false;
            for edge in &mut cell.outgoing {
                edge.eligibility = 0.0;
            }
        }
    }

    /// One discrete leaky integrate-and-fire step. An empty slice is a quiet tick.
    pub fn step(&mut self, pulses: &[usize]) -> Result<()> {
        if pulses.iter().any(|&i| i >= self.wiring.len()) {
            return Err(BrainError::InvalidConfig("Unknown sensory channel".into()));
        }
        for cell in &mut self.hidden {
            cell.voltage *= 0.8;
            for edge in &mut cell.outgoing {
                edge.eligibility *= 0.9;
            }
        }
        for &i in pulses {
            for (cell, &current) in self.hidden.iter_mut().zip(&self.wiring[i]) {
                cell.voltage += f32::from(current);
            }
        }
        for cell in &mut self.hidden {
            cell.fired = cell.voltage >= 8.0;
            if cell.fired {
                cell.voltage = 0.0;
            }
        }
        Ok(())
    }

    /// Mutual inhibition. Fire only when the net signal is strong relative
    /// to the active population. A negative weight inhibits that motor.
    pub fn response(&self) -> Option<Action> {
        self.motor_choice(0.2)
    }

    /// Diagnostic only. Discard the minimum margin, still rejecting ties.
    pub fn direction(&self) -> Option<Action> {
        self.motor_choice(0.0)
    }

    /// Experimental recognition gate. Compare support in currently firing
    /// cells with background exposure across the entire hidden population.
    pub fn familiar_response(&self) -> Option<Action> {
        let mut exposed = 0usize;
        let mut active = 0usize;
        let mut overlap = 0usize;
        for cell in &self.hidden {
            exposed += usize::from(cell.exposed);
            active += usize::from(cell.fired);
            overlap += usize::from(cell.fired && cell.exposed);
        }
        let baseline = exposed as f64 / self.hidden.len() as f64;
        if overlap as f64 > (1.0 + baseline) * 0.5 * active as f64 {
            self.direction()
        } else {
            None
        }
    }

    fn motor_choice(&self, margin: f32) -> Option<Action> {
        let mut drive = 0.0;
        let mut active = 0;
        for cell in self.hidden.iter().filter(|x| x.fired) {
            drive += cell.outgoing[0].weight - cell.outgoing[1].weight;
            active += 1;
        }
        if drive.abs() <= margin * active as f32 {
            None
        } else if drive > 0.0 {
            Some(Action::Left)
        } else {
            Some(Action::Right)
        }
    }

    /// Force one exploratory action. Only coincident pre/post spikes tag an edge.
    pub fn act(&mut self, motor: Action) {
        for cell in self.hidden.iter_mut().filter(|x| x.fired) {
            cell.outgoing[motor as usize].eligibility = 1.0;
        }
    }

    /// A feedback event consumes the pending credit, even when neutral.
    pub fn feedback(&mut self, reward: f32) -> Result<()> {
        if !(-1.0..=1.0).contains(&reward) {
            return Err(BrainError::InvalidConfig(
                "Reward must be in [-1, 1]".into(),
            ));
        }
        for cell in &mut self.hidden {
            for edge in &mut cell.outgoing {
                cell.exposed |= edge.eligibility > 0.0 && reward != 0.0;
                edge.weight = (edge.weight + reward * edge.eligibility).clamp(-16.0, 16.0);
                edge.eligibility = 0.0;
            }
        }
        Ok(())
    }

    /// Optional second transfer for the familiarity diagnostic only.
    pub fn copy_exposure_from(&mut self, other: &Self) -> Result<()> {
        if self.wiring != other.wiring {
            return Err(BrainError::InvalidConfig("Circuit wiring mismatch".into()));
        }
        for (dst, src) in self.hidden.iter_mut().zip(&other.hidden) {
            dst.exposed = src.exposed;
        }
        Ok(())
    }

    /// Transfer motor weights without exposure bits or transient activity.
    pub fn copy_weights_from(&mut self, other: &Self) -> Result<()> {
        if self.wiring != other.wiring {
            return Err(BrainError::InvalidConfig("Circuit wiring mismatch".into()));
        }
        self.reset();
        for (dst, src) in self.hidden.iter_mut().zip(&other.hidden) {
            dst.exposed = false;
            for (a, b) in dst.outgoing.iter_mut().zip(src.outgoing) {
                a.weight = b.weight;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spikes_need_prior_voltage_and_reward_needs_coincidence() -> Result<()> {
        let mut n = Circuit::new(8, 1, || true)?;
        n.step(&[0, 1, 2, 3])?;
        n.act(Action::Left);
        n.feedback(1.0)?;
        assert_eq!(n.hidden[0].outgoing[0].weight, 0.0);
        n.step(&[0, 1, 2, 3, 4])?;
        assert!(n.hidden[0].fired);
        assert_eq!(n.response(), None);
        n.act(Action::Left);
        assert_eq!(n.response(), None);
        n.step(&[])?;
        n.feedback(-1.0)?;
        n.feedback(1.0)?;
        assert_eq!(n.hidden[0].outgoing[0].weight, -0.9);
        assert_eq!(n.hidden[0].outgoing[1].weight, 0.0);
        n.reset();
        n.step(&[0, 1, 2, 3, 4])?;
        assert_eq!(n.response(), None);
        n.step(&[0, 1, 2, 3])?;
        assert_eq!(n.response(), Some(Action::Right));
        Ok(())
    }

    #[test]
    fn support_is_learned_and_saturation_forces_abstention() -> Result<()> {
        // Alternating signs give the first cell all the excitation.
        let mut positive = false;
        let mut n = Circuit::new(8, 2, || {
            positive = !positive;
            positive
        })?;
        n.step(&[0, 1, 2, 3, 4, 5, 6, 7])?;
        n.act(Action::Left);
        n.feedback(0.0)?;
        assert!(!n.hidden[0].exposed);
        n.act(Action::Left);
        n.feedback(1.0)?;
        assert_eq!(n.familiar_response(), Some(Action::Left));
        n.hidden[1].exposed = true;
        assert_eq!(n.familiar_response(), None);
        assert_eq!(n.response(), Some(Action::Left));
        Ok(())
    }

    #[test]
    fn transplant_excludes_spikes_and_unpaid_credit() -> Result<()> {
        let mut n = Circuit::new(8, 2, || true)?;
        let pulses = [0, 1, 2, 3, 4, 5, 6, 7];
        n.step(&pulses)?;
        n.act(Action::Left);
        n.feedback(1.0)?;
        n.act(Action::Right);
        let mut clean = Circuit::new(8, 2, || true)?;
        clean.copy_weights_from(&n)?;
        assert_eq!(clean.response(), None);
        clean.feedback(1.0)?;
        clean.step(&pulses)?;
        assert_eq!(clean.response(), Some(Action::Left));
        assert!(clean.step(&[8]).is_err());
        assert!(clean.feedback(f32::NAN).is_err());
        assert!(clean
            .copy_weights_from(&Circuit::new(8, 2, || false)?)
            .is_err());
        Ok(())
    }
}
