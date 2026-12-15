//! Share event associations across time. Single-delay detectors learn which
//! earlier population to project, alongside ordinary direct motor contacts.
//! A population is an exact sparse code. All targets come from observation.
use super::{Axons, Frame, Tap, CHANNELS, WINDOW};
use std::{cmp::Ordering, collections::BTreeMap};

/// Causal interventions at prediction time only.
#[derive(Clone, Copy, Default)]
pub enum Cut {
    #[default]
    None,
    Gates,
    Associations,
}

#[derive(Clone, Default)]
struct Population {
    observed: u32,
    links: BTreeMap<Frame, u32>,
}

#[derive(Clone)]
struct Control {
    literal: Axons,
    gates: [i32; WINDOW],
}

/// Each firing population is eligible once per new event, even if it occurs
/// more than once in the window. Delays themselves retain multiplicity.
#[derive(Clone, Default)]
pub struct Relay {
    populations: BTreeMap<Frame, Population>,
    controls: BTreeMap<Tap, Control>,
}

fn taps(prior: &[Frame]) -> impl Iterator<Item = Tap> + '_ {
    prior
        .iter()
        .rev()
        .take(WINDOW)
        .enumerate()
        .map(|(i, &pattern)| Tap {
            delay: i as u8 + 1,
            pattern,
        })
}

impl Relay {
    pub fn recruited(&self) -> usize {
        self.populations.len() + self.controls.len()
    }

    /// Compare count^2 / exposure by exact cross multiplication. Each
    /// product has at most 96 bits, and only observed targets have contacts.
    fn project(&self, source: Frame) -> Option<Frame> {
        let mut best = (0u128, 1u128);
        let mut winner = None;
        for (&target, &count) in &self.populations.get(&source)?.links {
            let numerator = u128::from(count).pow(2);
            let denominator = u128::from(self.populations[&target].observed);
            match (numerator * best.1).cmp(&(best.0 * denominator)) {
                Ordering::Greater => {
                    best = (numerator, denominator);
                    winner = Some(target);
                }
                Ordering::Equal => winner = None,
                Ordering::Less => {}
            }
        }
        winner
    }

    pub fn predict(&self, prior: &[Frame]) -> Option<Frame> {
        self.intervene(prior, Cut::None)
    }

    /// A winning gate with a missing or ambiguous projection produces
    /// silence. No runner-up can fill in a missing association.
    pub fn intervene(&self, prior: &[Frame], cut: Cut) -> Option<Frame> {
        let mut best = 0;
        let mut response = None;
        let mut vote = |strength, pattern| {
            if strength > best {
                best = strength;
                response = pattern;
            } else if strength == best && response != pattern {
                response = None;
            }
        };
        let mut drives = [0; WINDOW];
        for tap in taps(prior) {
            let Some(control) = self.controls.get(&tap) else {
                continue;
            };
            if let Some((strength, pattern)) = control.literal.response() {
                vote(strength, Some(pattern));
            }
            if !matches!(cut, Cut::Gates) {
                for (drive, &gate) in drives.iter_mut().zip(&control.gates) {
                    *drive = (*drive).max(gate);
                }
            }
        }
        for (tap, strength) in taps(prior).zip(drives) {
            if strength > 0 {
                let projection = if matches!(cut, Cut::Associations) {
                    None
                } else {
                    self.project(tap.pattern)
                };
                vote(strength, projection);
            }
        }
        response
    }

    /// First evaluate existing associations, then teach the timing and
    /// literal pathways, and only then let the new event alter associations.
    pub fn observe(&mut self, prior: &[Frame], next: Frame) {
        let mut credit = [false; WINDOW];
        for (slot, tap) in credit.iter_mut().zip(taps(prior)) {
            *slot = self.project(tap.pattern) == Some(next);
        }
        for tap in taps(prior) {
            let control = self.controls.entry(tap).or_insert_with(|| Control {
                literal: Axons([0; CHANNELS]),
                gates: [0; WINDOW],
            });
            control.literal.reinforce(next);
            for (weight, hit) in control.gates.iter_mut().zip(credit) {
                *weight = weight.saturating_add(if hit { 1 } else { -1 });
            }
        }

        let post = self.populations.entry(next).or_default();
        post.observed = post.observed.saturating_add(1);
        let window = &prior[prior.len().saturating_sub(WINDOW)..];
        for (i, &source) in window.iter().enumerate() {
            if window[..i].contains(&source) {
                continue;
            }
            let pre = self.populations.entry(source).or_default();
            let count = pre.links.entry(next).or_default();
            *count = count.saturating_add(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn frame(start: u8) -> Frame {
        Frame::new(std::array::from_fn(|i| start + i as u8)).unwrap()
    }

    #[test]
    fn same_observation_cannot_credit_its_own_route() {
        let mut n = Relay::default();
        let [x, y] = [0, 25].map(frame);
        n.observe(&[x], y);
        let tap = Tap {
            delay: 1,
            pattern: x,
        };
        assert_eq!(n.controls[&tap].gates[0], -1);
        assert_eq!(n.project(x), Some(y));
        n.observe(&[x], y);
        assert_eq!(n.controls[&tap].gates[0], 0);
    }

    #[test]
    fn competing_projections_tie_and_common_outputs_are_discounted() {
        let mut n = Relay::default();
        let [x, y, z] = [0, 25, 50].map(frame);
        n.observe(&[x, x], y);
        n.observe(&[x], z);
        assert_eq!(n.project(x), None);
        n.observe(&[], z);
        assert_eq!(n.project(x), Some(y));
        assert_eq!(n.populations[&x].links[&y], 1);
    }

    #[test]
    fn no_activity_outside_the_window_or_from_a_query() {
        let mut n = Relay::default();
        let mut history = vec![frame(0); WINDOW + 1];
        history[0] = frame(30);
        n.observe(&history, frame(60));
        assert!(n.project(frame(30)).is_none());
        let size = n.recruited();
        assert_eq!(n.predict(&[frame(90)]), None);
        assert_eq!(n.recruited(), size);
    }
}
