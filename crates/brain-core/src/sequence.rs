//! Event-driven, bounded associative memory. Coincidence on sensory and
//! recurrent synapses selects a sparse population for each successive event.
//! The model stores connectivity. Only the caller sees word boundaries,
//! the symbol codebook, the start of a turn or the teaching observation.

use crate::{BrainError, Result};

pub const CHANNELS: usize = 180;
pub const ACTIVE: usize = 20;
pub const THRESHOLD: usize = 14;
const CONTEXTS: usize = 32;
const WIDTH: usize = CONTEXTS + 1; // one onset cell
const CELLS: usize = CHANNELS * WIDTH;
const NONE: u16 = u16::MAX;
const _: () = assert!(CELLS < NONE as usize && CHANNELS <= 256);

/// A valid sensory or motor event, independent of any human-readable symbol.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Frame([u8; ACTIVE]);

impl Frame {
    pub fn new(mut spikes: [u8; ACTIVE]) -> Result<Self> {
        spikes.sort_unstable();
        if spikes[ACTIVE - 1] as usize >= CHANNELS || spikes.windows(2).any(|p| p[0] == p[1]) {
            return Err(BrainError::InvalidConfig(
                "Expected distinct in-range spikes".into(),
            ));
        }
        Ok(Self(spikes))
    }

    pub fn spikes(&self) -> &[u8; ACTIVE] {
        &self.0
    }
}

// Cell ids are sorted by sensory column. At most one cell per column fires.
// The trailing empty slots never contribute to the coincidence count.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Population([u16; ACTIVE]);

impl Population {
    const EMPTY: Self = Self([NONE; ACTIVE]);

    fn fired(&self) -> impl Iterator<Item = usize> + '_ {
        self.0
            .iter()
            .take_while(|&&id| id != NONE)
            .map(|&id| id as usize)
    }

    fn drive(&self, recent: &Self) -> usize {
        let mut score = 0;
        let mut i = 0;
        for &contact in &self.0 {
            if contact == NONE {
                break;
            }
            while i < ACTIVE && recent.0[i] < contact {
                i += 1;
            }
            if i == ACTIVE || recent.0[i] == NONE {
                break;
            }
            if recent.0[i] == contact {
                score += 1;
                i += 1;
            }
        }
        score
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Axon([u64; CHANNELS.div_ceil(64)]);

impl Axon {
    fn connect(frame: Frame) -> Self {
        let mut axon = Self::default();
        for i in frame.0.map(usize::from) {
            axon.0[i / 64] |= 1 << (i % 64);
        }
        axon
    }
    fn excite(&self, current: &mut [u8; CHANNELS]) {
        for (i, mut bits) in self.0.into_iter().enumerate() {
            while bits != 0 {
                current[64 * i + bits.trailing_zeros() as usize] += 1;
                bits &= bits - 1;
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Cell {
    // A contact is a unit synapse. No graded potentials between input events.
    incoming: Population,
    outgoing: Axon,
}

/// Holds one event's worth of recurrent spikes. A new state starts a new turn.
/// An unsupported prefix stays silent until a new turn begins.
#[derive(Default)]
pub struct State(Option<Population>);

/// No token vocabulary, input log or sequence keys. Storage does not grow with use.
#[derive(Clone, PartialEq, Eq)]
pub struct SequenceMemory {
    cells: Box<[Cell]>,
}

impl Default for SequenceMemory {
    fn default() -> Self {
        let cell = Cell {
            incoming: Population::EMPTY,
            outgoing: Axon::default(),
        };
        Self {
            cells: vec![cell; CELLS].into_boxed_slice(),
        }
    }
}

impl SequenceMemory {
    pub fn allocated_bytes(&self) -> usize {
        std::mem::size_of_val(&*self.cells) + std::mem::size_of::<Self>()
    }

    pub fn recruited(&self) -> usize {
        self.cells
            .iter()
            .filter(|c| c.incoming != Population::EMPTY)
            .count()
    }

    /// Advance without plasticity. A single event's activity can outlive a call.
    pub fn step(&self, state: &mut State, event: Frame) {
        state.0 = Some(self.select(state.0, event, false));
    }

    /// A motor channel needs independent drive from at least THRESHOLD cells.
    /// Partial frames, silence and ambiguous superpositions are not decoded.
    pub fn response(&self, state: &State) -> Option<Frame> {
        let mut current = [0u8; CHANNELS];
        for id in state.0?.fired() {
            self.cells[id].outgoing.excite(&mut current);
        }
        let mut spikes = [0; ACTIVE];
        let mut count = 0;
        for (i, &drive) in current.iter().enumerate() {
            if drive as usize >= THRESHOLD {
                *spikes.get_mut(count)? = i as u8;
                count += 1;
            }
        }
        (count == ACTIVE).then_some(Frame(spikes))
    }

    pub fn predict(&self, events: &[Frame]) -> Option<Frame> {
        let mut state = State::default();
        for &event in events {
            self.step(&mut state, event);
        }
        self.response(&state)
    }

    /// Replay the current turn after an outcome arrives. Grow only unused
    /// contacts. Undo that growth if a later event cannot form a population.
    /// Only the final population receives the observed output as supervision.
    pub fn teach(&mut self, events: &[Frame], observed: Frame) -> Result<()> {
        if events.is_empty() {
            return Err(BrainError::InvalidConfig(
                "A lesson needs a sensory event".into(),
            ));
        }
        let mut previous = None;
        let mut recruited = Vec::new();
        for &event in events {
            match self.recruit(previous, event, |id, old| recruited.push((id, old))) {
                Ok(firing) => previous = Some(firing),
                Err(error) => {
                    for (id, old) in recruited {
                        self.cells[id] = old;
                    }
                    return Err(error);
                }
            }
        }
        self.bind(previous.expect("nonempty lesson"), observed);
        Ok(())
    }

    /// Learn from the actual next event without any replay. The caller
    /// obtains the forecast through response() BEFORE revealing this event.
    /// Commits a single transition. Earlier observations remain on error.
    pub fn observe(&mut self, state: &mut State, event: Frame) -> Result<()> {
        let next = self.recruit(state.0, event, |_, _| {})?;
        if let Some(recent) = state.0 {
            self.bind(recent, event);
        }
        state.0 = Some(next);
        Ok(())
    }

    fn bind(&mut self, firing: Population, event: Frame) {
        let axon = Axon::connect(event);
        for id in firing.fired() {
            self.cells[id].outgoing = axon;
        }
    }

    fn recruit(
        &mut self,
        previous: Option<Population>,
        event: Frame,
        mut save: impl FnMut(usize, Cell),
    ) -> Result<Population> {
        if previous.is_some_and(|p| p.0[THRESHOLD - 1] == NONE) {
            return Err(BrainError::Task(
                "Cannot learn from a silent prefix. Start a fresh turn.".into(),
            ));
        }
        let firing = self.select(previous, event, true);
        if firing.0[THRESHOLD - 1] == NONE {
            return Err(BrainError::Task(
                "Insufficient unambiguous context cells. Update refused.".into(),
            ));
        }
        if let Some(recent) = previous {
            for id in firing.fired() {
                let cell = &mut self.cells[id];
                if cell.incoming == Population::EMPTY {
                    save(id, *cell);
                    // A disconnected cell may still have old motor contacts.
                    *cell = Cell {
                        incoming: recent,
                        outgoing: Axon::default(),
                    };
                }
            }
        }
        Ok(firing)
    }

    /// Intervention for causal tests. Leave motor synapses untouched.
    pub fn disconnect_recurrent(&mut self) {
        for cell in &mut self.cells {
            cell.incoming = Population::EMPTY;
        }
    }

    fn select(&self, previous: Option<Population>, event: Frame, learn: bool) -> Population {
        let mut firing = Population::EMPTY;
        let mut count = 0;
        for channel in event.0 {
            let base = channel as usize * WIDTH;
            let selected = match previous {
                None => Some(base),
                Some(ref recent) => self.winner(base, recent, learn),
            };
            if let Some(id) = selected {
                firing.0[count] = id as u16;
                count += 1;
            }
        }
        firing
    }

    fn winner(&self, base: usize, recent: &Population, learn: bool) -> Option<usize> {
        let mut best = THRESHOLD - 1;
        let mut winner = None;
        for id in (base + 1)..(base + WIDTH) {
            let incoming = &self.cells[id].incoming;
            // Context cells in a column are recruited in contiguous order.
            if *incoming == Population::EMPTY {
                if learn && best < THRESHOLD {
                    return Some(id);
                }
                break;
            }
            let drive = incoming.drive(recent);
            if drive > best {
                winner = Some(id);
                best = drive;
            } else if drive == best {
                winner = None;
            }
        }
        winner
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn code(start: u8) -> Frame {
        Frame::new(std::array::from_fn(|i| start + i as u8)).unwrap()
    }

    #[test]
    fn silence_order_feedback_and_lesion() -> Result<()> {
        let [a, b, c, x, y] = [0, 30, 60, 90, 120].map(code);
        let mut brain = SequenceMemory::default();
        assert_eq!(brain.predict(&[a, b]), None);
        brain.teach(&[a, b], x)?;
        brain.teach(&[b, a], y)?;
        assert_eq!(brain.predict(&[a, b]), Some(x));
        assert_eq!(brain.predict(&[b, a]), Some(y));
        assert_eq!(brain.predict(&[c, b]), None);
        let count = brain.recruited();
        brain.teach(&[a, b], y)?;
        assert_eq!(brain.recruited(), count);
        assert_eq!(brain.predict(&[a, b]), Some(y));
        brain.disconnect_recurrent();
        assert_eq!(brain.predict(&[a, b]), None);
        Ok(())
    }

    #[test]
    fn streaming_is_read_only_and_silence_cannot_restart_a_suffix() -> Result<()> {
        let mut n = SequenceMemory::default();
        let [a, b, c, x] = [0, 30, 60, 90].map(code);
        n.teach(&[a, b], x)?;
        let snapshot = n.clone();
        let mut state = State::default();
        for event in [a, b] {
            n.step(&mut state, event);
        }
        assert_eq!(n.response(&state), Some(x));
        assert_eq!(n.predict(&[c, a, b]), None);
        assert_eq!(n.predict(&[]), None);
        assert!(snapshot == n);
        Ok(())
    }

    #[test]
    fn near_collisions_are_visible_and_equal_drives_refuse() -> Result<()> {
        let mut n = SequenceMemory::default();
        let [a, b, x, y] = [0, 40, 80, 120].map(code);
        n.teach(&[a, b], x)?;
        assert_eq!(n.predict(&[code(6), b]), Some(x));
        assert_eq!(n.predict(&[code(7), b]), None);
        n.teach(&[code(12), b], y)?;
        assert_eq!(n.predict(&[code(6), b]), None);
        Ok(())
    }

    #[test]
    fn saturation_rolls_back_even_earlier_recruitment() -> Result<()> {
        let mut n = SequenceMemory::default();
        let [a, b, c, x] = [0, 40, 80, 120].map(code);
        for len in 1..=CONTEXTS {
            let mut pattern = vec![a; len];
            pattern.push(b);
            n.teach(&pattern, x)?;
        }
        let snapshot = n.clone();
        assert!(n.teach(&[a, c, b], x).is_err());
        assert!(snapshot == n);
        Ok(())
    }

    #[test]
    fn online_prediction_precedes_observation_and_exposes_ambiguity() -> Result<()> {
        let mut n = SequenceMemory::default();
        let [a, b, c, d] = [0, 40, 80, 120].map(code);
        let mut hear = |line: &[Frame]| -> Result<Vec<Option<Frame>>> {
            let mut forecasts = Vec::new();
            let mut state = State::default();
            for &event in line {
                forecasts.push(n.response(&state));
                n.observe(&mut state, event)?;
            }
            Ok(forecasts)
        };
        assert_eq!(hear(&[a, b, c])?, [None, None, None]);
        assert_eq!(hear(&[a, b, c])?, [None, Some(b), Some(c)]);
        for (prior, actual) in [(c, d), (d, c), (c, d), (d, c)] {
            assert_eq!(hear(&[a, b, actual])?[2], Some(prior));
        }
        Ok(())
    }

    #[test]
    fn a_recruited_cell_does_not_reuse_a_disconnected_answer() -> Result<()> {
        let mut n = SequenceMemory::default();
        let [a, b, c, x] = [0, 40, 80, 120].map(code);
        n.teach(&[a, b], x)?;
        n.disconnect_recurrent();
        let mut state = State::default();
        n.observe(&mut state, c)?;
        n.observe(&mut state, b)?;
        assert_eq!(n.response(&state), None);
        assert_eq!(n.predict(&[c]), Some(b));
        Ok(())
    }

    #[test]
    fn frames_must_be_valid() {
        assert!(Frame::new([7; ACTIVE]).is_err());
        assert!(Frame::new(std::array::from_fn(|i| 170 + i as u8)).is_err());
    }
}
