//! One- and two-delay coincidence cells for self-supervised next-event prediction.
//! A key is a sparse list of excitatory contacts. The exact-match index skips
//! neurons that cannot reach threshold. Only firing cells update their axons.
use super::{Frame, ACTIVE, CHANNELS};
use std::collections::BTreeMap;

/// History is supplied by the caller. Older activity is invisible.
pub const WINDOW: usize = 12;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Tap {
    delay: u8,
    pattern: Frame,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Contacts(Tap, Option<Tap>);

fn active(recent: &[Frame], pairs: bool, mut fire: impl FnMut(Contacts)) {
    let taps = recent
        .iter()
        .rev()
        .take(WINDOW)
        .enumerate()
        .map(|(i, &pattern)| Tap {
            delay: i as u8 + 1,
            pattern,
        });
    for (i, a) in taps.clone().enumerate() {
        fire(Contacts(a, None));
        if pairs {
            for b in taps.clone().skip(i + 1) {
                fire(Contacts(a, Some(b)));
            }
        }
    }
}

struct Axons([i32; CHANNELS]);

impl Axons {
    fn reinforce(&mut self, event: Frame) {
        let mut spikes = event.0.into_iter().peekable();
        for (i, w) in self.0.iter_mut().enumerate() {
            if spikes.next_if_eq(&(i as u8)).is_some() {
                *w = w.saturating_add(1);
            } else {
                *w = w.saturating_sub(1);
            }
        }
    }

    // A non-positive vote is silent. Never fill missing channels from the
    // vocabulary or use it to resolve contradictory motor patterns.
    fn response(&self) -> Option<(i32, Frame)> {
        let mut spikes = [0; ACTIVE];
        let mut count = 0;
        let mut strength = i32::MAX;
        for (ch, &drive) in self.0.iter().enumerate() {
            if drive > 0 {
                *spikes.get_mut(count)? = ch as u8;
                count += 1;
                strength = strength.min(drive);
            }
        }
        (count == ACTIVE).then_some((strength, Frame(spikes)))
    }
}

/// Local binary teaching on a bank of exact, delayed coincidence detectors.
/// No token IDs, candidate vocabulary, stored reply strings or teacher labels.
pub struct DelayCircuit {
    cells: BTreeMap<Contacts, Axons>,
    pairs: bool,
}

impl Default for DelayCircuit {
    fn default() -> Self {
        Self {
            cells: BTreeMap::new(),
            pairs: true,
        }
    }
}

impl DelayCircuit {
    /// Control trained without coincidence across multiple delays.
    pub fn singles() -> Self {
        Self {
            pairs: false,
            ..Self::default()
        }
    }

    pub fn recruited(&self) -> usize {
        self.cells.len()
    }

    /// Count only the motor weights. Index, contacts and scratch storage are extra.
    pub fn motor_bytes(&self) -> usize {
        self.cells.len() * std::mem::size_of::<Axons>()
    }

    /// Combine responses by competition. Tied winners must agree on all spikes.
    pub fn predict(&self, recent: &[Frame]) -> Option<Frame> {
        let mut best = 0;
        let mut winner = None;
        active(recent, self.pairs, |key| {
            if let Some((strength, code)) = self.cells.get(&key).and_then(Axons::response) {
                if strength > best {
                    best = strength;
                    winner = Some(code);
                } else if strength == best && winner != Some(code) {
                    winner = None;
                }
            }
        });
        winner
    }

    /// Learn one event after it arrives. Do not include it in the prior history.
    pub fn observe(&mut self, recent: &[Frame], next: Frame) {
        active(recent, self.pairs, |key| {
            self.cells
                .entry(key)
                .or_insert_with(|| Axons([0; CHANNELS]))
                .reinforce(next);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(start: u8) -> Frame {
        Frame::new(std::array::from_fn(|i| start + i as u8)).unwrap()
    }

    #[test]
    fn pair_cells_resolve_balanced_single_delays() {
        let [a, b, c, d, x, y] = [0, 20, 40, 60, 80, 100].map(frame);
        let mut n = DelayCircuit::default();
        let mut singles = DelayCircuit::singles();
        let lessons = [([a, c], x), ([a, d], y), ([b, c], y), ([b, d], x)];
        for (turn, answer) in lessons {
            assert_eq!(n.predict(&turn), singles.predict(&turn));
            n.observe(&turn, answer);
            singles.observe(&turn, answer);
        }
        for (turn, answer) in lessons {
            assert_eq!(n.predict(&turn), Some(answer));
            assert_eq!(singles.predict(&turn), None);
        }
        assert_eq!(n.recruited(), 8);
        assert_eq!(singles.recruited(), 4);
    }

    #[test]
    fn conflicting_teaching_cancels_before_it_reverses() {
        let [a, b, c] = [0, 30, 60].map(frame);
        let mut n = DelayCircuit::default();
        assert_eq!(n.predict(&[a]), None);
        assert_eq!(n.recruited(), 0);
        for (event, want) in [(b, Some(b)), (c, None), (c, Some(c))] {
            n.observe(&[a], event);
            assert_eq!(n.predict(&[a]), want);
        }
        assert_eq!(n.recruited(), 1);
    }

    #[test]
    fn incompatible_votes_do_not_turn_into_a_label() {
        let [a, b, c, x, y] = [0, 20, 40, 60, 80].map(frame);
        let mut n = DelayCircuit::default();
        n.observe(&[a, b], x);
        n.observe(&[c], y);
        assert_eq!(n.predict(&[a, c]), None);
        n.observe(&[c], y);
        assert_eq!(n.predict(&[a, c]), Some(y));
        assert_eq!(n.predict(&[c, a]), None);
    }

    #[test]
    fn finite_window_does_not_grow_with_sentence_length() {
        let mut n = DelayCircuit::default();
        let long = [frame(5); WINDOW + 4];
        let y = frame(90);
        n.observe(&long, y);
        assert_eq!(n.recruited(), WINDOW * (WINDOW + 1) / 2);
        assert_eq!(n.predict(&long[4..]), Some(y));
        assert_eq!(n.predict(&[]), None);
    }
}
