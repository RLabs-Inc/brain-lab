//! Delayed impulses between sensory assemblies, coincidence detectors and
//! motor channels. During release, even a collision propagates. No tokenizer,
//! line marker or expected duration is visible here.
use super::{Axons, Contacts, Frame, Tap, ACTIVE, CHANNELS, WINDOW};
use crate::sequence::Axon;
use std::collections::BTreeMap;

pub const DELAYS: usize = 2 * WINDOW;

/// A motor tick can be empty, a single code, or a superposition.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct Volley {
    spikes: Axon,
}

impl From<Frame> for Volley {
    fn from(code: Frame) -> Self {
        Self {
            spikes: Axon::connect(code),
        }
    }
}

impl Volley {
    /// Lossless observation of silent, single and superposed bursts.
    pub fn bits(self) -> crate::frontier::Signal {
        std::array::from_fn(|i| (self.spikes.0[i / 2] >> (32 * (i % 2))) as u32)
    }

    /// Import a packet trace only when every bit is in the sensory alphabet.
    pub fn from_bits(bits: crate::frontier::Signal) -> Option<Self> {
        let words =
            std::array::from_fn(|i| u64::from(bits[2 * i]) | (u64::from(bits[2 * i + 1]) << 32));
        if words[2] >> (CHANNELS - 128) != 0 {
            return None;
        }
        Some(Self {
            spikes: Axon(words),
        })
    }

    pub fn count(self) -> usize {
        self.spikes.0.iter().map(|b| b.count_ones() as usize).sum()
    }

    /// For observers only. An undecodable volley still drives the circuit.
    pub fn frame(self) -> Option<Frame> {
        let mut spikes = [0; ACTIVE];
        let mut n = 0;
        for (i, mut bits) in self.spikes.0.into_iter().enumerate() {
            while bits != 0 {
                *spikes.get_mut(n)? = (64 * i + bits.trailing_zeros() as usize) as u8;
                n += 1;
                bits &= bits - 1;
            }
        }
        (n == ACTIVE).then_some(Frame(spikes))
    }

    fn merge(&mut self, other: Axon) {
        for (bits, add) in self.spikes.0.iter_mut().zip(other.0) {
            *bits |= add;
        }
    }

    fn excites(self, contacts: Axon) -> bool {
        self.spikes
            .0
            .iter()
            .zip(contacts.0)
            .all(|(a, b)| a & b == b)
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum Path {
    #[default]
    Intact,
    /// Remove competition between complete projections.
    Open,
    /// Cut only the returning motor spikes. Preserve all in-flight impulses.
    NoReturn,
    /// On each new volley, erase impulses launched by older volleys.
    Clear,
}

struct Assembly {
    contacts: Axon,
    targets: Vec<(usize, usize)>,
}

struct Detector {
    threshold: u8,
    weights: Axons,
    // Cache only the projection implied by the current signed weights.
    projection: Option<(i32, Axon)>,
}

#[derive(Default)]
pub struct Wave {
    ids: BTreeMap<Contacts, usize>,
    // Before any active target, every motor synapse has the same value.
    // Store that common offset until the detector can have a projection.
    quiet_only: BTreeMap<Contacts, i32>,
    assemblies: BTreeMap<Frame, Assembly>,
    cells: Vec<Detector>,
}

impl Wave {
    /// Snapshot only contacts with a live motor projection. This borrows
    /// no teaching state and must be regenerated after further learning.
    pub fn projections(&self) -> Vec<crate::frontier::Cell> {
        use crate::frontier::{Cell, Input};
        let input = |t: Tap| Input {
            signal: Volley::from(t.pattern).bits(),
            delay: u32::from(t.delay),
        };
        self.ids
            .iter()
            .filter_map(|(contacts, &id)| {
                let (strength, spikes) = self.cells[id].projection?;
                Some(Cell {
                    source: input(contacts.0),
                    partner: contacts.1.map(input),
                    strength: strength as u32,
                    output: Volley { spikes }.bits(),
                })
            })
            .collect()
    }

    pub fn recruited(&self) -> usize {
        self.cells.len()
    }

    pub fn quiet_only(&self) -> usize {
        self.quiet_only.len()
    }

    fn reinforce(&mut self, contacts: Contacts, target: Option<Frame>) {
        if target.is_none() && !self.ids.contains_key(&contacts) {
            let offset = self.quiet_only.entry(contacts).or_default();
            *offset = offset.saturating_sub(1);
            return;
        }
        let id = *self.ids.entry(contacts).or_insert_with(|| {
            let id = self.cells.len();
            for tap in [Some(contacts.0), contacts.1].into_iter().flatten() {
                self.assemblies
                    .entry(tap.pattern)
                    .or_insert_with(|| Assembly {
                        contacts: Axon::connect(tap.pattern),
                        targets: Vec::new(),
                    })
                    .targets
                    .push((tap.delay as usize, id));
            }
            self.cells.push(Detector {
                threshold: 1 + u8::from(contacts.1.is_some()),
                weights: Axons([self.quiet_only.remove(&contacts).unwrap_or(0); CHANNELS]),
                projection: None,
            });
            id
        });
        let cell = &mut self.cells[id];
        if let Some(frame) = target {
            cell.weights.reinforce(frame);
        } else {
            for weight in &mut cell.weights.0 {
                *weight = weight.saturating_sub(1);
            }
        }
        cell.projection = cell.weights.response().map(|(s, f)| (s, Axon::connect(f)));
    }

    /// Teacher clamps one episode, one tick at a time. Only earlier actual
    /// volleys can recruit detectors. A blank advances time without a write.
    pub fn teach(&mut self, ticks: &[Option<Frame>]) {
        self.learn(ticks, false)
    }

    /// In this variant a teacher's blank tick depresses all efferents of
    /// active detectors. There is no distinction between gaps and endings.
    pub fn teach_with_silence(&mut self, ticks: &[Option<Frame>]) {
        self.learn(ticks, true)
    }

    fn learn(&mut self, ticks: &[Option<Frame>], silence: bool) {
        for (i, &target) in ticks.iter().enumerate() {
            if target.is_none() && !silence {
                continue;
            }
            let taps = ticks[..i]
                .iter()
                .rev()
                .take(DELAYS)
                .enumerate()
                .filter_map(|(d, &x)| {
                    x.map(|pattern| Tap {
                        delay: (d + 1) as u8,
                        pattern,
                    })
                });
            for (j, a) in taps.clone().enumerate() {
                self.reinforce(Contacts(a, None), target);
                for b in taps.clone().skip(j + 1) {
                    self.reinforce(Contacts(a, Some(b)), target);
                }
            }
        }
    }

    /// A run borrows fixed connectivity. A new run has no pending impulses.
    pub fn start(&self, path: Path) -> Run<'_> {
        Run {
            network: self,
            path,
            pending: Default::default(),
            now: 0,
            counts: vec![0; self.cells.len()],
        }
    }
}

pub struct Run<'a> {
    network: &'a Wave,
    path: Path,
    pending: [Vec<usize>; DELAYS],
    now: usize,
    counts: Vec<u8>,
}

impl Run<'_> {
    fn launch(&mut self, volley: Volley) {
        if self.path == Path::Clear {
            for slot in &mut self.pending {
                slot.clear();
            }
        }
        // A superposition excites every assembly with all its contacts active.
        for source in self.network.assemblies.values() {
            if volley.excites(source.contacts) {
                for &(delay, id) in &source.targets {
                    self.pending[(self.now + delay) % DELAYS].push(id);
                }
            }
        }
    }

    /// A stimulus clamps this tick and suppresses the motor population.
    /// None means a physical tick without input, including before release.
    pub fn tick(&mut self, stimulus: Option<Frame>) -> Volley {
        let mut motor = Volley::default();
        if let Some(external) = stimulus {
            self.pending[self.now].clear();
            self.launch(external.into());
        } else {
            let mut best = 0;
            for &id in &self.pending[self.now] {
                let cell = &self.network.cells[id];
                self.counts[id] += 1;
                if self.counts[id] != cell.threshold {
                    continue;
                }
                if let Some((strength, spikes)) = cell.projection {
                    if self.path == Path::Open || strength >= best {
                        if self.path != Path::Open && strength > best {
                            motor = Volley::default();
                            best = strength;
                        }
                        motor.merge(spikes);
                    }
                }
            }
            for id in self.pending[self.now].drain(..) {
                self.counts[id] = 0;
            }
            if self.path != Path::NoReturn && motor != Volley::default() {
                self.launch(motor);
            }
        }
        self.now = (self.now + 1) % DELAYS;
        motor
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn code(start: u8) -> Frame {
        Frame::new(std::array::from_fn(|i| start + i as u8)).unwrap()
    }

    #[test]
    fn incremental_rows_match_wave_after_each_lesson() {
        let [a, b, c] = [0, 25, 50].map(code);
        let mut wave = Wave::default();
        let mut live = crate::frontier::live::Live::default();
        for quiet in [true, false, true] {
            for next in [None, Some(b), Some(b), Some(c), Some(a), None] {
                let ticks = [Some(a), next, None, Some(a), next, Some(c), Some(a), None];
                if quiet {
                    wave.teach_with_silence(&ticks);
                } else {
                    wave.teach(&ticks);
                }
                live.teach(&ticks, quiet).unwrap();
                assert_eq!(wave.recruited(), live.weights().len());
                assert_eq!(wave.quiet_only(), live.layout().quiet_only());
                for (id, cell) in wave.cells.iter().enumerate() {
                    assert_eq!(cell.weights.0, live.weights()[id]);
                    let mut projection = [0; 7];
                    if let Some((strength, spikes)) = cell.projection {
                        projection[0] = strength as u32;
                        projection[1..].copy_from_slice(&Volley { spikes }.bits());
                    }
                    assert_eq!(projection, live.motor()[id]);
                }
            }
        }
    }

    #[test]
    fn quiet_supervision_can_precede_or_follow_positive_evidence() {
        let [a, b] = [0, 25].map(code);
        for reverse in [true, false] {
            let mut n = Wave::default();
            let mut lessons = [[Some(a), None], [Some(a), Some(b)]];
            if reverse {
                lessons.reverse();
            }
            for line in lessons {
                n.teach_with_silence(&line);
            }
            assert_eq!((n.recruited(), n.quiet_only()), (1, 0));
            let mut r = n.start(Path::Intact);
            r.tick(Some(a));
            assert_eq!(r.tick(None).count(), 0);
            n.teach_with_silence(&[Some(a), Some(b)]);
            let mut r = n.start(Path::Intact);
            r.tick(Some(a));
            assert_eq!(r.tick(None).frame(), Some(b));
        }
    }

    #[test]
    fn propagation_crosses_empty_ticks_without_a_decoding_loop() {
        let [a, b, c] = [0, 25, 50].map(code);
        let mut n = Wave::default();
        n.teach(&[Some(a), None, Some(b)]);
        n.teach(&[Some(b), None, None, Some(c)]);
        for path in [Path::Intact, Path::NoReturn] {
            let mut r = n.start(path);
            r.tick(Some(a));
            assert_eq!(r.tick(None).count(), 0);
            assert_eq!(r.tick(None).frame(), Some(b));
            r.tick(None);
            r.tick(None);
            assert_eq!(r.tick(None).frame(), (path == Path::Intact).then_some(c));
        }
    }

    #[test]
    fn a_delayed_shortcut_survives_cutting_the_return_path() {
        let [a, b, c] = [0, 25, 50].map(code);
        let mut n = Wave::default();
        n.teach(&[Some(a), Some(b), Some(c)]);
        let mut r = n.start(Path::NoReturn);
        r.tick(Some(a));
        assert_eq!(r.tick(None).frame(), Some(b));
        assert_eq!(r.tick(None).frame(), Some(c));
    }

    #[test]
    fn longest_delay_wraps_once_and_a_clamp_can_cancel_it() {
        let [a, b] = [0, 25].map(code);
        let mut n = Wave::default();
        let mut ticks = [None; DELAYS + 1];
        ticks[0] = Some(a);
        ticks[DELAYS] = Some(b);
        n.teach(&ticks);
        for clamp in [None, Some(b)] {
            let mut r = n.start(Path::Intact);
            r.tick(Some(a));
            for _ in 1..DELAYS {
                assert_eq!(r.tick(None).count(), 0);
            }
            assert_eq!(r.tick(clamp).frame(), clamp.is_none().then_some(b));
            for _ in 0..=DELAYS {
                assert_eq!(r.tick(None).count(), 0);
            }
        }
    }

    #[test]
    fn overlapping_motor_bursts_propagate_even_when_undecodable() {
        let [a, b, x, y, z] = [0, 25, 50, 60, 90].map(code);
        let mut n = Wave::default();
        n.teach(&[Some(a), None, Some(x)]);
        n.teach(&[Some(b), Some(y)]);
        n.teach(&[Some(y), Some(z)]);
        let mut r = n.start(Path::Intact);
        r.tick(Some(a));
        r.tick(Some(b));
        let mixed = r.tick(None);
        assert_eq!(mixed.count(), 30);
        assert_eq!(mixed.frame(), None);
        assert_eq!(r.tick(None).frame(), Some(z));
    }
}
