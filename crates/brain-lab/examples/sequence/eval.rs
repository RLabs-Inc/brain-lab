//! The generator, answer key, explicit lookup baselines and scoring live
//! outside the model. All comparisons use full output frames before decoding.
use super::{random_frame, Frame, SequenceMemory, ACTIVE, CHANNELS};
use brain_core::{sequence::THRESHOLD, BrainError, Result};
use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};
use serde::Serialize;
use std::{mem::size_of, time::Instant};

pub(super) mod boundary;
pub(super) mod continuation;
pub(super) mod layout;
pub(super) mod scale;
pub(super) mod structure;

type Turn = Vec<Frame>;
struct Case {
    turn: Turn,
    noisy: Turn,
    target: Frame,
}

#[derive(Default)]
struct World {
    cases: Vec<Case>,
    order: Vec<usize>,
    shuffled: Vec<usize>,
    missing: Vec<Turn>,
    repeat: Vec<Turn>,
    first: Vec<Turn>,
    last: Vec<Turn>,
    neither: Vec<Turn>,
    recombined: Vec<Turn>,
    extra: Vec<Turn>,
    omitted: Vec<Turn>,
    correction: Option<Frame>,
    intervening: Vec<(Turn, Frame)>,
}

fn perturb(frame: Frame, count: usize, rng: &mut StdRng) -> Frame {
    let mut spikes = *frame.spikes();
    spikes.shuffle(rng);
    let mut unused: Vec<_> = (0..CHANNELS as u8)
        .filter(|c| !spikes.contains(c))
        .collect();
    unused.shuffle(rng);
    spikes[..count].copy_from_slice(&unused[..count]);
    Frame::new(spikes).unwrap()
}

impl World {
    fn new(seed: u64) -> Self {
        let mut seeds = StdRng::seed_from_u64(seed);
        let mut inputs = StdRng::seed_from_u64(seeds.gen());
        let mut labels = StdRng::seed_from_u64(seeds.gen());
        let mut noise = StdRng::seed_from_u64(seeds.gen());
        let mut order = StdRng::seed_from_u64(seeds.gen());
        let mut w = World::default();
        let mut cue = || random_frame(&mut inputs);
        let mut case = |turn: Turn| Case {
            noisy: turn.iter().map(|&f| perturb(f, 1, &mut noise)).collect(),
            turn,
            target: random_frame(&mut labels),
        };
        let ring: [_; 5] = std::array::from_fn(|_| cue());
        for i in 0..5 {
            let a = ring[i];
            let b = ring[(i + 1) % 5];
            let c = ring[(i + 2) % 5];
            for (x, y) in [(a, b), (b, a)] {
                w.cases.push(case(vec![x, y]));
                w.first.push(vec![cue(), y]);
                w.last.push(vec![x, cue()]);
                w.neither.push(vec![cue(), cue()]);
            }
            w.missing.extend([vec![a, c], vec![c, a]]);
            w.repeat.push(vec![a, a]);
        }

        let symbols: [_; 4] = std::array::from_fn(|_| cue());
        permutations(&mut [0, 1, 2, 3], 0, false, &mut |p, odd| {
            let turn: Turn = p.iter().map(|&i| symbols[i]).collect();
            if odd {
                w.recombined.push(turn);
            } else {
                let mut omitted = turn.clone();
                omitted.remove(1);
                w.omitted.push(omitted);
                let mut extra = turn.clone();
                extra.insert(2, cue());
                w.extra.push(extra);
                w.cases.push(case(turn));
            }
        });
        w.order = (0..w.cases.len()).collect();
        w.order.shuffle(&mut order);
        w.shuffled = (0..w.cases.len()).collect();
        w.shuffled.shuffle(&mut order);
        w.correction = Some(random_frame(&mut labels));
        w.intervening = (0..12)
            .map(|_| (vec![cue(), cue(), cue()], random_frame(&mut labels)))
            .collect();
        w
    }
}

fn permutations(p: &mut [usize], i: usize, odd: bool, visit: &mut impl FnMut(&[usize], bool)) {
    if i == p.len() {
        visit(p, odd);
        return;
    }
    for j in i..p.len() {
        p.swap(i, j);
        permutations(p, i + 1, odd ^ (i != j), visit);
        p.swap(i, j);
    }
}

#[derive(Copy, Clone, Serialize, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Method {
    Recurrent,
    Exact,
    Tolerant,
    LastTwo,
    Frozen,
    Shuffled,
    Disconnected,
}
use Method::*;

enum Model {
    Brain(SequenceMemory),
    Pool(brain_core::sequence::GrowingMemory),
    Table(Vec<(Turn, Frame)>, usize),
}

impl Model {
    fn new(m: Method) -> Self {
        match m {
            Exact => Self::Table(Vec::new(), ACTIVE),
            Tolerant => Self::Table(Vec::new(), THRESHOLD),
            _ => Self::Brain(SequenceMemory::default()),
        }
    }
    fn teach(&mut self, x: &[Frame], y: Frame) -> Result<()> {
        match self {
            Self::Brain(n) => n.teach(x, y),
            Self::Pool(n) => n.teach(x, y),
            Self::Table(rows, _) => {
                if let Some((_, v)) = rows.iter_mut().find(|(k, _)| k == x) {
                    *v = y
                } else {
                    rows.push((x.to_vec(), y));
                }
                Ok(())
            }
        }
    }
    fn predict(&self, x: &[Frame]) -> Option<Frame> {
        match self {
            Self::Brain(n) => n.predict(x),
            Self::Pool(n) => n.predict(x),
            Self::Table(rows, min) => {
                let mut matches = rows.iter().filter(|(k, _)| {
                    k.len() == x.len()
                        && k.iter().zip(x).all(|(a, b)| {
                            if *min == ACTIVE {
                                return a == b;
                            }
                            a.spikes().iter().filter(|i| b.spikes().contains(i)).count() >= *min
                        })
                });
                let (_, y) = matches.next()?;
                matches.all(|(_, v)| v == y).then_some(*y)
            }
        }
    }
    fn bytes(&self) -> usize {
        match self {
            Self::Brain(n) => n.allocated_bytes(),
            Self::Pool(n) => n.allocated_bytes(),
            Self::Table(rows, _) => {
                size_of::<Vec<(Turn, Frame)>>()
                    + rows.capacity() * size_of::<(Turn, Frame)>()
                    + rows
                        .iter()
                        .map(|(v, _)| v.capacity() * size_of::<Frame>())
                        .sum::<usize>()
            }
        }
    }
}

#[derive(Default, Serialize, Debug)]
struct Score {
    correct: usize,
    wrong: usize,
    abstained: usize,
}
impl Score {
    fn add(&mut self, value: Option<Frame>, expected: Frame) -> bool {
        match value {
            None => self.abstained += 1,
            Some(v) if v == expected => self.correct += 1,
            _ => self.wrong += 1,
        }
        value == Some(expected)
    }
}

#[derive(Serialize)]
struct Report {
    method: Method,
    online: Score,
    neighbors: Score,
    reversal_pairs: usize,
    permutations: Score,
    noise: Score,
    both_teachers: usize,
    diagonals: usize,
    repeated: usize,
    new_first: usize,
    new_last: usize,
    both_new: usize,
    recombined: usize,
    extra: usize,
    omitted: usize,
    corrected: bool,
    retained: Score,
    bytes: usize,
    mean_ns: f64,
}

fn input(m: Method, x: &[Frame]) -> &[Frame] {
    if m == LastTwo {
        &x[x.len().saturating_sub(2)..]
    } else {
        x
    }
}

fn trial(w: &World, m: Method) -> Result<Report> {
    let (mut a, mut b) = (Model::new(m), Model::new(m));
    let mut online = Score::default();
    let other = |i: usize| w.cases[(i + 1) % w.cases.len()].target;
    for &i in &w.order {
        let lesson = &w.cases[i];
        let x = input(m, &lesson.turn);
        let prediction = a.predict(x);
        online.add(prediction, lesson.target);
        if m != Frozen {
            let j = if m == Shuffled { w.shuffled[i] } else { i };
            a.teach(x, w.cases[j].target)?;
            b.teach(x, other(j))?;
        }
    }
    if m == Disconnected {
        for model in [&mut a, &mut b] {
            if let Model::Brain(brain) = model {
                brain.disconnect_recurrent();
            }
        }
    }
    let bytes = a.bytes();
    let ask = |x: &[Frame]| a.predict(input(m, x));
    let mut neighbors = Score::default();
    let mut permutations = Score::default();
    let mut both_teachers = 0;
    let mut noise = Score::default();
    let mut reversal_pairs = 0;
    let mut previous = false;
    let mut duration = std::time::Duration::ZERO;
    for (i, c) in w.cases.iter().enumerate() {
        let start = Instant::now();
        let prediction = ask(&c.turn);
        duration += start.elapsed();
        let ok = if c.turn.len() == 2 {
            let hit = neighbors.add(prediction, c.target);
            reversal_pairs += usize::from(i % 2 == 1 && previous && hit);
            previous = hit;
            hit
        } else {
            permutations.add(prediction, c.target)
        };
        let alternate = b.predict(input(m, &c.turn));
        both_teachers += usize::from(ok && alternate == Some(other(i)));
        noise.add(ask(&c.noisy), c.target);
    }
    let replies = |turns: &[Turn]| turns.iter().filter(|t| ask(t).is_some()).count();
    let mut report = Report {
        method: m,
        online,
        neighbors,
        permutations,
        reversal_pairs,
        noise,
        both_teachers,
        diagonals: replies(&w.missing),
        repeated: replies(&w.repeat),
        new_first: replies(&w.first),
        new_last: replies(&w.last),
        both_new: replies(&w.neither),
        recombined: replies(&w.recombined),
        extra: replies(&w.extra),
        omitted: replies(&w.omitted),
        corrected: false,
        retained: Score::default(),
        bytes,
        mean_ns: duration.as_secs_f64() * 1e9 / w.cases.len() as f64,
    };
    let edit = &w.cases[0];
    let before = ask(&edit.turn);
    let target = w.correction.unwrap();
    if !matches!(m, Frozen | Disconnected) {
        a.teach(input(m, &edit.turn), target)?;
        for (turn, y) in &w.intervening {
            a.teach(input(m, turn), *y)?;
        }
    }
    report.corrected =
        before == Some(edit.target) && a.predict(input(m, &edit.turn)) == Some(target);
    for c in &w.cases[1..] {
        report.retained.add(a.predict(input(m, &c.turn)), c.target);
    }
    Ok(report)
}

#[derive(Serialize)]
struct Stress {
    accepted: usize,
    rejected: usize,
    overwritten: usize,
    rollback_failures: usize,
    responds_at_threshold: bool,
    responds_below_threshold: bool,
}

fn stress(seed: u64) -> Result<Stress> {
    let mut rng = StdRng::seed_from_u64(!seed);
    let end = random_frame(&mut rng);
    let mut n = SequenceMemory::default();
    let mut written = Vec::new();
    let mut rollback_failures = 0;
    for _ in 0..64 {
        let x = [random_frame(&mut rng), end];
        let y = random_frame(&mut rng);
        let snapshot = n.clone();
        match n.teach(&x, y) {
            Ok(()) => written.push((x, y)),
            Err(BrainError::Task(_)) => rollback_failures += usize::from(n != snapshot),
            Err(e) => return Err(e),
        }
    }
    let overwritten = written
        .iter()
        .filter(|(x, y)| n.predict(x) != Some(*y))
        .count();
    let mut isolated = SequenceMemory::default();
    let cue = random_frame(&mut rng);
    isolated.teach(&[cue, end], random_frame(&mut rng))?;
    let mut responds = |overlap| {
        isolated
            .predict(&[perturb(cue, ACTIVE - overlap, &mut rng), end])
            .is_some()
    };
    Ok(Stress {
        accepted: written.len(),
        rejected: 64 - written.len(),
        overwritten,
        rollback_failures,
        responds_at_threshold: responds(THRESHOLD),
        responds_below_threshold: responds(THRESHOLD - 1),
    })
}

pub fn run(
    seed: u64,
    seeds: u32,
    json: bool,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    seed.checked_add(u64::from(seeds - 1))
        .ok_or("seed range overflow")?;
    for i in 0..seeds {
        let s = seed + u64::from(i);
        let world = World::new(s);
        let runs = [
            Recurrent,
            Exact,
            Tolerant,
            LastTwo,
            Frozen,
            Shuffled,
            Disconnected,
        ]
        .into_iter()
        .map(|m| trial(&world, m))
        .collect::<Result<Vec<_>>>()?;
        let stress = stress(s)?;
        if json {
            println!(
                "{}",
                serde_json::json!({"seed":s,"runs":runs,"stress":stress})
            );
        } else {
            println!("Seed {s} · taught orders /12 · unknown orders /12 (lower is better) · noise and both teachers /22");
            println!(
                "{:<14} {:>7} {:>8} {:>8} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>8}",
                "method",
                "online",
                "orders",
                "unknown",
                "noise",
                "both",
                "pairs/5",
                "new 1st",
                "edit",
                "kept/21",
                "bytes"
            );
            for r in &runs {
                println!(
                    "{:<14} {:>7} {:>8} {:>8} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>8}",
                    format!("{:?}", r.method),
                    r.online.correct,
                    r.permutations.correct,
                    r.recombined,
                    r.noise.correct,
                    r.both_teachers,
                    r.reversal_pairs,
                    r.new_first,
                    r.corrected,
                    r.retained.correct,
                    r.bytes
                );
            }
            println!(
                "Common ending · {} accepted, {} refused, {} lost, {} rollback failures",
                stress.accepted, stress.rejected, stress.overwritten, stress.rollback_failures
            );
            println!(
                "Near collision · answer at threshold = {}, one spike below = {}",
                stress.responds_at_threshold, stress.responds_below_threshold
            );
        }
        if stress.rollback_failures != 0
            || runs.iter().any(|report| {
                matches!(report.method, Frozen | Disconnected)
                    && report.neighbors.abstained + report.permutations.abstained
                        != world.cases.len()
            })
        {
            return Err("A learning control failed".into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn every_adjacent_pair_is_familiar_in_the_same_position() {
        for seed in [0, 42, u64::MAX] {
            let w = World::new(seed);
            let taught: BTreeSet<_> = w
                .cases
                .iter()
                .filter(|c| c.turn.len() == 4)
                .map(|c| &c.turn)
                .collect();
            let held: BTreeSet<_> = w.recombined.iter().collect();
            assert_eq!((taught.len(), held.len()), (12, 12));
            assert!(taught.is_disjoint(&held));
            for i in 0..3 {
                let seen: BTreeSet<_> = taught.iter().map(|t| &t[i..i + 2]).collect();
                let unseen: BTreeSet<_> = held.iter().map(|t| &t[i..i + 2]).collect();
                assert_eq!(seen.len(), 12);
                assert_eq!(seen, unseen);
            }
            let labels: BTreeSet<_> = w.cases.iter().map(|c| c.target).collect();
            assert_eq!(labels.len(), 22);
            for c in &w.cases {
                assert!(!c.turn.iter().any(|x| labels.contains(x)));
                for (a, b) in c.turn.iter().zip(&c.noisy) {
                    assert_eq!(
                        a.spikes().iter().filter(|s| b.spikes().contains(s)).count(),
                        ACTIVE - 1
                    );
                }
            }
        }
    }

    #[test]
    fn order_and_the_observation_both_matter() -> Result<()> {
        let w = World::new(42);
        let full = trial(&w, Recurrent)?;
        assert_eq!(full.online.abstained, 22);
        assert_eq!((full.permutations.correct, full.recombined), (12, 0));
        assert_eq!((full.both_teachers, full.retained.correct), (22, 21));
        assert_eq!(
            full.new_first
                + full.new_last
                + full.both_new
                + full.diagonals
                + full.repeated
                + full.extra
                + full.omitted,
            0
        );
        assert!(full.corrected);
        assert_eq!(trial(&w, Tolerant)?.noise.correct, full.noise.correct);
        assert_eq!(trial(&w, Exact)?.noise.correct, 0);
        assert!(trial(&w, LastTwo)?.recombined > 0);
        for method in [Frozen, Disconnected] {
            let r = trial(&w, method)?;
            assert_eq!(r.neighbors.abstained + r.permutations.abstained, 22);
        }
        assert!(trial(&w, Shuffled)?.both_teachers < full.both_teachers);
        Ok(())
    }

    #[test]
    fn capacity_and_collision_must_remain_visible() -> Result<()> {
        let s = stress(42)?;
        assert_eq!((s.accepted, s.rejected), (32, 32));
        assert_eq!((s.rollback_failures, s.overwritten), (0, 0));
        assert!(s.responds_at_threshold);
        assert!(!s.responds_below_threshold);
        Ok(())
    }
}

#[cfg(test)]
mod streaming;
