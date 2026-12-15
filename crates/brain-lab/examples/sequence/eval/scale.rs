//! Paired capacity experiments. Model size changes independently of world RNG.
use super::{
    perturb, random_frame, Exact, Frame, Model, Score, SequenceMemory, Turn, ACTIVE, CHANNELS,
    THRESHOLD,
};
use brain_core::{BrainError, Result};
use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};
use serde::Serialize;

const LOAD: usize = 256;
const EDITS: usize = 16;
const WIDTHS: [usize; 6] = [4, 16, 32, 64, 128, 256];

struct Lesson {
    events: Turn,
    noisy: Turn,
    output: Frame,
    edit: Frame,
}
struct Workload {
    common: Vec<(Turn, Frame)>,
    mixed: Vec<Lesson>,
    unseen: Vec<Turn>,
    near: Turn,
}

impl Workload {
    fn new(seed: u64) -> Self {
        let mut seeds = StdRng::seed_from_u64(seed);
        let mut inputs = StdRng::seed_from_u64(seeds.gen());
        let mut outputs = StdRng::seed_from_u64(seeds.gen());
        let mut noise = StdRng::seed_from_u64(seeds.gen());
        let mut cue = || random_frame(&mut inputs);
        let mut answer = || random_frame(&mut outputs);
        let suffix = cue();
        let common: Vec<_> = (0..LOAD).map(|_| (vec![cue(), suffix], answer())).collect();
        let near = vec![
            perturb(common[0].0[0], ACTIVE - THRESHOLD, &mut noise),
            suffix,
        ];
        let starts: [_; 16] = std::array::from_fn(|_| cue());
        let middles: [_; 8] = std::array::from_fn(|_| cue());
        let endings: [_; 16] = std::array::from_fn(|_| cue());
        let mut grid = Vec::new();
        for a in starts {
            for b in middles {
                for c in endings {
                    grid.push(vec![a, b, c]);
                }
            }
        }
        grid.shuffle(&mut inputs);
        let mut turns = grid.into_iter();
        let mixed = turns
            .by_ref()
            .take(LOAD)
            .map(|events| Lesson {
                noisy: events.iter().map(|&x| perturb(x, 1, &mut noise)).collect(),
                events,
                output: answer(),
                edit: answer(),
            })
            .collect();
        Self {
            common,
            mixed,
            unseen: turns.take(LOAD).collect(),
            near,
        }
    }
}

#[derive(Serialize)]
struct Capacity {
    contexts: Option<usize>,
    cells: Option<usize>,
    common_accepted: usize,
    common_recalled: usize,
    accepted: usize,
    accepted_recalled: usize,
    clean: Score,
    noisy: Score,
    unsupported: usize,
    edits_accepted: usize,
    edits_correct: usize,
    retained: Score,
    previously_correct: usize,
    lost: usize,
    alternating: Score,
    collision: bool,
    bytes: usize,
}

pub(super) fn write(n: &mut Model, x: &[Frame], y: Frame) -> Result<bool> {
    match n.teach(x, y) {
        Ok(()) => Ok(true),
        Err(BrainError::Task(_)) => Ok(false),
        Err(e) => Err(e),
    }
}

fn compare(w: &Workload, contexts: Option<usize>) -> Result<Capacity> {
    let fresh = || match contexts {
        Some(k) => SequenceMemory::with_contexts(k).map(Model::Brain),
        None => Ok(Model::new(Exact)),
    };
    let mut common = fresh()?;
    let mut common_accepted = 0;
    for (x, y) in &w.common {
        common_accepted += usize::from(write(&mut common, x, *y)?);
    }
    let common_recalled = w
        .common
        .iter()
        .filter(|(x, y)| common.predict(x) == Some(*y))
        .count();
    drop(common);

    let mut n = fresh()?;
    let written = w
        .mixed
        .iter()
        .map(|l| write(&mut n, &l.events, l.output))
        .collect::<Result<Vec<_>>>()?;
    let accepted = written.iter().filter(|&&ok| ok).count();
    let bytes = n.bytes();
    let mut clean = Score::default();
    let mut noisy = Score::default();
    let mut before = Vec::new();
    let mut accepted_recalled = 0;
    for (l, accepted) in w.mixed.iter().zip(written) {
        let ok = clean.add(n.predict(&l.events), l.output);
        before.push(ok);
        accepted_recalled += usize::from(accepted && ok);
        noisy.add(n.predict(&l.noisy), l.output);
    }
    let unsupported = w.unseen.iter().filter(|x| n.predict(x).is_some()).count();
    let mut edits_accepted = 0;
    for l in &w.mixed[..EDITS] {
        edits_accepted += usize::from(write(&mut n, &l.events, l.edit)?);
    }
    let edits_correct = w.mixed[..EDITS]
        .iter()
        .filter(|l| n.predict(&l.events) == Some(l.edit))
        .count();
    let mut retained = Score::default();
    let mut lost = 0;
    let mut previously_correct = 0;
    for (l, was_correct) in w.mixed.iter().zip(before).skip(EDITS) {
        let ok = retained.add(n.predict(&l.events), l.output);
        previously_correct += usize::from(was_correct);
        lost += usize::from(was_correct && !ok);
    }
    drop(n);

    let mut ambiguity = fresh()?;
    let (prefix, first) = &w.common[0];
    ambiguity.teach(prefix, *first)?;
    let collision = ambiguity.predict(&w.near).is_some();
    let mut alternating = Score::default();
    for target in [w.common[1].1, *first].into_iter().cycle().take(16) {
        alternating.add(ambiguity.predict(prefix), target);
        ambiguity.teach(prefix, target)?;
    }
    Ok(Capacity {
        contexts,
        cells: contexts.map(|k| CHANNELS * (k + 1)),
        common_accepted,
        common_recalled,
        accepted,
        accepted_recalled,
        clean,
        noisy,
        unsupported,
        edits_accepted,
        edits_correct,
        retained,
        previously_correct,
        lost,
        alternating,
        collision,
        bytes,
    })
}

pub fn run(
    seed: u64,
    seeds: u32,
    json: bool,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    seed.checked_add(u64::from(seeds - 1))
        .ok_or("seed range overflow")?;
    for step in 0..seeds {
        let seed = seed + u64::from(step);
        let w = Workload::new(seed);
        let runs = WIDTHS
            .into_iter()
            .map(Some)
            .chain([None])
            .map(|size| compare(&w, size))
            .collect::<Result<Vec<_>>>()?;
        if json {
            println!("{}", serde_json::json!({"seed":seed,"runs":runs}));
            continue;
        }
        println!("Seed {seed} · 256 attempted lessons · 256 withheld · edits and alternations /16");
        println!("   cells   same end    written    correct     noisy   unsupported     edits   alternating   collision");
        for r in runs {
            println!(
                "{:>8} {:>10} {:>10} {:>10} {:>9} {:>13} {:>9} {:>13} {:>11}",
                r.cells.map_or("table".into(), |v| v.to_string()),
                r.common_recalled,
                r.accepted,
                r.clean.correct,
                r.noisy.correct,
                r.unsupported,
                r.edits_correct,
                r.alternating.correct,
                r.collision
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn disjoint_workloads_and_shared_ending_bottleneck() -> Result<()> {
        let world = Workload::new(42);
        let mut distinct = std::collections::BTreeSet::new();
        for turn in world.mixed.iter().map(|l| &l.events).chain(&world.unseen) {
            assert!(distinct.insert(turn));
        }
        assert_eq!(distinct.len(), 2 * LOAD);
        let small = compare(&world, Some(4))?;
        assert_eq!((small.common_accepted, small.common_recalled), (4, 4));
        let table = compare(&world, None)?;
        assert_eq!((table.clean.correct, table.unsupported), (LOAD, 0));
        assert_eq!(table.edits_correct, EDITS);
        assert_eq!(small.alternating.wrong, 16);
        Ok(())
    }
}
