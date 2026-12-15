//! A single task-independent pulse between sensory cues and motor supervision.
//! Every comparison includes the onset population in its cell limit.
use super::{
    layout::{changed, code, record, Signal},
    BrainError, Result, Score, ACTIVE, CHANNELS, THRESHOLD,
};
use brain_core::sequence::{GrowingMemory, Recycling};
use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};
use serde::Serialize;
use std::collections::BTreeMap;

type Turn = Vec<Signal>;

struct World {
    taught: Vec<Turn>,
    withheld: Vec<Turn>,
    noisy: Vec<Turn>,
    near: Vec<Turn>,
    targets: Vec<Signal>,
    pulse: Signal,
}

impl World {
    fn new(seed: u64, width: usize) -> Self {
        let mut seeds = StdRng::seed_from_u64(seed);
        let mut input = StdRng::seed_from_u64(seeds.gen());
        let mut order = StdRng::seed_from_u64(seeds.gen());
        let mut answer = StdRng::seed_from_u64(seeds.gen());
        let mut noise = StdRng::seed_from_u64(seeds.gen());
        let mut endings: [_; 8] = std::array::from_fn(|_| code(&mut input, width));
        let mut taught = Vec::new();
        let mut withheld = Vec::new();
        for i in 0..64 {
            let stem: Turn = (0..=i % 3).map(|_| code(&mut input, width)).collect();
            endings.shuffle(&mut order);
            for (j, &ending) in endings.iter().enumerate() {
                let mut turn = stem.clone();
                turn.push(ending);
                if j < 4 {
                    taught.push(turn);
                } else {
                    withheld.push(turn);
                }
            }
        }
        taught.shuffle(&mut order);
        let mut noisy = Vec::new();
        let mut near = Vec::new();
        let mut targets = Vec::new();
        for turn in &taught {
            noisy.push(
                turn.iter()
                    .map(|&s| changed(s, width, &mut noise))
                    .collect(),
            );
            let mut distinct = turn.clone();
            let last = distinct.last_mut().unwrap();
            let mut fresh: Vec<_> = (0..width as u16).filter(|i| !last.contains(i)).collect();
            fresh.shuffle(&mut noise);
            last.shuffle(&mut noise);
            last[THRESHOLD..].copy_from_slice(&fresh[..ACTIVE - THRESHOLD]);
            last.sort_unstable();
            near.push(distinct);
            targets.push(code(&mut answer, CHANNELS));
        }
        Self {
            taught,
            withheld,
            noisy,
            near,
            targets,
            pulse: code(&mut input, width),
        }
    }
}

#[derive(Serialize)]
struct Observation {
    budget: Option<usize>,
    width: usize,
    pulse: bool,
    recruited: usize,
    accepted: usize,
    clean: Score,
    noisy: Score,
    unsupported: usize,
    near_replies: usize,
    frozen_replies: usize,
    omitted_replies: Option<usize>,
    both_teachers: usize,
}

enum Learner {
    Cells(GrowingMemory),
    Exact(BTreeMap<Turn, Signal>),
}

impl Learner {
    fn write(&mut self, turn: &[Signal], answer: Signal) -> Result<bool> {
        match self {
            Self::Cells(n) => match n.teach_sparse(turn, answer) {
                Ok(()) => Ok(true),
                Err(BrainError::Task(_)) => Ok(false),
                Err(e) => Err(e),
            },
            Self::Exact(rows) => {
                rows.insert(turn.to_vec(), answer);
                Ok(true)
            }
        }
    }

    fn predict(&self, turn: &[Signal]) -> Option<Signal> {
        match self {
            Self::Cells(n) => n.predict_sparse(turn),
            Self::Exact(rows) => rows.get(turn).copied(),
        }
    }
}

fn trial(w: &World, width: usize, budget: Option<usize>, pulse: bool) -> Result<Observation> {
    let fresh = || match budget {
        Some(cells) => GrowingMemory::with_layout(width, CHANNELS, cells - width, Recycling::Never)
            .map(Learner::Cells),
        None => Ok(Learner::Exact(BTreeMap::new())),
    };
    let mut trained = fresh()?;
    let mut alternate = fresh()?;
    let cue = |turn: &Turn| {
        let mut events = turn.clone();
        if pulse {
            events.push(w.pulse);
        }
        events
    };
    let next = |i: usize| w.targets[(i + 1) % w.targets.len()];
    let frozen_replies = w
        .taught
        .iter()
        .filter(|t| trained.predict(&cue(t)).is_some())
        .count();
    let mut accepted = 0;
    for (i, turn) in w.taught.iter().enumerate() {
        let events = cue(turn);
        accepted += usize::from(trained.write(&events, w.targets[i])?);
        alternate.write(&events, next(i))?;
    }

    let mut clean = Score::default();
    let mut noisy = Score::default();
    let mut both_teachers = 0;
    for (i, turn) in w.taught.iter().enumerate() {
        let events = cue(turn);
        let result = trained.predict(&events);
        record(&mut clean, result, w.targets[i]);
        record(&mut noisy, trained.predict(&cue(&w.noisy[i])), w.targets[i]);
        both_teachers += usize::from(
            result == Some(w.targets[i]) && alternate.predict(&events) == Some(next(i)),
        );
    }
    let replies = |turns: &[Turn]| {
        turns
            .iter()
            .filter(|t| trained.predict(&cue(t)).is_some())
            .count()
    };
    let recruited = match &trained {
        Learner::Cells(n) => n.recruited(),
        Learner::Exact(_) => 0,
    };
    Ok(Observation {
        budget,
        width,
        pulse,
        recruited,
        accepted,
        clean,
        noisy,
        unsupported: replies(&w.withheld),
        near_replies: replies(&w.near),
        frozen_replies,
        omitted_replies: pulse.then(|| {
            w.taught
                .iter()
                .filter(|t| trained.predict(t).is_some())
                .count()
        }),
        both_teachers,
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
        let mut runs = Vec::new();
        for width in [180, 720] {
            let w = World::new(seed, width);
            for budget in [8192, 12288] {
                for pulse in [false, true] {
                    runs.push(trial(&w, width, Some(budget), pulse)?);
                }
            }
            if width == 180 {
                runs.push(trial(&w, width, None, false)?);
            }
        }
        if json {
            println!("{}", serde_json::json!({"seed":seed,"runs":runs}));
        } else {
            println!("Seed {seed} · 256 prompts · near and unseen count unsupported replies");
            println!(
                " budget  input  pulse  recruited  accepted  clean  noisy   both  near  unseen"
            );
            for r in runs {
                println!(
                    "{:>7} {:>6} {:>6} {:>10} {:>9} {:>6} {:>6} {:>6} {:>5} {:>7}",
                    r.budget.map_or("table".into(), |x| x.to_string()),
                    r.width,
                    r.pulse,
                    r.recruited,
                    r.accepted,
                    r.clean.correct,
                    r.noisy.correct,
                    r.both_teachers,
                    r.near_replies,
                    r.unsupported
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn changing_width_preserves_the_teachers_and_split() -> Result<()> {
        for seed in 96001..=96008 {
            let narrow = World::new(seed, 180);
            let wide = World::new(seed, 720);
            assert_eq!(narrow.targets, wide.targets);
            assert_eq!(narrow.targets.iter().collect::<BTreeSet<_>>().len(), 256);
            let mut mapping = BTreeMap::new();
            for (a, b) in narrow
                .taught
                .iter()
                .chain(&narrow.withheld)
                .zip(wide.taught.iter().chain(&wide.withheld))
            {
                assert_eq!(a.len(), b.len());
                for (x, y) in a.iter().zip(b) {
                    assert_eq!(mapping.entry(x).or_insert(y), &y);
                }
            }
            for (width, w) in [(180, narrow), (720, wide)] {
                let all: BTreeSet<_> = w.taught.iter().chain(&w.withheld).collect();
                assert_eq!(all.len(), 512);
                for (turn, near) in w.taught.iter().zip(&w.near) {
                    assert!(!all.contains(near));
                    assert_eq!(
                        turn.last()
                            .unwrap()
                            .iter()
                            .filter(|i| near.last().unwrap().contains(i))
                            .count(),
                        THRESHOLD
                    );
                }
                let reference = trial(&w, width, None, false)?;
                assert_eq!(reference.both_teachers, 256);
                assert_eq!(reference.noisy.abstained, 256);
            }
        }
        Ok(())
    }
}
