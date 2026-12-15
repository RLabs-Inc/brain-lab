//! Compare allocation and forgetting under the same number of context cells.
use super::{random_frame, Exact, Frame, Model, Result, Score, SequenceMemory, CHANNELS};
use brain_core::sequence::{GrowingMemory, Recycling};
use rand::{rngs::StdRng, Rng, SeedableRng};
use serde::Serialize;

const LIMIT: usize = 8 * CHANNELS;

#[derive(Serialize)]
struct Allocation {
    method: &'static str,
    accepted_initial: usize,
    initial: Score,
    accepted_reteaching: usize,
    accepted_recent: usize,
    reinforced: Score,
    unrepeated: Score,
    recent: Score,
    unsupported: usize,
    recruited: usize,
    recycled: u64,
    bytes: usize,
}

type Lesson = ([Frame; 2], Frame);

fn score(n: &Model, lessons: &[Lesson]) -> Score {
    let mut s = Score::default();
    for (turn, v) in lessons {
        s.add(n.predict(turn), *v);
    }
    s
}

fn teach(n: &mut Model, lessons: &[Lesson]) -> Result<usize> {
    let mut accepted = 0;
    for (turn, v) in lessons {
        accepted += usize::from(super::scale::write(n, turn, *v)?);
    }
    Ok(accepted)
}

fn experiment(seed: u64) -> Result<Vec<Allocation>> {
    let mut codes = StdRng::seed_from_u64(seed);
    let mut answers = StdRng::seed_from_u64(codes.gen());
    let suffix = [random_frame(&mut codes), random_frame(&mut codes)];
    let lessons: Vec<_> = (0..128)
        .map(|i| {
            (
                [random_frame(&mut codes), suffix[i / 64]],
                random_frame(&mut answers),
            )
        })
        .collect();
    let mut runs = Vec::new();
    for (method, mut model) in [
        ("fixed", Model::Brain(SequenceMemory::with_contexts(8)?)),
        (
            "grow",
            Model::Pool(GrowingMemory::new(LIMIT, Recycling::Never)?),
        ),
        (
            "recycle",
            Model::Pool(GrowingMemory::new(LIMIT, Recycling::OldestLeaf)?),
        ),
        (
            "double",
            Model::Pool(GrowingMemory::new(2 * LIMIT, Recycling::Never)?),
        ),
        ("exact", Model::new(Exact)),
    ] {
        let accepted_initial = teach(&mut model, &lessons[..64])?;
        let initial = score(&model, &lessons[..64]);
        let accepted_reteaching = teach(&mut model, &lessons[..16])?;
        let accepted_recent = teach(&mut model, &lessons[64..])?;
        let (recruited, recycled) = match &model {
            Model::Pool(n) => (n.recruited(), n.recycled()),
            Model::Brain(n) => (n.recruited(), 0),
            Model::Table(..) => (0, 0),
        };
        let unsupported = lessons
            .iter()
            .enumerate()
            .filter(|(i, (turn, _))| model.predict(&[turn[0], suffix[1 - i / 64]]).is_some())
            .count();
        runs.push(Allocation {
            method,
            accepted_initial,
            initial,
            accepted_reteaching,
            accepted_recent,
            reinforced: score(&model, &lessons[..16]),
            unrepeated: score(&model, &lessons[16..64]),
            recent: score(&model, &lessons[64..]),
            unsupported,
            recruited,
            recycled,
            bytes: model.bytes(),
        });
    }
    Ok(runs)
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
        let runs = experiment(seed)?;
        if json {
            println!("{}", serde_json::json!({"seed":seed,"runs":runs}));
            continue;
        }
        println!("Seed {seed} · 1,440 context cells except double and table · swap replies are unsupported");
        println!("method    first/64   retaught/16   old/48   new/64   final/128    swaps/128   cells   recycled");
        for r in runs {
            println!(
                "{:<9} {:>8} {:>13} {:>8} {:>8} {:>11} {:>12} {:>7} {:>10}",
                r.method,
                r.initial.correct,
                r.reinforced.correct,
                r.unrepeated.correct,
                r.recent.correct,
                r.reinforced.correct + r.unrepeated.correct + r.recent.correct,
                r.unsupported,
                r.recruited,
                r.recycled
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limited_models_have_the_same_maximum_cell_count() -> Result<()> {
        let r = experiment(42)?;
        for n in &r[..3] {
            assert!(n.recruited <= LIMIT);
        }
        assert_eq!(r[1].recycled, 0);
        assert!(r[2].recycled > 0);
        assert_eq!(r[1].initial.correct, r[2].initial.correct);
        assert_eq!(r[3].recycled, 0);
        assert_eq!(r[4].unsupported, 0);
        Ok(())
    }
}
