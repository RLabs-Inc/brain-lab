//! Index triples and label identities stay fixed when changing a codebook.
use super::{Result, Score, ACTIVE};
use brain_core::sequence::{GrowingMemory, Recycling, THRESHOLD};
use rand::{
    rngs::StdRng,
    seq::{index, SliceRandom},
    Rng, SeedableRng,
};
use serde::Serialize;
pub(super) type Signal = [u16; ACTIVE];
const LIMIT: usize = 8192;
const COUNT: usize = 256;

pub(super) fn code(rng: &mut StdRng, width: usize) -> Signal {
    let indices = index::sample(rng, width, ACTIVE);
    let mut a = std::array::from_fn(|i| indices.index(i) as u16);
    a.sort_unstable();
    a
}

pub(super) fn changed(mut signal: Signal, width: usize, rng: &mut StdRng) -> Signal {
    let mut new = rng.gen_range(0..width) as u16;
    while signal.contains(&new) {
        new = rng.gen_range(0..width) as u16;
    }
    signal[rng.gen_range(0..ACTIVE)] = new;
    signal.sort_unstable();
    signal
}

#[derive(Serialize)]
struct Layout {
    early: usize,
    last: usize,
    output: usize,
    recruited: usize,
    bytes: usize,
    clean: Score,
    noisy: Score,
    unsupported: usize,
    immediate_hits: usize,
    changed_population: usize,
    weakened_misses: usize,
    weakened_hits: usize,
}

pub(super) fn record(score: &mut Score, response: Option<Signal>, target: Signal) {
    match response {
        None => score.abstained += 1,
        Some(answer) if answer == target => score.correct += 1,
        _ => score.wrong += 1,
    }
}

fn trial(seed: u64, early: usize, last: usize, output: usize) -> Result<Layout> {
    let mut seeds = StdRng::seed_from_u64(seed);
    let mut order = StdRng::seed_from_u64(seeds.gen());
    let mut a = StdRng::seed_from_u64(seeds.gen());
    let mut b = StdRng::seed_from_u64(seeds.gen());
    let mut c = StdRng::seed_from_u64(seeds.gen());
    let mut y = StdRng::seed_from_u64(seeds.gen());
    let mut noise = StdRng::seed_from_u64(seeds.gen());
    let mut n = GrowingMemory::with_layout(early.max(last), output, LIMIT, Recycling::Never)?;
    let starts: [_; 16] = std::array::from_fn(|_| code(&mut a, early));
    let middles: [_; 8] = std::array::from_fn(|_| code(&mut b, early));
    let endings: [_; 16] = std::array::from_fn(|_| code(&mut c, last));
    let mut grid = vec![];
    for x in starts {
        for v in middles {
            for z in endings {
                grid.push([x, v, z]);
            }
        }
    }
    grid.shuffle(&mut order);
    let mut labels = vec![];
    let mut immediate_hits = 0;
    let mut changed_population = 0;
    let mut weakened_misses = 0;
    let mut weakened_hits = 0;
    for turn in &grid[..COUNT] {
        let answer = code(&mut y, output);
        n.teach_sparse(turn, answer)?;
        let correct = n.predict_sparse(turn) == Some(answer);
        immediate_hits += usize::from(correct);
        let initial = n.connections(turn);
        labels.push((answer, correct, initial));
    }
    let mut clean = Score::default();
    let mut noisy = Score::default();
    for (&turn, (target, was_correct, original)) in grid.iter().zip(labels) {
        let predicted = n.predict_sparse(&turn);
        record(&mut clean, predicted, target);
        let final_cells = n.connections(&turn);
        let same = original
            .iter()
            .map(|x| x.0)
            .eq(final_cells.iter().map(|x| x.0));
        changed_population += usize::from(!same);
        let support =
            |contacts: &[(usize, Vec<u16>)]| contacts.iter().filter(|(_, c)| c == &target).count();
        if was_correct
            && same
            && support(&original) >= THRESHOLD
            && support(&final_cells) < THRESHOLD
        {
            if predicted == Some(target) {
                weakened_hits += 1;
            } else {
                weakened_misses += 1;
            }
        }
        let probe = std::array::from_fn::<_, 3, _>(|i| {
            changed(turn[i], if i == 2 { last } else { early }, &mut noise)
        });
        record(&mut noisy, n.predict_sparse(&probe), target);
    }
    let unsupported = grid[COUNT..2 * COUNT]
        .iter()
        .filter(|&t| n.predict_sparse(t).is_some())
        .count();
    Ok(Layout {
        early,
        last,
        output,
        recruited: n.recruited(),
        bytes: n.allocated_bytes(),
        clean,
        noisy,
        unsupported,
        immediate_hits,
        changed_population,
        weakened_hits,
        weakened_misses,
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
        let mut runs = vec![];
        for (early, last, output) in [
            (180, 180, 180),
            (90, 90, 180),
            (360, 360, 180),
            (720, 720, 180),
            (180, 180, 90),
            (180, 180, 360),
            (180, 180, 720),
            (180, 720, 180),
            (720, 180, 180),
            (720, 720, 720),
        ] {
            runs.push(trial(seed, early, last, output)?);
        }
        if json {
            println!("{}", serde_json::json!({"seed":seed,"runs":runs}));
        } else {
            println!("Seed {seed} · 8,192 context cells available · 256 taught and 256 withheld");
            println!(" early   final   motor   recruited    learned    noisy   unsupported");
            for r in runs {
                println!(
                    "{:>6} {:>7} {:>7} {:>11} {:>10} {:>8} {:>13}",
                    r.early,
                    r.last,
                    r.output,
                    r.recruited,
                    r.clean.correct,
                    r.noisy.correct,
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
    #[test]
    fn motor_layout_never_changes_input_recruitment() -> Result<()> {
        let a = trial(7, 180, 180, 90)?;
        let b = trial(7, 180, 180, 720)?;
        assert_eq!(a.recruited, b.recruited);
        assert!(b.recruited <= LIMIT);
        Ok(())
    }
}
