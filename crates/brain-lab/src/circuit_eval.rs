//! An order-learning teacher and scorer. Only channel indices cross into
//! the circuit. Feedback follows a randomly chosen exploratory action.
use brain_core::{
    circuit::{Action, Circuit},
    BrainError, Result,
};
use rand::{
    rngs::StdRng,
    seq::{index, SliceRandom},
    Rng, SeedableRng,
};
use serde::Serialize;

#[derive(Debug, Clone, clap::Args)]
pub struct Args {
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u32).range(1..))]
    seeds: u32,
    /// Hidden population sizes to compare on identical episodes
    #[arg(long, value_delimiter=',', default_value="540,4096", value_parser=clap::value_parser!(u32).range(1..))]
    cells: Vec<u32>,
    /// Emit one JSON object per circuit size and seed
    #[arg(long)]
    json: bool,
}

const INPUTS: usize = 180;
const ACTIVE: usize = 20;
type Alphabet = [Vec<usize>; 5];
type Pair = [usize; 2];
const PAIRS: [Pair; 10] = [
    [0, 1],
    [0, 2],
    [0, 3],
    [0, 4],
    [1, 2],
    [1, 3],
    [1, 4],
    [2, 3],
    [2, 4],
    [3, 4],
];

fn label([a, b]: Pair, alternate: bool) -> Action {
    let forward = (5 + b - a) % 5 <= 2;
    let triangle = [0, 1, 3].contains(&a) && [0, 1, 3].contains(&b);
    if forward ^ (alternate && triangle) {
        Action::Left
    } else {
        Action::Right
    }
}

struct Lesson {
    wiring: u64,
    words: Alphabet,
    noisy: Alphabet,
    novel: Alphabet,
    trials: Vec<(Pair, Action)>,
}

impl Lesson {
    fn new(seed: u64) -> Self {
        let mut seeds = StdRng::seed_from_u64(seed);
        let wiring = seeds.gen();
        let mut stimuli = StdRng::seed_from_u64(seeds.gen());
        let mut teacher = StdRng::seed_from_u64(seeds.gen());
        let mut alphabet =
            || std::array::from_fn(|_| index::sample(&mut stimuli, INPUTS, ACTIVE).into_vec());
        let words: Alphabet = alphabet();
        let novel = alphabet();
        let mut noisy = words.clone();
        for pattern in &mut noisy {
            let mut replacement = stimuli.gen_range(0..INPUTS);
            while pattern.contains(&replacement) {
                replacement = stimuli.gen_range(0..INPUTS);
            }
            pattern[0] = replacement;
        }
        let mut order: Vec<_> = PAIRS
            .into_iter()
            .flat_map(|[a, b]| [[a, b], [b, a]])
            .collect();
        order.shuffle(&mut teacher);
        let trials = order
            .into_iter()
            .map(|pair| {
                let action = if teacher.gen() {
                    Action::Left
                } else {
                    Action::Right
                };
                (pair, action)
            })
            .collect();
        Self {
            wiring,
            words,
            noisy,
            novel,
            trials,
        }
    }

    fn fresh(&self, size: usize) -> Result<Circuit> {
        let mut rng = StdRng::seed_from_u64(self.wiring);
        let mut bits = 0u64;
        let mut remaining = 0;
        Circuit::new(INPUTS, size, || {
            if remaining == 0 {
                bits = rng.gen();
                remaining = 64;
            }
            remaining -= 1;
            (bits >> remaining) & 1 != 0
        })
    }

    fn trained(&self, size: usize, alternate: bool, shifted: bool) -> Result<Circuit> {
        let mut n = self.fresh(size)?;
        let mut previous = 0.0;
        for &(pair, action) in &self.trials {
            present(&mut n, &self.words, pair, 1, false)?;
            n.act(action);
            let reward = if action == label(pair, alternate) {
                1.0
            } else {
                -1.0
            };
            n.feedback(if shifted { previous } else { reward })?;
            previous = reward;
        }
        // The two original motor decisions read weights only. The third
        // diagnostic also uses one exposure bit per cell, copied separately.
        let mut clean = self.fresh(size)?;
        clean.copy_weights_from(&n)?;
        clean.copy_exposure_from(&n)?;
        Ok(clean)
    }
}

fn present(n: &mut Circuit, words: &Alphabet, [a, b]: Pair, gap: usize, clear: bool) -> Result<()> {
    n.reset();
    n.step(&words[a])?;
    if clear {
        n.reset();
    }
    for _ in 0..gap {
        n.step(&[])?;
    }
    n.step(&words[b])
}

#[derive(Default, Serialize)]
struct Score {
    exact: usize,
    pairs: usize,
    abstentions: usize,
    direction_exact: usize,
    direction_pairs: usize,
    direction_abstentions: usize,
    familiar_exact: usize,
    familiar_pairs: usize,
    familiar_abstentions: usize,
    #[serde(skip)]
    complete: [bool; 10],
}

fn test(
    n: &mut Circuit,
    words: &Alphabet,
    gap: usize,
    clear: bool,
    alternate: bool,
) -> Result<Score> {
    let mut score = Score::default();
    for (i, [a, b]) in PAIRS.into_iter().enumerate() {
        let before = score.exact;
        let before_direction = score.direction_exact;
        let before_familiar = score.familiar_exact;
        for pair in [[a, b], [b, a]] {
            present(n, words, pair, gap, clear)?;
            let prediction = n.response();
            let direction = n.direction();
            let familiar = n.familiar_response();
            let target = Some(label(pair, alternate));
            score.familiar_abstentions += usize::from(familiar.is_none());
            score.familiar_exact += usize::from(familiar == target);
            score.abstentions += usize::from(prediction.is_none());
            score.exact += usize::from(prediction == target);
            score.direction_abstentions += usize::from(direction.is_none());
            score.direction_exact += usize::from(direction == target);
        }
        score.complete[i] = score.exact == before + 2;
        score.pairs += usize::from(score.complete[i]);
        score.familiar_pairs += usize::from(score.familiar_exact == before_familiar + 2);
        score.direction_pairs += usize::from(score.direction_exact == before_direction + 2);
    }
    Ok(score)
}

#[derive(Default, Serialize)]
struct Replies {
    margin: usize,
    direction: usize,
    familiarity: usize,
}

impl Replies {
    fn probe(&mut self, n: &mut Circuit, first: &[usize], second: &[usize]) -> Result<()> {
        n.reset();
        n.step(first)?;
        n.step(&[])?;
        n.step(second)?;
        self.margin += usize::from(n.response().is_some());
        self.direction += usize::from(n.direction().is_some());
        self.familiarity += usize::from(n.familiar_response().is_some());
        Ok(())
    }
}

#[derive(Serialize)]
struct Run {
    seed: u64,
    hidden: usize,
    learned: Score,
    alternate: Score,
    changed: usize,
    retained: usize,
    frozen: Score,
    shifted: Score,
    reset: Score,
    short: Score,
    long: Score,
    noisy: Score,
    unfamiliar: Replies,
    new_first: Replies,
    new_second: Replies,
    repeat: Replies,
}

fn trial(seed: u64, hidden: usize) -> Result<Run> {
    let lesson = Lesson::new(seed);
    let mut n = lesson.trained(hidden, false, false)?;
    let mut other = lesson.trained(hidden, true, false)?;
    let learned = test(&mut n, &lesson.words, 1, false, false)?;
    let alternate = test(&mut other, &lesson.words, 1, false, true)?;
    let mut changed = 0;
    let mut retained = 0;
    for (i, pair) in PAIRS.into_iter().enumerate() {
        if learned.complete[i] && alternate.complete[i] {
            if label(pair, false) != label(pair, true) {
                changed += 1;
            } else {
                retained += 1;
            }
        }
    }
    let frozen = test(&mut lesson.fresh(hidden)?, &lesson.words, 1, false, false)?;
    let shifted = test(
        &mut lesson.trained(hidden, false, true)?,
        &lesson.words,
        1,
        false,
        false,
    )?;
    let reset = test(&mut n, &lesson.words, 1, true, false)?;
    // These prompts have no correct direction. Never assign a dummy label.
    let mut unfamiliar = Replies::default();
    let mut new_first = Replies::default();
    let mut new_second = Replies::default();
    let mut repeat = Replies::default();
    for (i, first) in lesson.words.iter().enumerate() {
        repeat.probe(&mut n, first, first)?;
        for (j, second) in lesson.words.iter().enumerate() {
            if i != j {
                unfamiliar.probe(&mut n, &lesson.novel[i], &lesson.novel[j])?;
                new_first.probe(&mut n, &lesson.novel[i], second)?;
                new_second.probe(&mut n, first, &lesson.novel[j])?;
            }
        }
    }
    if frozen.direction_abstentions != 20 || reset.direction_pairs > 3 {
        return Err(BrainError::Task(
            "A circuit control exceeded its mathematical bound".into(),
        ));
    }
    Ok(Run {
        seed,
        hidden,
        learned,
        alternate,
        changed,
        retained,
        frozen,
        shifted,
        reset,
        short: test(&mut n, &lesson.words, 0, false, false)?,
        long: test(&mut n, &lesson.words, 3, false, false)?,
        noisy: test(&mut n, &lesson.noisy, 1, false, false)?,
        unfamiliar,
        new_first,
        new_second,
        repeat,
    })
}

impl Run {
    fn print(&self) {
        println!("\nSeed {} · {} hidden cells · original margin passes {}/3 changed and {}/7 retained pairs under both teachers", self.seed,self.hidden,self.changed,self.retained);
        println!(
            "{:<22} {:>8} {:>10} {:>12}",
            "Pairs correct /10", "margin", "direction", "familiarity"
        );
        for (name, row) in [
            ("Learned", &self.learned),
            ("Other teacher", &self.alternate),
            ("Frozen", &self.frozen),
            ("Shifted feedback", &self.shifted),
            ("Reset after cue one", &self.reset),
            ("Short gap", &self.short),
            ("Long gap", &self.long),
            ("Noisy", &self.noisy),
        ] {
            println!(
                "{name:<22} {:>8} {:>10} {:>12}",
                row.pairs, row.direction_pairs, row.familiar_pairs
            );
        }
        println!("Unsupported replies (lower is better)");
        for (name, row) in [
            ("Both new /20", &self.unfamiliar),
            ("First new /20", &self.new_first),
            ("Second new /20", &self.new_second),
            ("Same cue twice /5", &self.repeat),
        ] {
            println!(
                "{name:<22} {:>8} {:>10} {:>12}",
                row.margin, row.direction, row.familiarity
            );
        }
    }
}

pub fn run(args: Args) -> Result<()> {
    args.seed
        .checked_add(u64::from(args.seeds - 1))
        .ok_or_else(|| BrainError::InvalidConfig("circuit-eval seed range overflows u64".into()))?;
    if !args.json {
        println!(
            "CPU · 20 training trials per circuit · 10 reversed pairs · 8 clear the additive bound"
        );
    }
    for step in 0..args.seeds {
        for &size in &args.cells {
            let r = trial(args.seed + u64::from(step), size as usize)?;
            if args.json {
                println!(
                    "{}",
                    serde_json::to_string(&r).map_err(|e| BrainError::Task(e.to_string()))?
                );
            } else {
                r.print();
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn teachers_are_balanced_and_only_three_pairs_change() {
        let lesson = Lesson::new(12);
        for alt in [false, true] {
            for slot in 0..2 {
                for word in 0..5 {
                    let mut counts = [0; 2];
                    for &(pair, _) in &lesson.trials {
                        if pair[slot] == word {
                            counts[label(pair, alt) as usize] += 1;
                        }
                    }
                    assert_eq!(counts, [2, 2]);
                }
            }
        }
        let mut changed = 0;
        for [a, b] in PAIRS {
            for alt in [false, true] {
                assert_eq!(label([a, b], alt), label([b, a], alt).opposite());
            }
            changed += usize::from(label([a, b], true) != label([a, b], false));
        }
        assert_eq!(changed, 3);
    }

    #[test]
    fn transplant_and_controls_are_deterministic() -> Result<()> {
        let r = trial(23, 540)?;
        assert_eq!(r.frozen.abstentions, 20);
        assert!(r.reset.pairs <= 3);
        assert!(r.learned.direction_pairs >= r.learned.pairs);
        assert!(r.unfamiliar.direction >= r.unfamiliar.margin);
        assert_eq!(
            serde_json::to_string(&r).unwrap(),
            serde_json::to_string(&trial(23, 540)?).unwrap()
        );
        Ok(())
    }
}
