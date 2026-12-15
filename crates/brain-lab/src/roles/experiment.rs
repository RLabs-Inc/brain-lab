//! Supervised role transfer on opaque symbols. No chat parsing, named
//! slots, word classes or candidate masks are available to the learner.
use super::{identity, Frame, Readout, Roles};
use brain_core::{BrainError, Result};
use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};
use serde::Serialize;
use std::collections::HashSet;

#[derive(Debug, Clone, clap::Args)]
pub struct RoleArgs {
    /// First seed for the synthetic language and network
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Number of independently generated languages
    #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u32).range(1..))]
    seeds: u32,
    /// Also compare input and middle spike traces on macOS
    #[arg(long)]
    spiking: bool,
    /// Emit one JSON object per seed
    #[arg(long)]
    json: bool,
}

type Sentence = [u64; 4];

struct Example {
    words: Sentence,
    target: Roles,
}

struct Lesson {
    train: Vec<Example>,
    // Each group contains both role orders, then both again with new
    // assignments of the same two entity tokens to the two blocks.
    test: Vec<[Example; 4]>,
    shuffled: Vec<Roles>,
}

fn lesson(seed: u64) -> Lesson {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut used = HashSet::new();
    let mut word = || loop {
        let w = rng.gen::<u64>();
        if used.insert(w) {
            break w;
        }
    };
    let markers: [[u64; 4]; 2] = std::array::from_fn(|_| std::array::from_fn(|_| word()));
    let mut train = vec![];
    let mut test = vec![];
    for source in 0..4 {
        for gap in 0..4 {
            let destination = (source + gap) % 4;
            for _ in 0..4 {
                let entities = [word(), word()];
                let example = |reverse: usize, exchange: usize| {
                    let mut words = [0; 4];
                    let mut target = [0; 2];
                    for (role, m) in [source, destination].into_iter().enumerate() {
                        let block = role ^ reverse;
                        let marker = 2 * block + m % 2;
                        words[marker] = markers[role][m];
                        words[marker ^ 1] = entities[block ^ exchange];
                        target[role] = marker ^ 1;
                    }
                    Example { words, target }
                };
                if gap < 2 {
                    train.extend([example(0, 0), example(1, 0)]);
                } else {
                    test.push([example(0, 0), example(1, 0), example(0, 1), example(1, 1)]);
                }
            }
        }
    }
    train.shuffle(&mut rng);
    test.shuffle(&mut rng);
    let mut shuffled: Vec<_> = train.iter().map(|x| x.target).collect();
    shuffled.shuffle(&mut rng);
    Lesson {
        train,
        test,
        shuffled,
    }
}

#[derive(Default)]
struct Learners {
    trained: Readout,
    reversed: Readout,
    shuffled: Readout,
}

#[derive(Default, Serialize)]
struct Score {
    exact: usize,
    paired: usize,
    groups: usize,
    abstentions: usize,
}

impl Score {
    fn record(&mut self, prediction: [Option<Roles>; 4], cases: &[Example; 4]) {
        let hits: [bool; 4] = std::array::from_fn(|i| prediction[i] == Some(cases[i].target));
        self.exact += hits.iter().filter(|&&ok| ok).count();
        self.paired += hits
            .as_chunks::<2>()
            .0
            .iter()
            .filter(|p| p[0] && p[1])
            .count();
        self.groups += usize::from(hits.iter().all(|&ok| ok));
        self.abstentions += prediction.iter().filter(|p| p.is_none()).count();
    }
}

#[derive(Default, Serialize)]
struct Comparison {
    observation: &'static str,
    learned: Score,
    shuffled: Score,
    both_teachers: usize,
    untrained_answers: usize,
    silent_answers: usize,
}

fn evaluate(
    lesson: &Lesson,
    observation: &'static str,
    mut encode: impl FnMut(&Sentence) -> Result<Vec<Frame>>,
) -> Result<Comparison> {
    let mut models = Learners::default();
    for (sample, &permuted) in lesson.train.iter().zip(&lesson.shuffled) {
        let frames = encode(&sample.words)?;
        let [source, dest] = sample.target;
        models.trained.teach(&frames, sample.target);
        models.reversed.teach(&frames, [dest, source]);
        models.shuffled.teach(&frames, permuted);
    }
    let mut result = Comparison {
        observation,
        ..Default::default()
    };
    let cold = Readout::default();
    for group in &lesson.test {
        let mut predictions = [None; 4];
        let mut shuffled = [None; 4];
        for (i, sample) in group.iter().enumerate() {
            let frames = encode(&sample.words)?;
            let zero = vec![Frame::new(); frames.len()];
            result.untrained_answers += usize::from(cold.predict(&frames).is_some());
            result.silent_answers += usize::from(models.trained.predict(&zero).is_some());
            predictions[i] = models.trained.predict(&frames);
            shuffled[i] = models.shuffled.predict(&frames);
            let opposite = models.reversed.predict(&frames);
            let [source, dest] = sample.target;
            result.both_teachers += usize::from(
                predictions[i] == Some([source, dest]) && opposite == Some([dest, source]),
            );
        }
        result.learned.record(predictions, group);
        result.shuffled.record(shuffled, group);
    }
    if result.untrained_answers + result.silent_answers > 0 {
        return Err(BrainError::Task(format!(
            "{observation} produced positions without training or activity"
        )));
    }
    Ok(result)
}

#[derive(Serialize)]
struct Report {
    seed: u64,
    training: usize,
    tests: usize,
    pairs: usize,
    groups: usize,
    observations: Vec<Comparison>,
}

fn trial(seed: u64, spiking: bool) -> Result<Report> {
    let data = lesson(seed);
    let mut observations = vec![
        evaluate(&data, "word identity", |words| Ok(identity(words)))?,
        // Give every candidate an identical view of the unordered sentence.
        evaluate(&data, "bag of words", |words| {
            let frame = words.iter().map(|&w| (w, 0.5)).collect();
            Ok(vec![frame; words.len()])
        })?,
    ];
    if spiking {
        spike_observations(&data, seed, &mut observations)?;
    }
    let groups = data.test.len();
    Ok(Report {
        seed,
        training: data.train.len(),
        tests: groups * 4,
        pairs: groups * 2,
        groups,
        observations,
    })
}

#[cfg(not(all(target_os = "macos", feature = "metal")))]
fn spike_observations(_: &Lesson, _: u64, _: &mut Vec<Comparison>) -> Result<()> {
    Err(BrainError::InvalidConfig(
        "Role spike traces require the macOS build with Metal.".into(),
    ))
}

#[cfg(all(target_os = "macos", feature = "metal"))]
fn spike_observations(data: &Lesson, seed: u64, observations: &mut Vec<Comparison>) -> Result<()> {
    use super::{spike_frames, HashMap};

    let mut brain = super::reservoir(seed)?;
    // Pair the two readouts on the very same device run. Each presentation
    // in this split is unique. The cache contains only input observations.
    let mut inputs = HashMap::new();
    let middle = evaluate(data, "middle traces", |words| {
        let (input, middle) = spike_frames(&mut brain, words)?;
        inputs.insert(*words, input);
        Ok(middle)
    })?;
    observations.push(evaluate(data, "input traces", |words| {
        inputs
            .remove(words)
            .ok_or_else(|| BrainError::Task("Unmatched spike presentation".into()))
    })?);
    observations.push(middle);
    brain.keep_sensory_only();
    observations.push(evaluate(data, "sensory only", |words| {
        Ok(spike_frames(&mut brain, words)?.1)
    })?);
    Ok(())
}

impl Report {
    fn print(&self) {
        println!(
            "Seed {} · {} supervised examples · {} test utterances · {} pairs · {} groups",
            self.seed, self.training, self.tests, self.pairs, self.groups
        );
        println!(
            "{:<17} {:>6} {:>7} {:>7} {:>8} {:>11} {:>11}",
            "observation", "exact", "paired", "groups", "abstain", "both labels", "shuf. pairs"
        );
        for row in &self.observations {
            let s = &row.learned;
            println!(
                "{:<17} {:>6} {:>7} {:>7} {:>8} {:>11} {:>11}",
                row.observation,
                s.exact,
                s.paired,
                s.groups,
                s.abstentions,
                row.both_teachers,
                row.shuffled.paired
            );
        }
        println!("Both labels counts prompts correct under both teaching conventions. Untrained and silent readouts gave no answers.");
    }
}

pub fn run(args: RoleArgs) -> Result<()> {
    args.seed
        .checked_add(u64::from(args.seeds - 1))
        .ok_or_else(|| BrainError::InvalidConfig("role-eval seed range overflows u64".into()))?;
    for step in 0..args.seeds {
        let report = trial(args.seed + u64::from(step), args.spiking)?;
        if args.json {
            println!(
                "{}",
                serde_json::to_string(&report).map_err(|e| BrainError::Task(e.to_string()))?
            );
        } else {
            report.print();
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    impl Example {
        fn entities(&self) -> [u64; 2] {
            self.target.map(|i| self.words[i])
        }

        fn markers(&self) -> [u64; 2] {
            self.target.map(|i| self.words[i ^ 1])
        }

        fn bag(&self) -> Sentence {
            let mut words = self.words;
            words.sort();
            words
        }
    }

    #[test]
    fn familiar_markers_but_new_combinations_and_new_entities() {
        for seed in [0, 42, u64::MAX] {
            let data = lesson(seed);
            let train: HashSet<_> = data.train.iter().map(Example::markers).collect();
            let test: HashSet<_> = data.test.iter().flatten().map(Example::markers).collect();
            assert_eq!((train.len(), test.len()), (8, 8));
            assert!(test.is_disjoint(&train));
            let familiar: HashSet<_> = train.into_iter().flatten().collect();
            assert_eq!(familiar.len(), 8);
            assert_eq!(familiar, test.into_iter().flatten().collect());
            let seen: HashSet<_> = data.train.iter().flat_map(Example::entities).collect();
            let novel: HashSet<_> = data
                .test
                .iter()
                .flatten()
                .flat_map(Example::entities)
                .collect();
            assert_eq!((seen.len(), novel.len()), (64, 64));
            assert!(seen.is_disjoint(&novel));
            assert!(familiar.is_disjoint(&seen) && familiar.is_disjoint(&novel));
            for partition in [
                &data.train,
                &data.test.into_iter().flatten().collect::<Vec<_>>(),
            ] {
                let mut balance = [[0; 4]; 2];
                let mut unique = HashSet::new();
                for example in partition {
                    assert!(unique.insert(example.words));
                    for (role, slot) in example.target.iter().enumerate() {
                        balance[role][*slot] += 1;
                    }
                }
                assert_eq!(balance, [[partition.len() / 4; 4]; 2]);
            }
        }
    }

    #[test]
    fn four_presentations_preserve_words_and_reverse_the_required_answers() {
        for group in lesson(7).test {
            let [a, b] = group[0].entities();
            assert_ne!(a, b);
            assert!(group.iter().all(|e| e.bag() == group[0].bag()));
            assert_eq!(
                group.each_ref().map(Example::entities),
                [[a, b], [b, a], [b, a], [a, b]]
            );
            // A response that is right in just one order scores no pair.
            let mut score = Score::default();
            score.record(
                [Some(group[0].target), None, None, Some(group[3].target)],
                &group,
            );
            assert_eq!(
                (score.exact, score.paired, score.groups, score.abstentions),
                (2, 0, 0, 2)
            );
        }
    }

    #[test]
    fn a_successful_readout_must_beat_unordered_and_permuted_controls() {
        let run = trial(42, false).unwrap();
        assert_eq!(
            (run.training, run.tests, run.pairs, run.groups),
            (64, 128, 64, 32)
        );
        let ordered = &run.observations[0];
        assert_eq!(ordered.learned.groups, run.groups);
        assert_eq!(ordered.both_teachers, run.tests);
        assert!(ordered.learned.paired > ordered.shuffled.paired);
        assert_eq!(run.observations[1].learned.paired, 0);
        for row in run.observations {
            assert_eq!((row.silent_answers, row.untrained_answers), (0, 0));
        }
    }

    #[test]
    fn rejects_seed_wraparound() {
        assert!(run(RoleArgs {
            seed: u64::MAX,
            seeds: 2,
            spiking: false,
            json: false
        })
        .is_err());
    }
}
