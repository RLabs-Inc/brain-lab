//! Online associative memory. A fixed grammar supplies the owner, item and
//! value. Cues come from either a signed random code or Metal spike traces.
//! Only the readout weights retain associations across turns.

use crate::reservoir::{Reservoir, INPUT};
use brain_core::{BrainError, Result};
use rand::{rngs::StdRng, seq::index, seq::SliceRandom, Rng, SeedableRng};
use std::collections::{hash_map::DefaultHasher, HashMap};
use std::hash::{Hash, Hasher};
use std::io::{self, BufRead, IsTerminal, Write};

#[derive(Debug, Clone, Copy, PartialEq, clap::ValueEnum)]
enum Control {
    /// Use individual middle-layer traces, dropping pairwise interactions
    SingleTraces,
    /// Read pairs of input traces directly, bypassing the middle layer
    InputTraces,
    /// Keep only input-to-downstream synapses, preserving neuron dynamics
    SensoryOnly,
}

/// Test online associations with a fixed grammar, or run a paired recall benchmark.
#[derive(Debug, Clone, clap::Args)]
#[command(
    after_help = "With no dialogue option, run the paired recall benchmark.\n\
    Grammar example\n  Mira has the red key. Sol has the blue key. Which key does Mira have?\n\
    Use one word per name, value and object. Each session starts empty."
)]
pub struct BindingArgs {
    /// Read statements and questions from stdin until EOF
    #[arg(long, conflicts_with = "text")]
    interactive: bool,

    /// Process a dialogue of statements and questions
    #[arg(long)]
    text: Option<String>,

    /// Use pairs of Metal spike traces as cues for the associative memory
    #[arg(long)]
    spiking: bool,

    /// Change one component of the spiking experiment
    #[arg(long, requires = "spiking", value_enum)]
    control: Option<Control>,

    /// Sensory weight for --spiking (default 0.9). Use 0 to disconnect the input.
    #[arg(long, requires = "spiking")]
    input_weight: Option<f32>,

    /// Seed for distributed representations and benchmark episodes
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Number of consecutive seeds in the benchmark
    #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u32).range(1..),
        conflicts_with_all = ["text", "interactive"])]
    seeds: u32,

    /// Number of counterfactual pairs per seed
    #[arg(long, default_value_t = 32, value_parser = clap::value_parser!(u32).range(1..),
        conflicts_with_all = ["text", "interactive"])]
    pairs: u32,

    /// Unrelated updates between the target statements and the question
    #[arg(long, default_value_t = 16, value_parser = clap::value_parser!(u32).range(0..=4096),
        conflicts_with_all = ["text", "interactive"])]
    distractors: u32,
}

const INPUTS: usize = 512;
const ACTIVE: usize = 32;
const OUTPUTS: usize = 128;
type Pattern = [f32; OUTPUTS];

fn encoder(symbol: impl Hash) -> StdRng {
    let mut hasher = DefaultHasher::new();
    symbol.hash(&mut hasher);
    StdRng::seed_from_u64(hasher.finish())
}

fn sign(rng: &mut StdRng) -> f32 {
    if rng.gen() {
        1.0
    } else {
        -1.0
    }
}

type Cue = Vec<(usize, f32)>;

/// Sparse quadratic features. Their dot product equals the square of the
/// original dot product, suppressing partial matches. Keep only one copy
/// of each symmetric term, scaling off-diagonals to preserve both halves.
fn coactivity(traces: &[(usize, f32)]) -> Cue {
    let mut out = Vec::with_capacity(traces.len() * (traces.len() + 1) / 2);
    for (row, &(i, x)) in traces.iter().enumerate() {
        let base = i * (i + 1) / 2;
        for &(j, y) in &traces[..row] {
            debug_assert!(j < i);
            out.push((base + j, std::f32::consts::SQRT_2 * x * y));
        }
        out.push((base + i, x * x));
    }
    out
}

struct Cues {
    seed: u64,
    reservoir: Option<Reservoir>,
    control: Option<Control>,
}

impl Cues {
    fn new(seed: u64, input_weight: Option<f32>, control: Option<Control>) -> Result<Self> {
        let mut reservoir = input_weight
            .map(|weight| Reservoir::new(StdRng::seed_from_u64(seed).gen(), weight))
            .transpose()?;
        if let (Some(brain), Some(Control::SensoryOnly)) = (&mut reservoir, control) {
            brain.keep_sensory_only();
        }
        Ok(Self {
            seed,
            reservoir,
            control,
        })
    }

    fn encode(&mut self, name: &str, item: &str) -> Result<Cue> {
        if let Some(brain) = &mut self.reservoir {
            // Two independent sensory populations. No value or joint ID
            // enters the network. The readout only sees spike traces.
            let mut pattern = Vec::with_capacity(20);
            for (offset, word) in [(0, name), (INPUT / 2, item)] {
                let mut rng = encoder((self.seed, word));
                pattern.extend(
                    index::sample(&mut rng, INPUT / 2, 10)
                        .into_iter()
                        .map(|i| (offset + i) as u32),
                );
            }
            brain.present(&[pattern], 20)?;
            let activity = match self.control {
                Some(Control::InputTraces) => brain.input(),
                _ => brain.middle(),
            };
            let traces: Cue = activity
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, x)| x > 0.0)
                .collect();
            Ok(if self.control == Some(Control::SingleTraces) {
                traces
            } else {
                coactivity(&traces)
            })
        } else {
            let mut rng = encoder((self.seed, name, item));
            Ok(index::sample(&mut rng, INPUTS, ACTIVE)
                .into_iter()
                .map(|i| (i, sign(&mut rng)))
                .collect())
        }
    }
}

/// The vocabulary supplies candidate value patterns for decoding.
/// The associative memory stores no owner names or object IDs.
struct Memory {
    seed: u64,
    // Keyed by active neuron or neuron-pair index. Allocate on first use.
    weights: HashMap<usize, Pattern>,
    vocabulary: Vec<(String, Pattern)>,
}

impl Memory {
    fn new(cues: &Cues) -> Self {
        Self {
            seed: cues.seed,
            weights: HashMap::new(),
            vocabulary: Vec::new(),
        }
    }

    fn read(&self, cue: &[(usize, f32)]) -> Pattern {
        let mut y = [0.0; OUTPUTS];
        for &(i, x) in cue {
            let Some(row) = self.weights.get(&i) else {
                continue;
            };
            for (output, weight) in y.iter_mut().zip(row) {
                *output += x * weight;
            }
        }
        y
    }

    fn learn(&mut self, cue: &[(usize, f32)], value: &str) -> bool {
        let energy: f32 = cue.iter().map(|(_, x)| x * x).sum();
        if !energy.is_finite() || energy <= f32::EPSILON {
            return false;
        }
        let y = self.read(cue);
        let target = match self.vocabulary.iter().find(|(v, _)| v == value) {
            Some((_, pattern)) => *pattern,
            None => {
                let mut rng = encoder((self.seed, value));
                let pattern = std::array::from_fn(|_| sign(&mut rng));
                self.vocabulary.push((value.to_owned(), pattern));
                pattern
            }
        };
        // Normalized delta rule. Each active synapse needs only presynaptic
        // activity and its own output neuron's error.
        for &(i, x) in cue {
            let row = self.weights.entry(i).or_insert([0.0; OUTPUTS]);
            for (j, weight) in row.iter_mut().enumerate() {
                *weight += x * (target[j] - y[j]) / energy;
            }
        }
        true
    }

    fn recall(&self, cue: &[(usize, f32)]) -> Option<&str> {
        // Familiar items can partially activate the readout for a new owner.
        // Require 90% of cue energy to hit previously trained connections.
        let mut total = 0.0;
        let mut familiar = 0.0;
        for &(i, x) in cue {
            total += x * x;
            if self.weights.contains_key(&i) {
                familiar += x * x;
            }
        }
        if total <= f32::EPSILON || familiar < 0.9 * total {
            return None;
        }
        let y = self.read(cue);
        let mut best = (None, 0.0_f32);
        let mut second = 0.0_f32;
        for (value, pattern) in &self.vocabulary {
            let score = y.iter().zip(pattern).map(|(a, b)| a * b).sum::<f32>() / OUTPUTS as f32;
            if score > best.1 {
                second = best.1;
                best = (Some(value.as_str()), score);
            } else {
                second = second.max(score);
            }
        }
        // A fresh write has unit projection. Reject weak and ambiguous matches.
        if best.1 >= 0.5 && best.1 - second >= 0.1 {
            best.0
        } else {
            None
        }
    }
}

struct Session {
    cues: Cues,
    memory: Memory,
}

impl Session {
    fn new(cues: Cues) -> Self {
        Self {
            memory: Memory::new(&cues),
            cues,
        }
    }

    fn turn(&mut self, sentence: &str) -> Result<Option<&str>> {
        let lower = sentence.trim_end_matches(['.', '?']).to_lowercase();
        let words: Vec<_> = lower.split_whitespace().collect();
        match words.as_slice() {
            [name, "has", "the" | "a" | "an", value, item] | [name, "has", value, item]
                if !sentence.ends_with('?') && !matches!(*value, "the" | "a" | "an") =>
            {
                let cue = self.cues.encode(name, item)?;
                if self.memory.learn(&cue, value) {
                    Ok(None)
                } else {
                    Ok(Some("No activity. Fact was not recorded."))
                }
            }
            ["which" | "what", item, "does", name, "have"] => {
                let cue = self.cues.encode(name, item)?;
                Ok(Some(self.memory.recall(&cue).unwrap_or("I don't know.")))
            }
            _ => Err(BrainError::Task(
                "Try 'Mira has the red key.' or 'Which key does Mira have?'".into(),
            )),
        }
    }
}

#[derive(Default, Debug, PartialEq)]
struct Score {
    correct: u64,
    both: u64,
    abstentions: u64,
    unknown_rejected: u64,
}

impl Score {
    fn record(&mut self, hits: usize) {
        self.correct += hits as u64;
        self.both += u64::from(hits == 2);
    }
}

/// In each pair only two value assignments change. The owner being queried,
/// the order of presentation, and every distractor stay fixed. Both episodes
/// start with empty weights and the question never supplies the answer.
fn benchmark(mut cues: Cues, pairs: u32, distractors: u32) -> Result<[Score; 3]> {
    let seed = cues.seed;
    let mut scores = [Score::default(), Score::default(), Score::default()];
    for pair in 0..pairs {
        // Length sweeps extend each episode with additional distractors
        // while keeping the query and all preceding facts identical.
        let mut rng = encoder(("episode", seed, pair));
        let prefix = format!("p{pair}n");
        let names: Vec<_> = (0..distractors + 2)
            .map(|i| format!("{prefix}{i}"))
            .collect();
        let query_index = rng.gen_range(0..2);
        let query = &names[query_index];
        let labels = [format!("v{pair}a"), format!("v{pair}b")];
        let mut values: Vec<_> = names.iter().map(|_| rng.gen_range(0..2)).collect();
        let mut shuffled: Vec<usize> = (0..names.len()).collect();
        shuffled.shuffle(&mut rng);
        // Match spike patterns across both assignments and the control.
        // Generate a fresh response for the query, as in a real session.
        let patterns = names
            .iter()
            .map(|name| cues.encode(name, "key"))
            .collect::<Result<Vec<_>>>()?;
        let probe = cues.encode(query, "key")?;
        let novel = cues.encode(&format!("{prefix}new"), "key")?;
        let mut hits = [0; 3];
        for flip in 0..2 {
            values[0] = flip;
            values[1] = 1 - flip;
            let mut memory = Memory::new(&cues);
            let mut control = Memory::new(&cues);
            for (i, &v) in values.iter().enumerate() {
                memory.learn(&patterns[i], &labels[v]);
                control.learn(&patterns[shuffled[i]], &labels[v]);
            }
            let expected = labels[values[query_index]].as_str();
            let predictions = [
                memory.recall(&probe),
                control.recall(&probe),
                Some(labels[*values.last().unwrap()].as_str()),
            ];
            for (i, prediction) in predictions.into_iter().enumerate() {
                scores[i].abstentions += u64::from(prediction.is_none());
                hits[i] += usize::from(prediction == Some(expected));
            }
            // The most recent value always gives a false answer here.
            scores[0].unknown_rejected += u64::from(memory.recall(&novel).is_none());
            scores[1].unknown_rejected += u64::from(control.recall(&novel).is_none());
        }
        for (score, n) in scores.iter_mut().zip(hits) {
            score.record(n);
        }
    }
    Ok(scores)
}

fn dialogue(memory: &mut Session, text: &str, echo: bool) -> Result<()> {
    for sentence in text
        .split_inclusive(['.', '?', '\n'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        match memory.turn(sentence)? {
            Some(answer) => println!("{answer}"),
            None if echo => println!("Recorded."),
            None => {}
        }
    }
    Ok(())
}

pub fn run(args: BindingArgs) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let weight = args.spiking.then_some(args.input_weight.unwrap_or(0.9));
    let cues = |seed| Cues::new(seed, weight, args.control);
    let mode = match weight {
        Some(w) => {
            let readout = match args.control {
                Some(Control::SingleTraces) => "single middle traces",
                Some(Control::InputTraces) => "input trace pairs",
                Some(Control::SensoryOnly) => "middle trace pairs, sensory only",
                None => "middle trace pairs",
            };
            format!("Metal {readout} (weight {w})")
        }
        None => "CPU signed cues".to_string(),
    };
    if let Some(text) = args.text {
        dialogue(&mut Session::new(cues(args.seed)?), &text, false)?;
    } else if args.interactive {
        let terminal = io::stdin().is_terminal();
        let mut memory = Session::new(cues(args.seed)?);
        let mut lines = io::stdin().lock().lines();
        if terminal {
            println!("{mode} with a fixed grammar. Ctrl-D ends this session.");
            println!("Try 'Mira has the red key.' and 'Which key does Mira have?'");
        }
        loop {
            if terminal {
                print!("> ");
                io::stdout().flush()?;
            }
            let Some(line) = lines.next() else { break };
            if let Err(err) = dialogue(&mut memory, &line?, terminal) {
                if !terminal {
                    return Err(err.into());
                }
                eprintln!("{err}");
            }
        }
    } else {
        println!(
            "{mode} · {} swapped pairs per seed · {} distractors",
            args.pairs, args.distractors
        );
        println!("Each pair asks the same question twice with the two values exchanged.");
        println!(
            "Abstentions count missed known facts. Unknowns count correct refusals for new owners."
        );
        println!(
            "{:>10}  {:<16} {:>14} {:>14} {:>14} {:>14}",
            "seed", "method", "correct", "both correct", "abstentions", "unknowns"
        );
        for i in 0..args.seeds {
            let seed = args.seed.wrapping_add(i as u64);
            let results = benchmark(cues(seed)?, args.pairs, args.distractors)?;
            for (method, s) in ["associative", "shuffled owners", "most recent"]
                .iter()
                .zip(results)
            {
                println!(
                    "{seed:>10}  {method:<16} {:>14} {:>14} {:>14} {:>14}",
                    format!("{}/{}", s.correct, 2 * args.pairs as u64),
                    format!("{}/{}", s.both, args.pairs),
                    s.abstentions,
                    format!("{}/{}", s.unknown_rejected, 2 * args.pairs as u64)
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
    fn trace_pairs_suppress_partial_matches_and_preserve_self_similarity() {
        let a = coactivity(&[(1, 0.6), (5, 0.8)]);
        let b = coactivity(&[(0, 0.8), (1, 0.6)]);
        let dot = |a: &Cue, b: &Cue| {
            a.iter()
                .flat_map(|(i, x)| {
                    b.iter()
                        .filter(move |(j, _)| i == j)
                        .map(move |(_, y)| x * y)
                })
                .sum::<f32>()
        };
        assert!((dot(&a, &a) - 1.0).abs() < 1e-6);
        assert!((dot(&a, &b) - 0.36 * 0.36).abs() < 1e-6);
    }

    #[test]
    fn strong_overlap_alone_does_not_authorize_a_guess() {
        let mut memory = Memory::new(&Cues::new(42, None, None).unwrap());
        memory.learn(&[(1, 1.0)], "red");
        assert_eq!(memory.recall(&[(1, 1.0)]), Some("red"));
        assert_eq!(memory.recall(&[(1, 1.0), (2, 1.0)]), None);
    }

    #[test]
    fn dialogue_rebinds_one_object_and_keeps_other_facts() {
        for weight in [None, Some(0.9)] {
            let mut m = Session::new(Cues::new(42, weight, None).unwrap());
            let ask = "Which key does Mira have?";
            assert_eq!(m.turn(ask).unwrap(), Some("I don't know."));
            dialogue(
                &mut m,
                "Mira has the red key. Sol has a blue key. Mira has an orange pen.",
                false,
            )
            .unwrap();
            assert_eq!(m.turn(ask).unwrap(), Some("red"));
            assert_eq!(m.turn("Which pen does MIRA have?").unwrap(), Some("orange"));
            assert_eq!(
                m.turn("Which key does Ian have?").unwrap(),
                Some("I don't know.")
            );
            m.turn("Mira has a green key.").unwrap();
            assert_eq!(m.turn(ask).unwrap(), Some("green"));
            assert_eq!(m.turn("What key does Sol have?").unwrap(), Some("blue"));
            assert_eq!(m.turn("Which pen does Mira have?").unwrap(), Some("orange"));
        }
    }

    #[test]
    fn disconnected_sensory_synapses_prevent_binding() {
        let mut m = Session::new(Cues::new(42, Some(0.0), None).unwrap());
        let answer = m.turn("Mira has the red key.").unwrap();
        assert_eq!(answer, Some("No activity. Fact was not recorded."));
        assert!(m.memory.vocabulary.is_empty());
        assert_eq!(
            m.turn("Which key does Mira have?").unwrap(),
            Some("I don't know.")
        );
        // Disconnecting the projection leaves the upstream control intact.
        let mut input = Session::new(Cues::new(42, Some(0.0), Some(Control::InputTraces)).unwrap());
        assert_eq!(input.turn("Mira has the red key.").unwrap(), None);
        assert_eq!(
            input.turn("Which key does Mira have?").unwrap(),
            Some("red")
        );
    }

    #[test]
    fn controls_require_spiking_and_do_not_silently_change_cpu_mode() {
        use crate::cli::{Cli, Commands};
        use clap::Parser;
        let parse = |options: &[&str]| {
            Cli::try_parse_from(
                ["brain-lab", "binding"]
                    .into_iter()
                    .chain(options.iter().copied()),
            )
        };
        assert!(parse(&["--control", "input-traces"]).is_err());
        assert!(parse(&["--input-weight", "0.2"]).is_err());
        let parsed = parse(&[
            "--spiking",
            "--control",
            "sensory-only",
            "--text",
            "Mira has a red key.",
        ])
        .unwrap();
        let Some(Commands::Binding(args)) = parsed.command else {
            panic!("binding expected")
        };
        assert_eq!(args.control, Some(Control::SensoryOnly));
        assert_eq!(args.text.as_deref(), Some("Mira has a red key."));
    }

    #[test]
    fn malformed_input_cannot_write_a_binding() {
        let mut m = Session::new(Cues::new(123, None, None).unwrap());
        for sentence in [
            "Mira has the key.",
            "Mira has the red key?",
            "What is a key?",
        ] {
            assert!(m.turn(sentence).is_err());
        }
        assert!(m.memory.vocabulary.is_empty());
    }

    #[test]
    fn recall_depends_on_weights_and_abstains_on_ties() {
        let mut cues = Cues::new(9, None, None).unwrap();
        let mut m = Memory::new(&cues);
        let cue = cues.encode("ione", "moon").unwrap();
        m.learn(&cue, "zephyr");
        assert_eq!(m.recall(&cue), Some("zephyr"));
        m.weights.clear();
        assert_eq!(m.recall(&cue), None);
        m.learn(&cue, "zephyr");
        m.vocabulary.push(("alias".into(), m.vocabulary[0].1));
        assert_eq!(m.recall(&cue), None);
    }

    #[test]
    fn paired_recall_is_repeatable_and_beats_controls() {
        let results = benchmark(Cues::new(42, None, None).unwrap(), 32, 16).unwrap();
        assert_eq!(
            results,
            benchmark(Cues::new(42, None, None).unwrap(), 32, 16).unwrap()
        );
        let [memory, shuffled, recent] = results;
        assert!(memory.both >= 28, "{memory:?}");
        assert!(memory.both > shuffled.both);
        assert!(memory.unknown_rejected >= 60);
        assert_eq!(recent.correct, 32);
        assert_eq!(recent.both, 0);
    }
}
