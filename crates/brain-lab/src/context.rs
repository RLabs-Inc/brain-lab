//! Can a readout of recent spikes distinguish two equal cues from two different
//! cues? A balanced factorial design prevents either cue alone predicting the
//! target. The label is never injected into the spiking network.
use crate::reservoir::{Reservoir, INPUT, MIDDLE};
use crate::stream::{TextStream, TokenMode};
use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};

#[derive(Debug, clap::Args)]
pub struct ContextArgs {
    /// First seed for the connectivity, split and matched input perturbations
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Number of independent runs
    #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u32).range(1..))]
    seeds: u32,
    /// Ticks per symbol, including the last common symbol
    #[arg(long, default_value_t = 20, value_parser = clap::value_parser!(u32).range(1..))]
    ticks: u32,
    /// Weight on input-to-downstream synapses. Use 0 for a silence control.
    #[arg(long, default_value_t = 0.9)]
    input_weight: f32,
}

const TRAIN_PREFIXES: usize = 8;
const PREFIX: [char; 4] = ['p', 'q', 'r', 's'];

/// The two trials in a pair differ only at position 2. Complementary pairs
/// balance the second cue. The response is b after a repeat, c after a change.
struct Pair {
    prefix: [char; 2],
    patterns: [Vec<Vec<u32>>; 2],
    targets: [usize; 2],
}

fn episodes(rng: &mut StdRng) -> Vec<Pair> {
    let stream = TextStream::new("pqrsxyabc", INPUT, TokenMode::Neuron, 0);
    let mut prefixes: Vec<_> = PREFIX
        .into_iter()
        .flat_map(|a| PREFIX.map(|b| [a, b]))
        .collect();
    prefixes.shuffle(rng);
    let mut noisy = |ch| {
        let mut active = stream.pattern_for(ch).unwrap().to_vec();
        let mut other: Vec<_> = (0..INPUT as u32).filter(|i| !active.contains(i)).collect();
        active.shuffle(rng);
        other.shuffle(rng);
        active[..2].copy_from_slice(&other[..2]);
        active
    };
    let mut pairs = Vec::new();
    for prefix in prefixes {
        let [p, q] = prefix.map(&mut noisy);
        let [x, y] = ['x', 'y'].map(&mut noisy);
        let [u, v] = ['x', 'y'].map(&mut noisy);
        let end = noisy('a');
        for (j, second) in [u, v].into_iter().enumerate() {
            let patterns = [&x, &y].map(|first| {
                vec![
                    p.clone(),
                    q.clone(),
                    first.clone(),
                    second.clone(),
                    end.clone(),
                ]
            });
            pairs.push(Pair {
                prefix,
                patterns,
                targets: [j, 1 - j],
            });
        }
    }
    pairs
}

/// Online local rule, one prototype per next symbol. Each synapse needs
/// only the presynaptic trace, the active teaching symbol and a count.
/// Nearest-centroid prediction is linear in the traces plus a class bias.
struct Readout {
    mean: [Vec<f64>; 2],
    seen: [u32; 2],
}
impl Readout {
    fn new(n: usize) -> Self {
        Self {
            mean: [vec![0.0; n], vec![0.0; n]],
            seen: [0, 0],
        }
    }
    fn learn(&mut self, x: &[f32], symbol: usize) {
        self.seen[symbol] += 1;
        for (w, &v) in self.mean[symbol].iter_mut().zip(x) {
            *w += (v as f64 - *w) / self.seen[symbol] as f64;
        }
    }
    fn predict(&self, x: &[f32]) -> Option<usize> {
        if self.seen.contains(&0) || !x.iter().any(|&v| v > 0.0) {
            return None;
        }
        let margin = self.mean[0]
            .iter()
            .zip(&self.mean[1])
            .zip(x)
            .map(|((&a, &b), &v)| (b - a) * (2.0 * v as f64 - a - b))
            .sum::<f64>();
        (margin.is_finite() && margin.abs() > 1e-12).then_some(usize::from(margin > 0.0))
    }
}

#[derive(Default, Debug)]
struct Score {
    correct: usize,
    both: usize,
    abstained: usize,
    trials: usize,
}

impl Score {
    fn record(&mut self, predictions: [Option<usize>; 2], targets: [usize; 2]) {
        let hits = predictions
            .iter()
            .zip(targets)
            .filter(|(a, b)| **a == Some(*b))
            .count();
        self.correct += hits;
        self.both += usize::from(hits == 2);
        self.abstained += predictions.iter().filter(|p| p.is_none()).count();
        self.trials += 2;
    }
}

const METHODS: [&str; 4] = [
    "middle traces",
    "input traces",
    "shuffled targets",
    "sensory only",
];

fn trial(args: &ContextArgs, seed: u64) -> brain_core::Result<[Score; 4]> {
    let mut rng = StdRng::seed_from_u64(seed);
    // Hash-based wiring uses adjacent synapse IDs. Space the seeds widely.
    let wiring = rng.gen::<u32>();
    let pairs = episodes(&mut rng);
    let split = TRAIN_PREFIXES * 2;
    debug_assert!(pairs[split..].iter().all(|test| pairs[..split]
        .iter()
        .all(|train| test.prefix != train.prefix)));
    let mut shuffled: Vec<_> = pairs[..split]
        .iter()
        .flat_map(|pair| pair.targets)
        .collect();
    shuffled.shuffle(&mut rng);
    let mut scores: [Score; 4] = std::array::from_fn(|_| Score::default());
    let mut readouts = [MIDDLE, INPUT, MIDDLE, MIDDLE].map(Readout::new);
    let mut brain = Reservoir::new(wiring, args.input_weight)?;
    for feedback in [true, false] {
        if !feedback {
            brain.keep_sensory_only();
        }
        let methods = if feedback { 0..3 } else { 3..4 };
        for (pair_id, pair) in pairs.iter().enumerate() {
            let mut predictions = [[None; 2]; 4];
            for (j, pattern) in pair.patterns.iter().enumerate() {
                brain.present(pattern, args.ticks)?;
                for method in methods.clone() {
                    let x = if method == 1 {
                        brain.input()
                    } else {
                        brain.middle()
                    };
                    if pair_id < split {
                        let label = if method == 2 {
                            shuffled[2 * pair_id + j]
                        } else {
                            pair.targets[j]
                        };
                        readouts[method].learn(x, label);
                    } else {
                        predictions[method][j] = readouts[method].predict(x);
                    }
                }
            }
            if pair_id >= split {
                for method in methods.clone() {
                    scores[method].record(predictions[method], pair.targets);
                }
            }
        }
    }
    Ok(scores)
}

pub fn run(args: ContextArgs) -> Result<(), Box<dyn std::error::Error>> {
    println!(
        "Frozen spiking network · trained two-symbol readout · {} ticks/character · sensory weight {}",
        args.ticks, args.input_weight
    );
    println!("Predict b after xxa or yya, c after xya or yxa. Two leading characters are held out by prefix.");
    println!("Each seed uses 32 training and 32 test examples. A constant answer scores 16/32 and 0/16 pairs.");
    println!("Sensory only keeps input → downstream connections and each neuron's own dynamics.");
    println!(
        "{:>10}  {:<18} {:>10} {:>12} {:>12}",
        "seed", "readout", "correct", "both correct", "abstentions"
    );
    for i in 0..args.seeds {
        let seed = args.seed.wrapping_add(i as u64);
        for (name, s) in METHODS.iter().zip(trial(&args, seed)?) {
            println!(
                "{seed:>10}  {name:<18} {:>10} {:>12} {:>12}",
                format!("{}/{}", s.correct, s.trials),
                format!("{}/{}", s.both, s.trials / 2),
                s.abstained
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disconnected_input_leaves_both_middle_readouts_silent() {
        let args = ContextArgs {
            seed: 42,
            seeds: 1,
            ticks: 4,
            input_weight: 0.0,
        };
        let [middle, input, shuffled, sensory] = trial(&args, args.seed).unwrap();
        assert_eq!(input.trials, 32);
        assert!(input.abstained < input.trials);
        for s in [middle, shuffled, sensory] {
            assert_eq!(s.trials, 32);
            assert_eq!(s.abstained, s.trials);
            assert_eq!((s.correct, s.both), (0, 0));
        }
    }

    #[test]
    fn split_is_by_prefix_and_paired_trials_change_only_one_cue() {
        let cases = episodes(&mut StdRng::seed_from_u64(42));
        assert_eq!(cases.len(), 32);
        for pair in &cases {
            assert_ne!(pair.targets[0], pair.targets[1]);
            assert_ne!(pair.patterns[0][2], pair.patterns[1][2]);
            assert_eq!(pair.patterns[0][..2], pair.patterns[1][..2]);
            assert_eq!(pair.patterns[0][3..], pair.patterns[1][3..]);
        }
        let (train, test) = cases.split_at(TRAIN_PREFIXES * 2);
        for pair in test {
            assert!(train.iter().all(|p| p.prefix != pair.prefix));
        }
    }
    #[test]
    fn readout_needs_training_and_abstains_on_silence_or_equidistance() {
        let mut r = Readout::new(2);
        let x = [0.5, 0.0];
        let y = [0.0, 1.0];
        assert_eq!(r.predict(&x), None);
        r.learn(&x, 0);
        r.learn(&y, 1);
        assert_eq!(r.predict(&x), Some(0));
        assert_eq!(r.predict(&y), Some(1));
        assert_eq!(r.predict(&[0.25, 0.5]), None);
        assert_eq!(r.predict(&[0.0, 0.0]), None);
    }
}
