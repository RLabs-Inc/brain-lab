//! Output observation and prediction for continuous brain simulation.
//!
//! `ObservationWindow` reads output zone traces, scores each character by the
//! average trace of its assigned neurons, and tracks prediction accuracy,
//! token separation, and representation stability over time.

use std::collections::{HashMap, HashSet, VecDeque};
use std::ops::Range;

/// A single prediction from the output zone.
#[derive(Debug, Clone)]
pub struct Prediction {
    /// None when the output was silent or had no unique winner.
    pub predicted_char: Option<char>,
    /// Margin between top-1 and top-2 scores. Higher = more confident.
    pub confidence: f32,
    /// All characters sorted by score (descending).
    pub scores: Vec<(char, f32)>,
    /// Whether the prediction matches the expected next character.
    pub correct: bool,
}

/// Score one completed character. Reuse this snapshot for reward and display.
#[derive(Debug, Clone)]
pub struct ObservationSnapshot {
    pub prediction: Prediction,
    pub metrics: OnlineMetrics,
    pub separation: f32,
    pub stability: f32,
    pub top_neurons: Vec<(usize, f32)>,
}

/// A descriptive comparison on a sliding window of completed characters.
/// The same targets determine accuracy and the best constant guess. This
/// cannot establish learning or generalization on its own.
#[derive(Debug, Clone, Copy, Default)]
pub struct OnlineMetrics {
    pub count: usize,
    pub abstentions: usize,
    pub accuracy: f32,
    pub coverage: f32,
    pub majority_accuracy: f32,
    pub beats_majority: bool,
    pub trend_slope: f64,
}

#[derive(Debug, Clone, Copy)]
struct Outcome {
    predicted: Option<char>,
    expected: char,
}

impl Outcome {
    fn correct(self) -> bool {
        self.predicted == Some(self.expected)
    }
}

/// Observes the output zone of a continuous brain.
///
/// Tracks predictions, token separation, and representation stability
/// over a sliding window of observations.
pub struct ObservationWindow {
    output_zone: Range<usize>,
    char_patterns: HashMap<char, Vec<u32>>,
    vocab: Vec<char>,

    // Rolling history
    prediction_history: VecDeque<Outcome>,
    separation_history: VecDeque<f32>,
    stability_history: VecDeque<f32>,

    // For representation stability: last activation set per char
    last_active_neurons: HashMap<char, HashSet<usize>>,

    // Max history length
    max_history: usize,
}

impl ObservationWindow {
    /// Create a new observation window.
    ///
    /// - `output_zone`: the range of neuron indices in the output zone
    /// - `char_patterns`: mapping from character to output zone neuron indices
    /// - `vocab`: sorted vocabulary
    /// - `max_history`: maximum rolling window size (default: 100)
    pub fn new(
        output_zone: Range<usize>,
        char_patterns: HashMap<char, Vec<u32>>,
        vocab: Vec<char>,
        max_history: usize,
    ) -> Self {
        assert!(max_history > 0);
        Self {
            output_zone,
            char_patterns,
            vocab,
            prediction_history: VecDeque::new(),
            separation_history: VecDeque::new(),
            stability_history: VecDeque::new(),
            last_active_neurons: HashMap::new(),
            max_history,
        }
    }

    /// Read output traces and determine what the network predicts.
    ///
    /// `output_traces` should contain trace values for the output zone only
    /// (length = output_zone.len()). Each character is scored by the mean
    /// trace of its assigned neurons. The highest-scoring character is the
    /// prediction.
    ///
    /// `expected` is the character the network should predict (for accuracy
    /// tracking). Pass it to record correctness in the rolling history.
    pub fn predict(&mut self, output_traces: &[f32], expected: char) -> Prediction {
        assert_eq!(
            output_traces.len(),
            self.output_zone.len(),
            "output_traces length ({}) must match output zone size ({})",
            output_traces.len(),
            self.output_zone.len()
        );

        let mut scores: Vec<(char, f32)> = self
            .vocab
            .iter()
            .map(|&ch| {
                let pattern = &self.char_patterns[&ch];
                if pattern.is_empty() {
                    return (ch, 0.0);
                }
                // Pattern indices are absolute neuron indices in the output zone.
                // Convert to relative indices into the output_traces slice.
                let sum: f32 = pattern
                    .iter()
                    .map(|&idx| {
                        let relative = idx as usize - self.output_zone.start;
                        output_traces[relative]
                    })
                    .sum();
                (ch, sum / pattern.len() as f32)
            })
            .collect();

        scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        let winner = scores.first().copied().filter(|&(_, best)| {
            best > 0.0
                && scores.iter().all(|(_, score)| score.is_finite())
                && scores.get(1).is_none_or(|&(_, second)| best > second)
        });
        let predicted_char = winner.map(|(ch, _)| ch);
        let confidence = winner.map_or(0.0, |(_, best)| {
            best - scores.get(1).map_or(0.0, |&(_, second)| second)
        });
        let outcome = Outcome {
            predicted: predicted_char,
            expected,
        };
        let correct = outcome.correct();
        self.prediction_history.push_back(outcome);
        if self.prediction_history.len() > self.max_history {
            self.prediction_history.pop_front();
        }

        Prediction {
            predicted_char,
            confidence,
            scores,
            correct,
        }
    }

    /// Compute token separation: how distinct are character representations?
    ///
    /// For each pair of characters, compute the cosine distance between their
    /// trace vectors. Score = mean pairwise distance. 0 = all identical,
    /// 1 = all perfectly distinct.
    ///
    /// `output_traces` should be the output zone traces (length = output_zone.len()).
    pub fn token_separation(&mut self, output_traces: &[f32]) -> f32 {
        if self.vocab.len() < 2 || output_traces.iter().all(|&trace| trace == 0.0) {
            let sep = 0.0;
            self.push_separation(sep);
            return sep;
        }

        // Build per-char trace vectors
        let char_vectors: Vec<Vec<f32>> = self
            .vocab
            .iter()
            .map(|&ch| {
                self.char_patterns[&ch]
                    .iter()
                    .map(|&idx| {
                        let relative = idx as usize - self.output_zone.start;
                        output_traces[relative]
                    })
                    .collect()
            })
            .collect();

        // Mean pairwise normalized distance
        let mut total_distance = 0.0_f32;
        let mut pairs = 0u32;

        for i in 0..char_vectors.len() {
            for j in (i + 1)..char_vectors.len() {
                let dist = Self::normalized_distance(&char_vectors[i], &char_vectors[j]);
                total_distance += dist;
                pairs += 1;
            }
        }

        let sep = if pairs > 0 {
            total_distance / pairs as f32
        } else {
            0.0
        };

        self.push_separation(sep);
        sep
    }

    /// Compute representation stability for a character.
    ///
    /// Measures IoU (Intersection over Union) between the current set of
    /// "active" neurons (trace > threshold) and the last recorded set for
    /// the same character. Higher = more consistent representation.
    ///
    /// The threshold is the global mean of all output zone traces, so it
    /// distinguishes which of a char's neurons are above the zone average.
    pub fn representation_stability(&mut self, ch: char, output_traces: &[f32]) -> f32 {
        let pattern = match self.char_patterns.get(&ch) {
            Some(p) => p,
            None => {
                self.push_stability(0.0);
                return 0.0;
            }
        };

        // Global mean across entire output zone
        let global_mean = if output_traces.is_empty() {
            0.0
        } else {
            output_traces.iter().sum::<f32>() / output_traces.len() as f32
        };

        // Active = char's neurons with trace above the global zone mean
        let current_active: HashSet<usize> = pattern
            .iter()
            .filter(|&&idx| {
                let relative = idx as usize - self.output_zone.start;
                output_traces[relative] > global_mean
            })
            .map(|&idx| idx as usize)
            .collect();

        // No evidence of reproducibility on a first visit or two silent visits.
        let stability = self.last_active_neurons.get(&ch).map_or(0.0, |last| {
            let intersection = last.intersection(&current_active).count();
            let union = last.len() + current_active.len() - intersection;
            intersection as f32 / union.max(1) as f32
        });

        self.last_active_neurons.insert(ch, current_active);
        self.push_stability(stability);
        stability
    }

    /// Running accuracy over the last `window` observations.
    ///
    /// Returns 0.0 if no observations recorded.
    pub fn rolling_accuracy(&self, window: usize) -> f32 {
        let n = window.min(self.observation_count());
        let correct = self
            .prediction_history
            .iter()
            .rev()
            .take(n)
            .filter(|o| o.correct())
            .count();
        correct as f32 / n.max(1) as f32
    }

    pub fn online_metrics(&self) -> OnlineMetrics {
        let count = self.observation_count();
        if count == 0 {
            return OnlineMetrics::default();
        }
        let mut target_counts = HashMap::new();
        let mut abstentions = 0;
        for outcome in &self.prediction_history {
            *target_counts.entry(outcome.expected).or_insert(0usize) += 1;
            abstentions += usize::from(outcome.predicted.is_none());
        }
        let accuracy = self.rolling_accuracy(count);
        let majority_accuracy =
            target_counts.values().copied().max().unwrap_or(0) as f32 / count as f32;
        OnlineMetrics {
            count,
            abstentions,
            accuracy,
            coverage: (count - abstentions) as f32 / count as f32,
            majority_accuracy,
            beats_majority: count == self.max_history && accuracy > majority_accuracy,
            trend_slope: self.learning_trend().1,
        }
    }

    /// Score one completed character. Reuse this snapshot for reward and display.
    ///
    /// `output_traces` should be the output zone traces.
    /// `expected` is the expected next character.
    pub fn snapshot(&mut self, output_traces: &[f32], expected: char) -> ObservationSnapshot {
        let prediction = self.predict(output_traces, expected);
        let separation = self.token_separation(output_traces);
        let stability = self.representation_stability(expected, output_traces);
        let metrics = self.online_metrics();

        // Top neurons by trace value (absolute indices)
        let mut neuron_traces: Vec<(usize, f32)> = output_traces
            .iter()
            .enumerate()
            .map(|(i, &t)| (self.output_zone.start + i, t))
            .collect();
        let rank =
            |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
        if neuron_traces.len() > 10 {
            neuron_traces.select_nth_unstable_by(10, rank);
            neuron_traces.truncate(10);
        }
        neuron_traces.sort_unstable_by(rank);
        let top_neurons = neuron_traces;

        ObservationSnapshot {
            prediction,
            metrics,
            separation,
            stability,
            top_neurons,
        }
    }

    /// Number of observations recorded.
    pub fn observation_count(&self) -> usize {
        self.prediction_history.len()
    }

    /// Access the prediction history (for display sparklines etc.).
    pub fn prediction_history(&self) -> impl ExactSizeIterator<Item = bool> + '_ {
        self.prediction_history
            .iter()
            .map(|outcome| outcome.correct())
    }

    /// Access the separation history.
    pub fn separation_history(&self) -> &VecDeque<f32> {
        &self.separation_history
    }

    /// Access the stability history.
    pub fn stability_history(&self) -> &VecDeque<f32> {
        &self.stability_history
    }

    // ── Internal helpers ─────────────────────────────────────────────────

    fn push_separation(&mut self, score: f32) {
        self.separation_history.push_back(score);
        if self.separation_history.len() > self.max_history {
            self.separation_history.pop_front();
        }
    }

    fn push_stability(&mut self, score: f32) {
        self.stability_history.push_back(score);
        if self.stability_history.len() > self.max_history {
            self.stability_history.pop_front();
        }
    }

    /// Normalized distance between two equal-length vectors.
    /// Returns value in [0, 1]. 0 = identical, 1 = maximally different.
    ///
    /// Uses: 1 - cosine_similarity, clamped to [0, 1].
    /// If both vectors are zero, returns 0 (identical silence).
    /// If one is zero and the other is not, returns 1 (maximally different).
    fn normalized_distance(a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        let mut dot = 0.0_f32;
        let mut norm_a = 0.0_f32;
        let mut norm_b = 0.0_f32;

        for (&ai, &bi) in a.iter().zip(b.iter()) {
            dot += ai * bi;
            norm_a += ai * ai;
            norm_b += bi * bi;
        }

        let a_zero = norm_a < 1e-12;
        let b_zero = norm_b < 1e-12;

        if a_zero && b_zero {
            return 0.0; // both silent → identical
        }
        if a_zero || b_zero {
            return 1.0; // one active, one silent → maximally different
        }

        let cosine_sim = (dot / (norm_a.sqrt() * norm_b.sqrt())).clamp(-1.0, 1.0);
        (1.0 - cosine_sim).clamp(0.0, 1.0)
    }

    /// Is accuracy trending upward? Returns (positive, slope).
    ///
    /// Fits a least-squares line to the accuracy history (converted from
    /// the prediction history). A positive slope indicates rising recent accuracy.
    pub fn learning_trend(&self) -> (bool, f64) {
        // Convert prediction history to accuracy values
        let values: Vec<f64> = self
            .prediction_history()
            .map(|b| if b { 1.0 } else { 0.0 })
            .collect();
        let slope = linear_regression_slope(&values);
        (slope > 0.0, slope)
    }
}

/// Least-squares linear regression slope for evenly-spaced values.
///
/// Returns the slope of the best-fit line y = a + b*x where x = 0,1,2,...,n-1.
/// Positive slope = upward trend.
fn linear_regression_slope(values: &[f64]) -> f64 {
    let n = values.len();
    if n < 2 {
        return 0.0;
    }

    let n_f = n as f64;
    let sum_x: f64 = (n_f - 1.0) * n_f / 2.0; // 0 + 1 + ... + (n-1)
    let sum_x2: f64 = (n_f - 1.0) * n_f * (2.0 * n_f - 1.0) / 6.0;
    let sum_y: f64 = values.iter().sum();
    let sum_xy: f64 = values
        .iter()
        .enumerate()
        .map(|(i, &y)| i as f64 * y)
        .sum();

    let denominator = n_f * sum_x2 - sum_x * sum_x;
    if denominator.abs() < 1e-12 {
        return 0.0;
    }

    (n_f * sum_xy - sum_x * sum_y) / denominator
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper: create an ObservationWindow for "ab" with output zone [100, 200).
    /// 'a' → neurons [100..150), 'b' → neurons [150..200).
    fn make_ab_window() -> ObservationWindow {
        let output_zone = 100..200;
        let mut char_patterns = HashMap::new();
        char_patterns.insert('a', (100..150).map(|i| i as u32).collect());
        char_patterns.insert('b', (150..200).map(|i| i as u32).collect());
        let vocab = vec!['a', 'b'];
        ObservationWindow::new(output_zone, char_patterns, vocab, 100)
    }

    /// Helper: create traces where char 'a' neurons are high and 'b' are low.
    fn traces_favor_a() -> Vec<f32> {
        let mut traces = vec![0.0; 100]; // output zone has 100 neurons
        // 'a' neurons [0..50) in relative terms → high
        for t in traces[0..50].iter_mut() {
            *t = 0.8;
        }
        // 'b' neurons [50..100) → low
        for t in traces[50..100].iter_mut() {
            *t = 0.1;
        }
        traces
    }

    /// Helper: create traces where char 'b' neurons are high and 'a' are low.
    fn traces_favor_b() -> Vec<f32> {
        let mut traces = vec![0.0; 100];
        for t in traces[0..50].iter_mut() {
            *t = 0.1;
        }
        for t in traces[50..100].iter_mut() {
            *t = 0.8;
        }
        traces
    }

    /// Helper: uniform traces (no char is favored).
    fn traces_uniform() -> Vec<f32> {
        vec![0.5; 100]
    }

    // ── predict tests ────────────────────────────────────────────────────

    #[test]
    fn test_predict_returns_highest_scoring_char() {
        let mut window = make_ab_window();
        let pred = window.predict(&traces_favor_a(), 'a');
        assert_eq!(pred.predicted_char, Some('a'));
        assert!(pred.confidence > 0.0, "should have positive confidence");
    }

    #[test]
    fn test_predict_b_when_b_traces_high() {
        let mut window = make_ab_window();
        let pred = window.predict(&traces_favor_b(), 'b');
        assert_eq!(pred.predicted_char, Some('b'));
    }

    #[test]
    fn test_predict_correct_flag() {
        let mut window = make_ab_window();
        let pred_correct = window.predict(&traces_favor_a(), 'a');
        assert!(pred_correct.correct);

        let pred_wrong = window.predict(&traces_favor_a(), 'b');
        assert!(!pred_wrong.correct);
    }

    #[test]
    fn test_predict_scores_sorted_descending() {
        let mut window = make_ab_window();
        let pred = window.predict(&traces_favor_a(), 'a');
        assert!(pred.scores.len() == 2);
        assert!(pred.scores[0].1 >= pred.scores[1].1);
    }

    // ── token_separation tests ───────────────────────────────────────────

    #[test]
    fn test_token_separation_identical_traces_is_zero() {
        let mut window = make_ab_window();
        // All neurons have the same trace → chars activate identical values
        let sep = window.token_separation(&traces_uniform());
        assert!(
            sep < 0.01,
            "uniform traces should give near-zero separation, got {sep}"
        );
    }

    #[test]
    fn test_token_separation_disjoint_traces_is_high() {
        let mut window = make_ab_window();
        // 'a' neurons high, 'b' neurons zero → very different
        let mut traces = vec![0.0; 100];
        for t in traces[0..50].iter_mut() {
            *t = 1.0;
        }
        // 'b' neurons stay at 0
        let sep = window.token_separation(&traces);
        assert!(
            sep > 0.5,
            "disjoint activation should give high separation, got {sep}"
        );
    }

    #[test]
    fn test_token_separation_single_vocab_is_zero() {
        let output_zone = 0..100;
        let mut char_patterns = HashMap::new();
        char_patterns.insert('x', (0..100).map(|i| i as u32).collect());
        let vocab = vec!['x'];
        let mut window = ObservationWindow::new(output_zone, char_patterns, vocab, 100);
        let sep = window.token_separation(&vec![0.5; 100]);
        assert_eq!(sep, 0.0, "single char vocab → 0 separation");
    }

    // ── rolling_accuracy tests ───────────────────────────────────────────

    #[test]
    fn test_rolling_accuracy_empty() {
        let window = make_ab_window();
        assert_eq!(window.rolling_accuracy(10), 0.0);
    }

    #[test]
    fn test_rolling_accuracy_all_correct() {
        let mut window = make_ab_window();
        // Predict 'a' correctly 5 times
        for _ in 0..5 {
            window.predict(&traces_favor_a(), 'a');
        }
        assert!((window.rolling_accuracy(10) - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_rolling_accuracy_half_correct() {
        let mut window = make_ab_window();
        // 'a' favored → predict 'a'. Expected 'a' → correct, expected 'b' → wrong.
        window.predict(&traces_favor_a(), 'a'); // correct
        window.predict(&traces_favor_a(), 'b'); // wrong
        window.predict(&traces_favor_a(), 'a'); // correct
        window.predict(&traces_favor_a(), 'b'); // wrong
        assert!((window.rolling_accuracy(10) - 0.5).abs() < f32::EPSILON);
    }

    #[test]
    fn test_rolling_accuracy_window_smaller_than_history() {
        let mut window = make_ab_window();
        // 3 wrong, then 2 correct
        for _ in 0..3 {
            window.predict(&traces_favor_a(), 'b'); // wrong
        }
        for _ in 0..2 {
            window.predict(&traces_favor_a(), 'a'); // correct
        }
        // Window of 2: only last 2 (both correct)
        assert!((window.rolling_accuracy(2) - 1.0).abs() < f32::EPSILON);
        // Window of 5: 2 correct out of 5
        assert!((window.rolling_accuracy(5) - 0.4).abs() < f32::EPSILON);
    }

    // ── representation_stability tests ───────────────────────────────────

    #[test]
    fn test_stability_requires_a_previous_observation() {
        let mut window = make_ab_window();
        let stability = window.representation_stability('a', &traces_favor_a());
        assert_eq!(stability, 0.0);
    }

    #[test]
    fn test_stability_same_pattern_stays_high() {
        let mut window = make_ab_window();
        // Same traces twice → same active neurons → IoU = 1.0
        window.representation_stability('a', &traces_favor_a());
        let s2 = window.representation_stability('a', &traces_favor_a());
        assert!(
            (s2 - 1.0).abs() < f32::EPSILON,
            "identical traces should give stability 1.0, got {s2}"
        );
    }

    #[test]
    fn test_stability_different_pattern_decreases() {
        let mut window = make_ab_window();
        // First observation: 'a' neurons high
        window.representation_stability('a', &traces_favor_a());
        // Second observation: flip — 'a' neurons now low, 'b' neurons high
        // This means 'a's assigned neurons (relative 0..50) are now low.
        let s2 = window.representation_stability('a', &traces_favor_b());
        assert!(
            s2 < 0.5,
            "different activation pattern should reduce stability, got {s2}"
        );
    }

    // ── snapshot tests ───────────────────────────────────────────────────

    #[test]
    fn test_snapshot_assembles_all_fields() {
        let mut window = make_ab_window();
        let snap = window.snapshot(&traces_favor_a(), 'a');
        assert_eq!(snap.prediction.predicted_char, Some('a'));
        assert!(snap.prediction.correct);
        assert_eq!(snap.metrics.accuracy, 1.0);
        assert!(snap.separation >= 0.0);
        assert!(snap.stability >= 0.0);
        assert!(!snap.top_neurons.is_empty());
    }

    #[test]
    fn test_snapshot_top_neurons_sorted_by_trace() {
        let mut window = make_ab_window();
        let snap = window.snapshot(&traces_favor_a(), 'a');
        for pair in snap.top_neurons.windows(2) {
            assert!(
                pair[0].1 >= pair[1].1,
                "top neurons should be sorted descending by trace"
            );
        }
    }

    // ── history management tests ─────────────────────────────────────────

    #[test]
    fn test_history_respects_max_length() {
        let output_zone = 0..10;
        let mut char_patterns = HashMap::new();
        char_patterns.insert('a', (0..5).map(|i| i as u32).collect());
        char_patterns.insert('b', (5..10).map(|i| i as u32).collect());
        let vocab = vec!['a', 'b'];
        let mut window = ObservationWindow::new(output_zone, char_patterns, vocab, 5);

        let traces = vec![0.5; 10];
        for _ in 0..10 {
            window.predict(&traces, 'a');
        }
        assert_eq!(window.prediction_history().len(), 5);
    }

    #[test]
    fn test_observation_count_tracks_predictions() {
        let mut window = make_ab_window();
        assert_eq!(window.observation_count(), 0);
        window.predict(&traces_favor_a(), 'a');
        assert_eq!(window.observation_count(), 1);
        window.predict(&traces_favor_b(), 'b');
        assert_eq!(window.observation_count(), 2);
    }

    #[test]
    fn historical_cat_schedule_cannot_reward_zero_output() {
        let text = brain_tasks::TextPreset::Cat.expanded_text();
        let mut stream =
            crate::stream::TextStream::new(&text, 2000, crate::stream::TokenMode::Neuron, 42);
        let vocab = stream.vocab().to_vec();
        let patterns = vocab
            .iter()
            .enumerate()
            .map(|(i, &ch)| (ch, (i as u32 * 200..(i as u32 + 1) * 200).collect()))
            .collect();
        let mut window = ObservationWindow::new(0..2000, patterns, vocab, 100);
        let silent = vec![0.0; 2000];
        // Include all 800 completed characters from the historical 40,000 ticks.
        for _ in 0..800 {
            let snapshot = window.snapshot(&silent, stream.next_char());
            stream.advance();
            assert_eq!(snapshot.prediction.predicted_char, None);
            assert!(!snapshot.prediction.correct);
            assert_eq!(snapshot.prediction.confidence, 0.0);
            assert_eq!(snapshot.metrics.accuracy, 0.0);
            assert_eq!(snapshot.metrics.coverage, 0.0);
            assert_eq!(snapshot.stability, 0.0);
            assert!(!snapshot.metrics.beats_majority);
        }
        assert_eq!(window.online_metrics().abstentions, 100);
        assert!(window.online_metrics().majority_accuracy > 0.20);
    }

    #[test]
    fn nonzero_tie_is_a_miss_even_for_first_character() {
        let mut window = make_ab_window();
        let p = window.predict(&traces_uniform(), 'a');
        assert_eq!(p.predicted_char, None);
        assert!(!p.correct);
        assert_eq!(p.confidence, 0.0);
    }

    #[test]
    fn invalid_score_cannot_win() {
        let mut window = make_ab_window();
        let mut traces = traces_favor_a();
        traces[98] = f32::NAN;
        assert_eq!(window.predict(&traces, 'a').predicted_char, None);
    }

    #[test]
    fn empty_window_has_no_online_signal() {
        let metrics = make_ab_window().online_metrics();
        assert!(!metrics.beats_majority);
        assert_eq!(metrics.count, 0);
        assert_eq!(metrics.coverage, 0.0);
        assert_eq!(metrics.majority_accuracy, 0.0);
        assert_eq!(metrics.trend_slope, 0.0);
    }

    #[test]
    fn constant_answer_cannot_beat_uneven_targets_even_with_a_positive_trend() {
        let mut window = make_ab_window();
        for i in 0..100 {
            window.snapshot(&traces_favor_a(), if i < 10 { 'b' } else { 'a' });
        }
        let metrics = window.online_metrics();
        assert_eq!(metrics.accuracy, 0.9);
        assert_eq!(metrics.majority_accuracy, 0.9);
        assert!(metrics.trend_slope > 0.0);
        assert!(!metrics.beats_majority);
    }

    #[test]
    fn signal_requires_full_window_and_strict_improvement() {
        let mut window = make_ab_window();
        for i in 0..50 {
            window.predict(&traces_favor_a(), 'a');
            assert!(!window.online_metrics().beats_majority);
            window.predict(&traces_favor_b(), 'b');
            assert_eq!(window.online_metrics().beats_majority, i == 49);
        }
        let metrics = window.online_metrics();
        assert_eq!(metrics.accuracy, 1.0);
        assert_eq!(metrics.majority_accuracy, 0.5);
        assert_eq!(metrics.coverage, 1.0);
    }

    #[test]
    fn accuracy_and_majority_use_same_rolling_targets_including_abstentions() {
        let mut window = make_ab_window();
        for _ in 0..100 {
            window.predict(&traces_favor_b(), 'b');
        }
        for _ in 0..75 {
            window.predict(&traces_uniform(), 'a');
        }
        let metrics = window.online_metrics();
        assert_eq!(metrics.count, 100);
        assert_eq!(metrics.accuracy, 0.25);
        assert_eq!(metrics.coverage, 0.25);
        assert_eq!(metrics.abstentions, 75);
        assert_eq!(metrics.majority_accuracy, 0.75);
        assert!(!metrics.beats_majority);
    }

    #[test]
    fn single_character_is_its_own_perfect_baseline() {
        let patterns = HashMap::from([('x', vec![0])]);
        let mut window = ObservationWindow::new(0..1, patterns, vec!['x'], 2);
        assert_eq!(window.predict(&[0.0], 'x').predicted_char, None);
        for _ in 0..2 {
            assert!(window.predict(&[1.0], 'x').correct);
        }
        let metrics = window.online_metrics();
        assert_eq!(metrics.majority_accuracy, 1.0);
        assert!(!metrics.beats_majority);
    }

    // ── Session K: learning_trend tests ──────────────────────────────────

    #[test]
    fn test_learning_trend_positive_when_improving() {
        let mut window = make_ab_window();
        // First half wrong, second half correct → positive trend
        for _ in 0..20 {
            window.predict(&traces_favor_a(), 'b'); // wrong
        }
        for _ in 0..20 {
            window.predict(&traces_favor_a(), 'a'); // correct
        }
        let (positive, slope) = window.learning_trend();
        assert!(positive, "should detect positive trend, slope={slope}");
        assert!(slope > 0.0);
    }

    #[test]
    fn test_learning_trend_negative_when_degrading() {
        let mut window = make_ab_window();
        // First half correct, second half wrong → negative trend
        for _ in 0..20 {
            window.predict(&traces_favor_a(), 'a'); // correct
        }
        for _ in 0..20 {
            window.predict(&traces_favor_a(), 'b'); // wrong
        }
        let (positive, slope) = window.learning_trend();
        assert!(!positive, "should detect negative trend, slope={slope}");
        assert!(slope < 0.0);
    }

    #[test]
    fn test_learning_trend_flat_when_constant() {
        let mut window = make_ab_window();
        // All wrong → flat at 0
        for _ in 0..40 {
            window.predict(&traces_favor_a(), 'b'); // wrong
        }
        let (positive, slope) = window.learning_trend();
        assert!(!positive);
        assert!(slope.abs() < 1e-10, "flat should have near-zero slope, got {slope}");
    }

    #[test]
    fn test_linear_regression_slope_upward() {
        let values: Vec<f64> = (0..10).map(|i| i as f64).collect();
        let slope = linear_regression_slope(&values);
        assert!(
            (slope - 1.0).abs() < 1e-10,
            "slope of 0..10 should be 1.0, got {slope}"
        );
    }

    #[test]
    fn test_linear_regression_slope_flat() {
        let values = vec![5.0; 10];
        let slope = linear_regression_slope(&values);
        assert!(
            slope.abs() < 1e-10,
            "flat data should have zero slope, got {slope}"
        );
    }

    #[test]
    fn test_linear_regression_slope_downward() {
        let values: Vec<f64> = (0..10).map(|i| 9.0 - i as f64).collect();
        let slope = linear_regression_slope(&values);
        assert!(
            (slope + 1.0).abs() < 1e-10,
            "slope of 9..0 should be -1.0, got {slope}"
        );
    }

    #[test]
    fn test_linear_regression_slope_empty() {
        let slope = linear_regression_slope(&[]);
        assert_eq!(slope, 0.0);
    }
}
