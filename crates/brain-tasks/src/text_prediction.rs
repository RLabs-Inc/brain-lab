//! Text Prediction Task — character-level next-character prediction
//!
//! The core learning task from 40+ sessions of brain-rust: can silicon learn
//! sequential structure the way Dante learned English from YouTube?
//!
//! Training loop per character:
//!   1. Inject current char on INPUT using signal waveform (with epoch noise)
//!   2. Cascade until quiescence
//!   3. Measure prediction: C_diff on OUTPUT traces
//!   4. Teach: inject next char on OUTPUT (with teach noise)
//!   5. Reward: multi-chemical or simple dopamine based on C_diff
//!
//! Testing loop (SEPARATE phase, after training):
//!   1. Zero ALL traces (clean measurement)
//!   2. Inject base pattern (no noise) using signal waveform
//!   3. Cascade
//!   4. Measure C_diff and D_diff (no reward applied)
//!
//! "Honest measurement means comparing correct against ALL others,
//!  not against one randomly-selected other character" — Session 39

use brain_core::{
    Neurochemistry, TokenEncoding, NoiseSchedule,
};

// ────────────────────────────────────────────────────────────────
// Text Presets
// ────────────────────────────────────────────────────────────────

/// Named text presets with increasing difficulty.
///
/// micro/l1-l5 are disambiguation tasks from the reference implementation.
/// cat/rhyme are simpler pattern tasks. rabbit/fox/bear are short stories.
/// "all" concatenates all three stories. "custom" takes arbitrary text.
#[derive(Debug, Clone, PartialEq)]
pub enum TextPreset {
    /// "xab yac " — minimal disambiguation (context distance = 1 char)
    Micro,
    /// "red the blue that " — simplest disambiguation (context distance 4-5 chars)
    L1,
    /// "red the cat blue that dog " — disambiguation with noise words
    L2,
    /// "red the cat sat blue that dog ran " — longer context between disambiguation
    L3,
    /// "once the rabbit ran but that fox ran " — natural-ish English
    L4,
    /// "red the cat ran blue that dog sat " — multiple disambiguation types
    L5,
    /// "the cat sat on the mat " — simple repeated pattern
    Cat,
    /// "cat bat rat sat mat hat pat vat " — rhyming pattern
    Rhyme,
    /// Short story about a rabbit
    Rabbit,
    /// Short story about a fox
    Fox,
    /// Short story about a bear
    Bear,
    /// All three stories concatenated
    All,
    /// User-provided text
    Custom(String),
}

impl TextPreset {
    /// Get the base text pattern (single repeat unit) for a preset.
    pub fn base_text(&self) -> &str {
        match self {
            TextPreset::Micro => "xab yac ",
            TextPreset::L1 => "red the blue that ",
            TextPreset::L2 => "red the cat blue that dog ",
            TextPreset::L3 => "red the cat sat blue that dog ran ",
            TextPreset::L4 => "once the rabbit ran but that fox ran ",
            TextPreset::L5 => "red the cat ran blue that dog sat ",
            TextPreset::Cat => "the cat sat on the mat ",
            TextPreset::Rhyme => "cat bat rat sat mat hat pat vat ",
            TextPreset::Rabbit => RABBIT_STORY,
            TextPreset::Fox => FOX_STORY,
            TextPreset::Bear => BEAR_STORY,
            TextPreset::All => "", // special-cased in expanded_text()
            TextPreset::Custom(s) => s,
        }
    }

    /// Get the full training text (base repeated to fill the training window).
    pub fn expanded_text(&self) -> String {
        match self {
            TextPreset::Micro => "xab yac ".repeat(60),
            TextPreset::L1 => "red the blue that ".repeat(30),
            TextPreset::L2 => "red the cat blue that dog ".repeat(20),
            TextPreset::L3 => "red the cat sat blue that dog ran ".repeat(15),
            TextPreset::L4 => "once the rabbit ran but that fox ran ".repeat(15),
            TextPreset::L5 => "red the cat ran blue that dog sat ".repeat(15),
            TextPreset::Cat => "the cat sat on the mat ".repeat(10),
            TextPreset::Rhyme => "cat bat rat sat mat hat pat vat ".repeat(8),
            TextPreset::Rabbit => normalize_story(RABBIT_STORY),
            TextPreset::Fox => normalize_story(FOX_STORY),
            TextPreset::Bear => normalize_story(BEAR_STORY),
            TextPreset::All => {
                let r = normalize_story(RABBIT_STORY);
                let f = normalize_story(FOX_STORY);
                let b = normalize_story(BEAR_STORY);
                format!("{r} {f} {b}")
            }
            TextPreset::Custom(s) => s.clone(),
        }
    }

    /// Parse a preset name string (from CLI).
    pub fn from_name(name: &str) -> Self {
        match name {
            "micro" => TextPreset::Micro,
            "l1" => TextPreset::L1,
            "l2" => TextPreset::L2,
            "l3" => TextPreset::L3,
            "l4" => TextPreset::L4,
            "l5" => TextPreset::L5,
            "cat" => TextPreset::Cat,
            "rhyme" => TextPreset::Rhyme,
            "rabbit" => TextPreset::Rabbit,
            "fox" => TextPreset::Fox,
            "bear" => TextPreset::Bear,
            "all" => TextPreset::All,
            custom => TextPreset::Custom(custom.to_string()),
        }
    }

    /// The preset name for display.
    pub fn name(&self) -> &str {
        match self {
            TextPreset::Micro => "micro",
            TextPreset::L1 => "l1",
            TextPreset::L2 => "l2",
            TextPreset::L3 => "l3",
            TextPreset::L4 => "l4",
            TextPreset::L5 => "l5",
            TextPreset::Cat => "cat",
            TextPreset::Rhyme => "rhyme",
            TextPreset::Rabbit => "rabbit",
            TextPreset::Fox => "fox",
            TextPreset::Bear => "bear",
            TextPreset::All => "all",
            TextPreset::Custom(_) => "custom",
        }
    }
}

impl std::fmt::Display for TextPreset {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}", self.name())
    }
}

/// Normalize a story: lowercase, collapse whitespace.
fn normalize_story(s: &str) -> String {
    s.to_lowercase()
        .replace('\n', " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

const RABBIT_STORY: &str = "Once upon a time there was a little rabbit who lived in a cozy burrow under an old oak tree. \
Every morning the rabbit would hop out to find carrots in the garden. \
One sunny day the rabbit met a friendly fox. \
Hello said the fox. Hello said the rabbit. \
They became the best of friends. \
The rabbit and the fox would play together every day. \
They ran through the forest and jumped over streams. \
When night came they said goodbye and went home. \
The rabbit was happy in the little burrow under the old oak tree. The end.";

const FOX_STORY: &str = "There once was a clever fox who lived at the edge of the forest. \
The fox loved to explore and find new things. \
One day the fox found a shiny stone by the river. \
What a beautiful stone said the fox. \
The fox carried the stone back home. \
Every day the fox would look at the shiny stone and smile. \
The stone made the fox happy. \
One morning a bird flew down and saw the stone. \
That is a very nice stone said the bird. \
Thank you said the fox. \
Would you like to see it up close asked the fox. \
Yes please said the bird. \
They sat together and looked at the shiny stone. \
The fox had found a new friend.";

const BEAR_STORY: &str = "In the mountains there lived a big brown bear. \
The bear loved honey more than anything. \
Every spring the bear would wake up hungry. \
Time to find honey said the bear. \
The bear walked through the forest looking for bees. \
Soon the bear found a tree full of buzzing bees. \
Hello little bees said the bear. May I have some honey please. \
The bees buzzed and made sweet honey for the bear. \
Thank you said the bear. The bear ate the honey and smiled. \
This is the best day said the bear. \
Then the bear went back to sleep in the cave.";

// ────────────────────────────────────────────────────────────────
// Signal Waveforms
// ────────────────────────────────────────────────────────────────

/// Input signal waveform — how current is injected for each character.
///
/// Each step in the pattern triggers one inject_and_cascade cycle.
/// A single-element pattern (pulse) means one cascade per character.
/// Multi-element patterns (burst3, ramp) give the network multiple
/// waves per character for richer temporal dynamics.
#[derive(Debug, Clone, PartialEq)]
pub struct InputSignal {
    /// Current amplitudes for each injection step.
    pub pattern: Vec<f32>,
    /// Display name.
    pub name: String,
}

impl InputSignal {
    /// Single 250mA injection — the proven minimum for reliable Izhikevich firing.
    pub fn pulse() -> Self {
        Self { pattern: vec![250.0], name: "pulse".into() }
    }

    /// 3-step decreasing burst onset: [300, 200, 100].
    pub fn burst3() -> Self {
        Self { pattern: vec![300.0, 200.0, 100.0], name: "burst3".into() }
    }

    /// 5-step decreasing burst: [350, 280, 200, 130, 80].
    pub fn burst5() -> Self {
        Self { pattern: vec![350.0, 280.0, 200.0, 130.0, 80.0], name: "burst5".into() }
    }

    /// 5-step increasing ramp: [50, 100, 150, 200, 250].
    pub fn ramp() -> Self {
        Self { pattern: vec![50.0, 100.0, 150.0, 200.0, 250.0], name: "ramp".into() }
    }

    /// 4-step sine approximation: [0, 250, 0, -100].
    pub fn sine4() -> Self {
        Self { pattern: vec![0.0, 250.0, 0.0, -100.0], name: "sine4".into() }
    }

    /// 3-step sustained plateau: [250, 250, 250].
    pub fn plateau() -> Self {
        Self { pattern: vec![250.0, 250.0, 250.0], name: "plateau".into() }
    }

    /// User-defined amplitude sequence.
    pub fn custom(amps: Vec<f32>) -> Self {
        let name = format!(
            "custom[{}]",
            amps.iter()
                .map(|a| format!("{a:.0}"))
                .collect::<Vec<_>>()
                .join(",")
        );
        Self { pattern: amps, name }
    }

    /// Parse a signal name from CLI.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "pulse" => Some(Self::pulse()),
            "burst3" => Some(Self::burst3()),
            "burst5" => Some(Self::burst5()),
            "ramp" => Some(Self::ramp()),
            "sine4" => Some(Self::sine4()),
            "plateau" => Some(Self::plateau()),
            _ => None,
        }
    }

    /// Number of injection steps per character.
    pub fn steps(&self) -> usize {
        self.pattern.len()
    }
}

impl Default for InputSignal {
    fn default() -> Self {
        Self::pulse()
    }
}

impl std::fmt::Display for InputSignal {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}", self.name)
    }
}

// ────────────────────────────────────────────────────────────────
// Text Prediction Config
// ────────────────────────────────────────────────────────────────

/// Configuration for a text prediction experiment.
#[derive(Debug, Clone)]
pub struct TextConfig {
    /// Text preset or custom text.
    pub preset: TextPreset,
    /// Middle layer neuron count (scale determines learning capacity).
    pub middle_neurons: usize,
    /// Number of training epochs.
    pub epochs: usize,
    /// Token encoding mode.
    pub encoding: TokenEncoding,
    /// Base noise level for synapse encoding (0.0-1.0).
    pub noise_level: f32,
    /// Noise schedule across epochs.
    pub noise_schedule: NoiseSchedule,
    /// Activity trace decay (0.95 = 7-char context window sweet spot).
    pub trace_decay: f32,
    /// Eligibility trace decay.
    pub elig_decay: f32,
    /// Synapse gain (controls information flow; 50 is proven).
    pub synapse_gain: f32,
    /// Maximum cascade waves per injection.
    pub max_waves: usize,
    /// Input signal waveform.
    pub signal: InputSignal,
    /// Random seed for reproducibility.
    pub seed: u64,
    /// Teach noise (None = same as input noise).
    pub teach_noise: Option<f32>,
    /// Token density override (None = auto = io_size / vocab_size).
    pub token_density: Option<usize>,
    /// Fan-out per neuron for middle→output connections.
    pub fan_out: Option<usize>,
    /// Enable output→middle feedback connections.
    pub feedback: bool,
    /// Connections per neuron for recurrent synapses (None = default 1000).
    pub cpn: Option<usize>,
}

impl Default for TextConfig {
    fn default() -> Self {
        Self {
            preset: TextPreset::L1,
            middle_neurons: 50_000,
            epochs: 100,
            encoding: TokenEncoding::Synapse { noise_level: 0.3 },
            noise_level: 0.3,
            noise_schedule: NoiseSchedule::Constant,
            trace_decay: 0.95,
            elig_decay: 0.95,
            synapse_gain: 50.0,
            max_waves: 5,
            signal: InputSignal::pulse(),
            seed: 42,
            teach_noise: None,
            token_density: None,
            fan_out: None,
            feedback: false,
            cpn: None,
        }
    }
}

impl TextConfig {
    /// Get the expanded training text from the preset.
    pub fn text(&self) -> String {
        self.preset.expanded_text()
    }

    /// Effective teach noise (falls back to input noise if not set).
    pub fn effective_teach_noise(&self) -> f32 {
        self.teach_noise.unwrap_or(self.noise_level)
    }

    /// Compute effective noise for a given epoch using the schedule.
    pub fn effective_noise_at(&self, epoch: usize) -> f32 {
        let progress = if self.epochs <= 1 {
            0.0
        } else {
            epoch as f32 / (self.epochs - 1) as f32
        };
        self.noise_level * self.noise_schedule.effective_noise(progress)
    }

    /// Compute effective teach noise for a given epoch using the schedule.
    pub fn effective_teach_noise_at(&self, epoch: usize) -> f32 {
        let base = self.effective_teach_noise();
        let progress = if self.epochs <= 1 {
            0.0
        } else {
            epoch as f32 / (self.epochs - 1) as f32
        };
        base * self.noise_schedule.effective_noise(progress)
    }
}

// ────────────────────────────────────────────────────────────────
// Epoch Metrics
// ────────────────────────────────────────────────────────────────

/// Metrics collected while replaying a prefix of the training text.
///
/// The replay starts from rest with learning frozen. It measures in-sample
/// performance and cannot establish generalization to unseen text.
#[derive(Debug, Clone, Default)]
pub struct EpochMetrics {
    /// Mean target trace minus the mean of other characters' traces.
    /// A positive differential does not require the target to rank first.
    pub avg_c_diff: f32,
    /// Average D_diff at disambiguation points (e.g., "th" → 'e' or 'a').
    /// Only meaningful for texts with disambiguation (l1-l5).
    pub avg_d_diff: f32,
    /// Fraction of replay targets that were the unique positive winner.
    /// Silence and ties count as misses.
    pub accuracy: f32,
    /// Total spikes during training phase.
    pub train_spikes: u64,
    /// Total cascade waves during training phase.
    pub train_waves: usize,
    /// Number of test characters measured.
    pub test_count: usize,
    /// Number of disambiguation points measured.
    pub disambig_count: usize,
    /// Per-character correct-vs-rest differential (CPU-side trace prediction).
    pub avg_cvr: f32,
}

impl EpochMetrics {
    /// Historical name for a positive mean differential. This comparison
    /// alone does not measure a gain over an untrained network.
    pub fn is_learning(&self) -> bool {
        self.avg_c_diff > 0.0
    }

    /// Disambiguation accuracy (fraction of D_diff > 0).
    /// Returns None if no disambiguation points exist.
    pub fn disambig_accuracy(&self, positive_d_diffs: usize) -> Option<f32> {
        if self.disambig_count == 0 {
            None
        } else {
            Some(positive_d_diffs as f32 / self.disambig_count as f32)
        }
    }
}

impl std::fmt::Display for EpochMetrics {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(
            f,
            "Training replay C_diff={:.4} D_diff={:.4} acc={:.1}% cvr={:.4} spikes={} waves={}",
            self.avg_c_diff,
            self.avg_d_diff,
            self.accuracy * 100.0,
            self.avg_cvr,
            self.train_spikes,
            self.train_waves,
        )
    }
}

// ────────────────────────────────────────────────────────────────
// Training Step Protocol
// ────────────────────────────────────────────────────────────────

/// A single character training step's inputs.
///
/// The GPU execution layer (lab CLI) reads these to know what to do.
/// This keeps the task module GPU-agnostic.
#[derive(Debug, Clone)]
pub struct TrainStep {
    /// Character being presented on INPUT.
    pub input_char: char,
    /// Next character (the prediction target).
    pub target_char: char,
    /// Character index in the text.
    pub char_index: usize,
    /// Current amplitudes per signal step (from InputSignal).
    pub signal_amplitudes: Vec<f32>,
    /// Effective noise for this epoch's input encoding.
    pub input_noise: f32,
    /// Effective noise for the teaching signal.
    pub teach_noise: f32,
}

/// Result from a single training step (filled by GPU execution layer).
#[derive(Debug, Clone, Default)]
pub struct TrainStepResult {
    /// C_diff measured after injection (before reward).
    pub c_diff: f32,
    /// Spikes from input injection cascades.
    pub input_spikes: u64,
    /// Waves from input injection cascades.
    pub input_waves: usize,
    /// Spikes from teach injection cascades.
    pub teach_spikes: u64,
    /// Waves from teach injection cascades.
    pub teach_waves: usize,
}

/// A single character test step's inputs.
#[derive(Debug, Clone)]
pub struct TestStep {
    /// Character being presented on INPUT.
    pub input_char: char,
    /// Expected next character (ground truth).
    pub target_char: char,
    /// Character index in the text.
    pub char_index: usize,
    /// Current amplitudes per signal step (always base pattern, no noise).
    pub signal_amplitudes: Vec<f32>,
}

/// Result from a single test step (filled by GPU execution layer).
#[derive(Debug, Clone, Default)]
pub struct TestStepResult {
    /// C_diff = avg(traces[correct]) - avg(traces[ALL others]).
    pub c_diff: f32,
    /// Predicted character (top-1 from trace scores).
    pub predicted_char: char,
    /// Was the prediction correct?
    pub correct: bool,
    /// Correct-vs-rest differential from CPU trace prediction.
    pub cvr: f32,
}

// ────────────────────────────────────────────────────────────────
// Reward Protocol
// ────────────────────────────────────────────────────────────────

/// Compute reward chemicals from a measured C_diff.
///
/// This implements the proven reward formula from 40+ sessions:
/// - Dopamine: proportional to prediction quality (clamped)
/// - Norepinephrine: surprise signal for novel/unexpected
/// - Acetylcholine: learning gate (high during training)
/// - Serotonin: cumulative satisfaction dampening
pub fn reward_from_diff(c_diff: f32, cumulative_serotonin: f32) -> Neurochemistry {
    let base_reward = (c_diff * 2.0).clamp(-0.3, 0.3);
    let prediction_good = c_diff > 0.0;
    let surprise = (c_diff.abs() * 3.0).min(1.0);

    Neurochemistry {
        dopamine: base_reward,
        norepinephrine: surprise * 0.3,
        acetylcholine: if prediction_good { 0.6 } else { 1.0 },
        serotonin: cumulative_serotonin,
    }
}

/// Update cumulative serotonin based on prediction quality.
pub fn update_serotonin(current: f32, c_diff: f32) -> f32 {
    if c_diff > 0.0 {
        (current + 0.03).min(0.5)
    } else {
        (current - 0.05).max(0.0)
    }
}

// ────────────────────────────────────────────────────────────────
// Text Prediction Task
// ────────────────────────────────────────────────────────────────

/// Text prediction task — orchestrates the training/testing protocol.
///
/// This struct holds the task configuration and produces step iterators
/// for the GPU execution layer. It does NOT hold GPU resources.
pub struct TextPredictionTask {
    /// Task configuration.
    pub config: TextConfig,
    /// Expanded text as characters.
    chars: Vec<char>,
    /// Current epoch (0-indexed).
    current_epoch: usize,
    /// Epoch metrics history.
    pub history: Vec<EpochMetrics>,
    /// Cumulative serotonin (carries across epochs).
    pub cumulative_serotonin: f32,
}

impl TextPredictionTask {
    /// Create a new text prediction task from configuration.
    pub fn new(config: TextConfig) -> Self {
        let text = config.text();
        let chars: Vec<char> = text.chars().collect();
        Self {
            config,
            chars,
            current_epoch: 0,
            history: Vec::new(),
            cumulative_serotonin: 0.0,
        }
    }

    /// The training text as a character slice.
    pub fn chars(&self) -> &[char] {
        &self.chars
    }

    /// Number of characters in the training text.
    pub fn text_len(&self) -> usize {
        self.chars.len()
    }

    /// Current epoch (0-indexed).
    pub fn current_epoch(&self) -> usize {
        self.current_epoch
    }

    /// Total configured epochs.
    pub fn total_epochs(&self) -> usize {
        self.config.epochs
    }

    /// Is training complete?
    pub fn is_complete(&self) -> bool {
        self.current_epoch >= self.config.epochs
    }

    /// Generate training steps for the current epoch.
    ///
    /// Returns an iterator of TrainStep for the GPU execution layer to process.
    /// Each step represents one character position in the text.
    pub fn train_steps(&self) -> Vec<TrainStep> {
        let input_noise = self.config.effective_noise_at(self.current_epoch);
        let teach_noise = self.config.effective_teach_noise_at(self.current_epoch);

        (0..self.chars.len().saturating_sub(1))
            .map(|ci| TrainStep {
                input_char: self.chars[ci],
                target_char: self.chars[ci + 1],
                char_index: ci,
                signal_amplitudes: self.config.signal.pattern.clone(),
                input_noise,
                teach_noise,
            })
            .collect()
    }

    /// Replay up to 300 characters from the training prefix without noise or reward.
    ///
    /// Uses base patterns only (no noise). The GPU execution layer should:
    /// 1. Zero ALL traces before starting test
    /// 2. Inject with base patterns only
    /// 3. Measure C_diff/D_diff
    /// 4. NOT apply any reward
    pub fn test_steps(&self) -> Vec<TestStep> {
        // Test on up to 300 chars to keep it fast
        let test_len = self.chars.len().min(300);

        (0..test_len.saturating_sub(1))
            .map(|ci| TestStep {
                input_char: self.chars[ci],
                target_char: self.chars[ci + 1],
                char_index: ci,
                signal_amplitudes: self.config.signal.pattern.clone(),
            })
            .collect()
    }

    /// Record metrics for the completed epoch and advance to the next.
    pub fn complete_epoch(&mut self, metrics: EpochMetrics) {
        self.history.push(metrics);
        self.current_epoch += 1;
    }

    /// Compute reward and update serotonin for a training step.
    pub fn compute_reward(&mut self, c_diff: f32) -> Neurochemistry {
        self.cumulative_serotonin = update_serotonin(self.cumulative_serotonin, c_diff);
        reward_from_diff(c_diff, self.cumulative_serotonin)
    }

    /// Best C_diff achieved across all epochs.
    pub fn best_c_diff(&self) -> f32 {
        self.history
            .iter()
            .map(|m| m.avg_c_diff)
            .fold(f32::NEG_INFINITY, f32::max)
    }

    /// Best accuracy achieved across all epochs.
    pub fn best_accuracy(&self) -> f32 {
        self.history
            .iter()
            .map(|m| m.accuracy)
            .fold(0.0f32, f32::max)
    }

    /// Reset the task for a fresh run.
    pub fn reset(&mut self) {
        self.current_epoch = 0;
        self.history.clear();
        self.cumulative_serotonin = 0.0;
    }
}

// ────────────────────────────────────────────────────────────────
// Tests
// ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ── Text Preset Tests ──

    #[test]
    fn preset_micro_returns_correct_base_text() {
        let preset = TextPreset::Micro;
        assert_eq!(preset.base_text(), "xab yac ");
        assert!(preset.expanded_text().starts_with("xab yac "));
        assert!(preset.expanded_text().len() > 100); // repeated
    }

    #[test]
    fn preset_l1_through_l5_return_distinct_texts() {
        let presets = [
            TextPreset::L1, TextPreset::L2, TextPreset::L3,
            TextPreset::L4, TextPreset::L5,
        ];
        let texts: Vec<String> = presets.iter().map(|p| p.expanded_text()).collect();

        // All distinct
        for i in 0..texts.len() {
            for j in (i + 1)..texts.len() {
                assert_ne!(texts[i], texts[j], "l{} should differ from l{}", i + 1, j + 1);
            }
        }

        // L1 has "red the blue that"
        assert!(texts[0].contains("red the blue that"));
        // L4 has "rabbit"
        assert!(texts[3].contains("rabbit"));
    }

    #[test]
    fn preset_stories_have_substantial_text() {
        assert!(TextPreset::Rabbit.expanded_text().len() > 200);
        assert!(TextPreset::Fox.expanded_text().len() > 200);
        assert!(TextPreset::Bear.expanded_text().len() > 200);

        let all = TextPreset::All.expanded_text();
        assert!(all.contains("rabbit"));
        assert!(all.contains("fox"));
        assert!(all.contains("bear"));
        assert!(all.len() > TextPreset::Rabbit.expanded_text().len());
    }

    #[test]
    fn preset_from_name_roundtrips() {
        for name in &["micro", "l1", "l2", "l3", "l4", "l5", "cat", "rhyme",
                       "rabbit", "fox", "bear", "all"] {
            let preset = TextPreset::from_name(name);
            assert_eq!(preset.name(), *name);
        }
        // Custom
        let custom = TextPreset::from_name("hello world ");
        assert_eq!(custom.name(), "custom");
        assert_eq!(custom.expanded_text(), "hello world ");
    }

    #[test]
    fn preset_cat_and_rhyme_are_simple_patterns() {
        let cat = TextPreset::Cat.expanded_text();
        assert!(cat.contains("the cat sat on the mat"));

        let rhyme = TextPreset::Rhyme.expanded_text();
        assert!(rhyme.contains("cat bat rat sat"));
    }

    // ── Signal Waveform Tests ──

    #[test]
    fn signal_pulse_is_single_250() {
        let sig = InputSignal::pulse();
        assert_eq!(sig.pattern, vec![250.0]);
        assert_eq!(sig.steps(), 1);
        assert_eq!(sig.name, "pulse");
    }

    #[test]
    fn signal_burst3_is_decreasing_3_step() {
        let sig = InputSignal::burst3();
        assert_eq!(sig.pattern.len(), 3);
        assert!(sig.pattern[0] > sig.pattern[1]);
        assert!(sig.pattern[1] > sig.pattern[2]);
        assert_eq!(sig.steps(), 3);
    }

    #[test]
    fn signal_burst5_is_decreasing_5_step() {
        let sig = InputSignal::burst5();
        assert_eq!(sig.pattern.len(), 5);
        for i in 0..4 {
            assert!(sig.pattern[i] > sig.pattern[i + 1],
                "burst5 should be monotonically decreasing");
        }
    }

    #[test]
    fn signal_ramp_is_increasing_5_step() {
        let sig = InputSignal::ramp();
        assert_eq!(sig.pattern.len(), 5);
        for i in 0..4 {
            assert!(sig.pattern[i] < sig.pattern[i + 1],
                "ramp should be monotonically increasing");
        }
    }

    #[test]
    fn signal_sine4_has_4_steps_with_negative() {
        let sig = InputSignal::sine4();
        assert_eq!(sig.pattern.len(), 4);
        assert!(sig.pattern.iter().any(|&v| v < 0.0),
            "sine4 should have negative values");
    }

    #[test]
    fn signal_plateau_is_uniform_3_step() {
        let sig = InputSignal::plateau();
        assert_eq!(sig.pattern.len(), 3);
        assert!(sig.pattern.iter().all(|&v| (v - 250.0).abs() < f32::EPSILON),
            "plateau should be uniform 250");
    }

    #[test]
    fn signal_from_name_parses_all_presets() {
        for name in &["pulse", "burst3", "burst5", "ramp", "sine4", "plateau"] {
            let sig = InputSignal::from_name(name);
            assert!(sig.is_some(), "from_name should parse '{name}'");
            assert_eq!(sig.unwrap().name, *name);
        }
        assert!(InputSignal::from_name("unknown").is_none());
    }

    #[test]
    fn signal_custom_builds_from_amplitudes() {
        let sig = InputSignal::custom(vec![100.0, 200.0, 300.0]);
        assert_eq!(sig.pattern, vec![100.0, 200.0, 300.0]);
        assert!(sig.name.starts_with("custom["));
        assert!(sig.name.contains("100"));
    }

    // ── TextConfig Tests ──

    #[test]
    fn config_default_has_sane_values() {
        let config = TextConfig::default();
        assert_eq!(config.preset, TextPreset::L1);
        assert_eq!(config.middle_neurons, 50_000);
        assert_eq!(config.epochs, 100);
        assert!((config.trace_decay - 0.95).abs() < f32::EPSILON);
        assert!((config.synapse_gain - 50.0).abs() < f32::EPSILON);
        assert_eq!(config.max_waves, 5);
    }

    #[test]
    fn config_effective_noise_respects_schedule() {
        let mut config = TextConfig::default();
        config.noise_level = 0.5;
        config.noise_schedule = NoiseSchedule::Warmup;
        config.epochs = 100;

        // At epoch 0: noise should be near 0
        let noise_0 = config.effective_noise_at(0);
        assert!(noise_0 < 0.05, "warmup noise at epoch 0 should be near 0, got {noise_0}");

        // At epoch 50 (past warmup): noise should be full
        let noise_50 = config.effective_noise_at(50);
        assert!((noise_50 - 0.5).abs() < 0.05, "warmup noise at epoch 50 should be ~0.5, got {noise_50}");
    }

    #[test]
    fn config_teach_noise_fallback() {
        let config = TextConfig::default();
        assert!((config.effective_teach_noise() - config.noise_level).abs() < f32::EPSILON,
            "teach noise should fall back to input noise");

        let mut config_explicit = TextConfig::default();
        config_explicit.teach_noise = Some(0.1);
        assert!((config_explicit.effective_teach_noise() - 0.1).abs() < f32::EPSILON);
    }

    // ── Training/Testing Protocol Tests ──

    #[test]
    fn train_steps_cover_all_character_pairs() {
        let config = TextConfig {
            preset: TextPreset::Custom("abcde".to_string()),
            epochs: 1,
            ..TextConfig::default()
        };
        let task = TextPredictionTask::new(config);
        let steps = task.train_steps();

        assert_eq!(steps.len(), 4); // 5 chars - 1
        assert_eq!(steps[0].input_char, 'a');
        assert_eq!(steps[0].target_char, 'b');
        assert_eq!(steps[3].input_char, 'd');
        assert_eq!(steps[3].target_char, 'e');
    }

    #[test]
    fn test_steps_zero_noise_no_reward() {
        let config = TextConfig {
            preset: TextPreset::Custom("abcde".to_string()),
            epochs: 1,
            ..TextConfig::default()
        };
        let task = TextPredictionTask::new(config);
        let steps = task.test_steps();

        // Test steps use base signal amplitudes
        assert_eq!(steps.len(), 4);
        // No noise field on TestStep (by design: GPU layer uses base patterns only)
        assert_eq!(steps[0].input_char, 'a');
        assert_eq!(steps[0].target_char, 'b');
    }

    #[test]
    fn test_phase_is_separate_from_training() {
        let config = TextConfig {
            preset: TextPreset::Micro,
            epochs: 3,
            ..TextConfig::default()
        };
        let mut task = TextPredictionTask::new(config);

        // Simulate 3 epochs
        for epoch in 0..3 {
            assert_eq!(task.current_epoch(), epoch);
            assert!(!task.is_complete());

            let _train = task.train_steps();
            let _test = task.test_steps();

            task.complete_epoch(EpochMetrics {
                avg_c_diff: 0.01 * (epoch as f32 + 1.0),
                accuracy: 0.1 * (epoch as f32 + 1.0),
                ..Default::default()
            });
        }

        assert!(task.is_complete());
        assert_eq!(task.history.len(), 3);
    }

    // ── EpochMetrics Tests ──

    #[test]
    fn epoch_metrics_identify_training_replay() {
        let metrics = EpochMetrics {
            avg_c_diff: 0.05,
            avg_d_diff: 0.02,
            accuracy: 0.75,
            avg_cvr: 0.03,
            train_spikes: 1000,
            train_waves: 50,
            test_count: 100,
            disambig_count: 10,
        };

        assert!(metrics.is_learning());
        let display = format!("{metrics}");
        assert!(display.contains("Training replay"));
        assert!(display.contains("C_diff="));
        assert!(display.contains("acc=75.0%"));
    }

    #[test]
    fn epoch_metrics_negative_c_diff() {
        let metrics = EpochMetrics {
            avg_c_diff: -0.05,
            ..Default::default()
        };
        assert!(!metrics.is_learning());
    }

    // ── Reward Protocol Tests ──

    #[test]
    fn reward_positive_diff_yields_positive_dopamine() {
        let chem = reward_from_diff(0.1, 0.0);
        assert!(chem.dopamine > 0.0, "positive C_diff should give positive dopamine");
        assert!(chem.acetylcholine > 0.0, "ACh should be active during training");
    }

    #[test]
    fn reward_negative_diff_yields_negative_dopamine() {
        let chem = reward_from_diff(-0.1, 0.0);
        assert!(chem.dopamine < 0.0, "negative C_diff should give negative dopamine");
    }

    #[test]
    fn serotonin_accumulates_with_good_predictions() {
        let mut serotonin = 0.0;
        for _ in 0..20 {
            serotonin = update_serotonin(serotonin, 0.1); // positive
        }
        assert!(serotonin > 0.3, "serotonin should accumulate with good predictions");
        assert!(serotonin <= 0.5, "serotonin should cap at 0.5");
    }

    #[test]
    fn serotonin_decays_with_bad_predictions() {
        let mut serotonin = 0.5;
        for _ in 0..20 {
            serotonin = update_serotonin(serotonin, -0.1); // negative
        }
        assert!(serotonin < 0.1, "serotonin should decay with bad predictions");
        assert!(serotonin >= 0.0, "serotonin should not go negative");
    }

    // ── Task Lifecycle Tests ──

    #[test]
    fn task_reset_clears_history() {
        let config = TextConfig {
            preset: TextPreset::Micro,
            epochs: 2,
            ..TextConfig::default()
        };
        let mut task = TextPredictionTask::new(config);

        task.complete_epoch(EpochMetrics { accuracy: 0.5, ..Default::default() });
        assert_eq!(task.history.len(), 1);
        assert_eq!(task.current_epoch(), 1);

        task.reset();
        assert_eq!(task.history.len(), 0);
        assert_eq!(task.current_epoch(), 0);
        assert!((task.cumulative_serotonin).abs() < f32::EPSILON);
    }

    #[test]
    fn task_best_metrics_track_across_epochs() {
        let config = TextConfig {
            preset: TextPreset::Micro,
            epochs: 3,
            ..TextConfig::default()
        };
        let mut task = TextPredictionTask::new(config);

        task.complete_epoch(EpochMetrics { avg_c_diff: 0.01, accuracy: 0.2, ..Default::default() });
        task.complete_epoch(EpochMetrics { avg_c_diff: 0.05, accuracy: 0.5, ..Default::default() });
        task.complete_epoch(EpochMetrics { avg_c_diff: 0.03, accuracy: 0.3, ..Default::default() });

        assert!((task.best_c_diff() - 0.05).abs() < f32::EPSILON);
        assert!((task.best_accuracy() - 0.5).abs() < f32::EPSILON);
    }
}
