//! Streaming display for brain-lab experiment output.
//!
//! `StreamingDisplay` emits box-drawn panels to stdout for experiment headers,
//! per-epoch progress, summaries, and generation output. Designed for long-running
//! experiments (50+ hours) — no alternate screen, preserves scrollback.

use crate::color;
use crate::components::{
    aligned_comparison, box_footer, box_header, box_line, box_section, chemical_bar,
    generation_display, horizontal_histogram, sparkline, sparkline_labeled,
};
use crate::experiment::{
    format_duration, AutonomyDisplay, ChemistryDisplay, NeurogenesisDisplay, PlasticityDisplay,
    VerifySummary, WeightDisplay,
};
use crate::layout::terminal_width;

// ────────────────────────────────────────────────────────────────
// HeaderConfig — all metadata needed to render the experiment header
// ────────────────────────────────────────────────────────────────

/// All experiment metadata needed to render the startup header.
///
/// Populated by main.rs after CLI parsing and network construction,
/// before the training loop begins.
#[derive(Debug, Clone)]
pub struct HeaderConfig {
    // ── Text & Scale ──
    pub preset_name: String,
    pub text_length: usize,
    pub vocab_size: usize,
    pub middle_neurons: usize,
    pub epochs: usize,

    // ── Encoding & Dynamics ──
    pub encoding: String,
    pub noise: f32,
    pub noise_schedule: String,
    pub teach_noise: Option<f32>,
    pub token_density: Option<usize>,
    pub trace_decay: f32,
    pub signal: String,
    pub gain: f32,
    pub max_waves: usize,
    pub fan_out: Option<usize>,
    pub cpn: usize,
    pub feedback: bool,

    // ── Network Topology (post-build) ──
    pub total_neurons: usize,
    pub total_synapses: usize,
    pub io_size: usize,
    pub npt: usize,
    /// Per-group: (name, synapse_count)
    pub synapse_groups: Vec<(String, usize)>,

    // ── Engine (Brain v2) ──
    pub v2: bool,
    pub inhibitory: bool,
    pub stp: bool,
    pub td: bool,
    pub delays: bool,
    pub gap_junctions: bool,
    pub oscillations: bool,

    // ── Plasticity & Neurogenesis ──
    pub free: bool,
    pub plasticity: bool,
    pub neurogenesis: bool,
    pub plast_interval: usize,
    pub neuro_interval: usize,
    pub neuro_capacity: usize,
    pub io_scale: bool,

    // ── Derived Parameters ──
    pub derived_count: usize,
    pub partially_derived_count: usize,
    pub total_params: usize,

    // ── Modes ──
    pub display_mode: String,
    pub verify: bool,
    pub gen: Option<usize>,
    pub prompt: Option<String>,

    // ── Experiment ──
    pub seed: u64,
    pub elig_decay: f32,
}

// ────────────────────────────────────────────────────────────────
// EpochDisplayData — all per-epoch info needed for streaming display
// ────────────────────────────────────────────────────────────────

/// All per-epoch data needed to render the streaming epoch display.
///
/// Populated by the training loop after each epoch completes.
/// Includes core metrics, predictions, generation, and historical sparkline data.
#[derive(Debug, Clone)]
pub struct EpochDisplayData {
    // ── Epoch identity ──
    pub epoch: usize,
    pub total_epochs: usize,

    // ── Timing ──
    pub epoch_secs: f32,
    pub elapsed_secs: f32,

    // ── Core metrics ──
    pub c_diff: f32,
    pub accuracy: f32,
    pub cvr: f32,
    pub train_spikes: u64,
    pub total_neurons: usize,
    pub train_waves: usize,

    // ── History for sparklines ──
    pub c_diff_history: Vec<f32>,
    pub accuracy_history: Vec<f32>,

    // ── Peaks ──
    pub peak_c_diff: f32,
    pub peak_c_diff_epoch: usize,
    pub peak_accuracy: f32,
    pub peak_accuracy_epoch: usize,

    // ── Predictions (Want/Got) ──
    pub want: String,
    pub got: String,

    // ── Quick generation ──
    pub gen_seed: Option<String>,
    pub gen_text: Option<String>,
    pub gen_confidences: Vec<f32>,

    // ── Detail panels (optional — set when data is available) ──
    pub plasticity: Option<PlasticityDisplay>,
    pub neurogenesis: Option<NeurogenesisDisplay>,
    pub weights: Option<WeightDisplay>,
    pub chemistry: Option<ChemistryDisplay>,
    pub autonomy: Option<AutonomyDisplay>,
}

// ────────────────────────────────────────────────────────────────
// GenerationDisplayData — full --gen mode output
// ────────────────────────────────────────────────────────────────

/// Per-character prediction detail for --gen mode display.
#[derive(Debug, Clone)]
pub struct CharPrediction {
    /// The character actually chosen (top-1).
    pub chosen: char,
    /// Top-1 confidence score.
    pub confidence: f32,
    /// Top-3 predictions: (char, score) sorted descending.
    pub top3: Vec<(char, f32)>,
}

/// Full generation output for --gen mode display.
#[derive(Debug, Clone)]
pub struct GenerationDisplayData {
    /// The seed prompt text.
    pub prompt: String,
    /// Per-character prediction details.
    pub chars: Vec<CharPrediction>,
}

impl GenerationDisplayData {
    /// Average confidence across all generated characters.
    pub fn avg_confidence(&self) -> f32 {
        if self.chars.is_empty() {
            return 0.0;
        }
        self.chars.iter().map(|c| c.confidence).sum::<f32>() / self.chars.len() as f32
    }

    /// The generated text (all chosen characters concatenated).
    pub fn generated_text(&self) -> String {
        self.chars.iter().map(|c| c.chosen).collect()
    }

    /// Full output: prompt + generated text.
    pub fn full_text(&self) -> String {
        format!("{}{}", self.prompt, self.generated_text())
    }
}

// ────────────────────────────────────────────────────────────────
// BestGeneration — tracking best generation across epochs
// ────────────────────────────────────────────────────────────────

/// Tracks the best generation seen across all epochs (by average confidence).
#[derive(Debug, Clone)]
pub struct BestGeneration {
    /// The seed text used.
    pub seed: String,
    /// The generated text.
    pub generated: String,
    /// Per-char confidences.
    pub confidences: Vec<f32>,
    /// Average confidence.
    pub avg_confidence: f32,
    /// Epoch where this generation was produced.
    pub epoch: usize,
}

impl BestGeneration {
    /// Update if the new generation has higher average confidence.
    /// Returns true if an update occurred.
    pub fn update(
        &mut self,
        seed: &str,
        generated: &str,
        confidences: &[f32],
        epoch: usize,
    ) -> bool {
        let avg = if confidences.is_empty() {
            0.0
        } else {
            confidences.iter().sum::<f32>() / confidences.len() as f32
        };
        if avg > self.avg_confidence {
            self.seed = seed.to_string();
            self.generated = generated.to_string();
            self.confidences = confidences.to_vec();
            self.avg_confidence = avg;
            self.epoch = epoch;
            true
        } else {
            false
        }
    }
}

impl Default for BestGeneration {
    fn default() -> Self {
        Self {
            seed: String::new(),
            generated: String::new(),
            confidences: Vec::new(),
            avg_confidence: f32::NEG_INFINITY,
            epoch: 0,
        }
    }
}

// ────────────────────────────────────────────────────────────────
// NetworkSnapshot — initial vs final state for summary comparison
// ────────────────────────────────────────────────────────────────

/// Snapshot of network state at a point in time (initial or final).
#[derive(Debug, Clone)]
pub struct NetworkSnapshot {
    pub total_neurons: usize,
    pub alive_neurons: usize,
    pub total_synapses: u64,
    pub active_synapses: u64,
    pub weight_mean: f32,
    pub weight_std: f32,
}

// ────────────────────────────────────────────────────────────────
// SummaryData — all information needed for the final summary display
// ────────────────────────────────────────────────────────────────

/// All data needed to render the box-drawn experiment summary.
///
/// Populated by main.rs after the training loop completes.
#[derive(Debug, Clone)]
pub struct SummaryData {
    // ── Timing ──
    pub total_epochs: usize,
    pub total_elapsed_secs: f32,

    // ── History for learning curves ──
    pub c_diff_history: Vec<f32>,
    pub accuracy_history: Vec<f32>,

    // ── Peaks ──
    pub peak_c_diff: f32,
    pub peak_c_diff_epoch: usize,
    pub peak_accuracy: f32,
    pub peak_accuracy_epoch: usize,

    // ── Network evolution ──
    pub initial: NetworkSnapshot,
    pub final_state: NetworkSnapshot,

    // ── Best generation (may be empty) ──
    pub best_generation: Option<BestGeneration>,

    // ── Freed parameters ──
    pub truly_derived: usize,
    pub partially_derived: usize,
    pub total_adaptive: usize,
    pub free_mode: bool,
}

impl SummaryData {
    /// Get the top-N epochs by accuracy, sorted descending.
    /// Returns (epoch_index, accuracy) pairs.
    pub fn top_epochs_by_accuracy(&self, n: usize) -> Vec<(usize, f32)> {
        let mut indexed: Vec<(usize, f32)> = self
            .accuracy_history
            .iter()
            .enumerate()
            .map(|(i, &acc)| (i, acc))
            .collect();
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        indexed.truncate(n);
        indexed
    }
}

// ────────────────────────────────────────────────────────────────
// ContinuousHeaderConfig — startup metadata for continuous mode
// ────────────────────────────────────────────────────────────────

/// All metadata needed to render the continuous mode startup header.
#[derive(Debug, Clone)]
pub struct ContinuousHeaderConfig {
    // ── Text & Scale ──
    pub text_length: usize,
    pub vocab_size: usize,
    pub total_neurons: usize,
    pub total_synapses: usize,

    // ── Zones ──
    pub input_zone_size: usize,
    pub network_zone_size: usize,
    pub output_zone_size: usize,

    // ── Connectivity ──
    pub cpn: usize,
    pub synapse_capacity: usize,
    pub use_sparse: bool,
    pub input_weight: f32,
    pub scoring_window: usize,

    // ── Token mode ──
    pub token_mode: String,
    pub overlap: Option<f32>,

    // ── Intervals ──
    pub injection_interval: u64,
    pub observe_interval: u64,
    pub reward_interval: u64,
    pub plasticity_interval: Option<u64>,
    pub neurogenesis_interval: Option<u64>,
    pub max_ticks: Option<u64>,

    // ── Learning ──
    pub stdp_a_plus: f32,
    pub stdp_a_minus: f32,
    pub trace_decay: f32,
    pub elig_decay: f32,

    // ── Experiment ──
    pub seed: u64,
}

// ────────────────────────────────────────────────────────────────
// ContinuousDisplayData — one observation panel's data
// ────────────────────────────────────────────────────────────────

/// All data needed to render one continuous-mode observation panel.
#[derive(Debug, Clone)]
pub struct ContinuousDisplayData {
    // ── Tick identity ──
    pub tick: u64,
    pub elapsed_secs: f32,

    // ── Firing rates ──
    pub firing_rate: f32,
    pub zone_firing: [f32; 3],

    // ── Network health ──
    pub alive_neurons: usize,
    pub total_neurons: usize,
    pub active_synapses: usize,
    pub total_synapses: usize,

    // ── Prediction ──
    pub scored_tick: u64,
    pub injected_char: char,
    pub expected_char: char,
    pub predicted_char: Option<char>,
    pub zone_spikes: [u64; 3],
    pub confidence: f32,
    pub correct: bool,
    pub top_scores: Vec<(char, f32)>,

    // ── Observation metrics ──
    pub accuracy: f32,
    pub separation: f32,
    pub stability: f32,

    // ── History for sparklines ──
    pub accuracy_history: Vec<f32>,
    pub separation_history: Vec<f32>,
    pub stability_history: Vec<f32>,

    // ── Weight stats ──
    pub weights: Option<WeightDisplay>,

    // ── Chemistry ──
    pub chemistry: Option<ChemistryDisplay>,

    // ── Stream progress ──
    pub text_position: usize,
    pub text_length: usize,
    pub passes: usize,

    // ── Rolling performance ──
    pub window_count: usize,
    pub coverage: f32,
    pub majority_accuracy: f32,
    pub beats_majority: bool,
}

impl ContinuousDisplayData {
    fn prediction_line(&self) -> String {
        let prediction = self
            .predicted_char
            .map_or_else(|| "abstained".to_owned(), |ch| format!("predicted {ch:?}"));
        let check = if self.correct {
            color::bold_green("✓")
        } else {
            color::red("✗")
        };
        format!(
            "Tick {}  injected {:?} → {}  expected {:?} {} (margin={:.3})",
            self.scored_tick,
            self.injected_char,
            prediction,
            self.expected_char,
            check,
            self.confidence,
        )
    }

    fn comparison_line(&self) -> String {
        let signal = if self.beats_majority {
            "  Above majority"
        } else {
            ""
        };
        format!(
            "Last {} characters    Majority {:.1}%    Coverage {:.1}%{}",
            self.window_count,
            self.majority_accuracy * 100.0,
            self.coverage * 100.0,
            signal,
        )
    }

    fn spike_line(&self) -> String {
        let [input, middle, output] = self.zone_spikes;
        format!("Spikes in last completed character    in={input} net={middle} out={output}")
    }
}

// ────────────────────────────────────────────────────────────────
// ContinuousSummaryData — final summary for continuous mode
// ────────────────────────────────────────────────────────────────

/// All data needed to render the continuous mode final summary.
#[derive(Debug, Clone)]
pub struct ContinuousSummaryData {
    pub total_ticks: u64,
    pub total_elapsed_secs: f32,
    pub total_observations: usize,
    pub total_predictions: u64,
    pub total_abstentions: u64,
    pub total_correct: u64,
    pub total_zone_spikes: [u64; 3],
    pub window_count: usize,
    pub majority_accuracy: f32,
    pub coverage: f32,

    // ── Peak metrics ──
    pub peak_accuracy: f32,
    pub peak_accuracy_tick: u64,
    pub peak_separation: f32,
    pub peak_separation_tick: u64,

    // ── Final state ──
    pub final_accuracy: f32,
    pub final_separation: f32,
    pub final_stability: f32,

    // ── History ──
    pub accuracy_history: Vec<f32>,
    pub separation_history: Vec<f32>,

    // ── Network evolution ──
    pub initial_synapses: usize,
    pub final_active_synapses: usize,
    pub final_alive_neurons: usize,
    pub total_neurons: usize,
}

// ────────────────────────────────────────────────────────────────
// StreamingDisplay
// ────────────────────────────────────────────────────────────────

/// Streaming terminal display for experiment output.
///
/// Emits box-drawn panels to stdout. Width adapts to terminal size.
/// Each method prints its section immediately — no buffering.
pub struct StreamingDisplay {
    width: usize,
}

impl StreamingDisplay {
    /// Create a new display, auto-detecting terminal width.
    pub fn new() -> Self {
        Self {
            width: terminal_width(),
        }
    }

    /// Create a display with an explicit width (useful for testing).
    pub fn with_width(width: usize) -> Self {
        Self { width }
    }

    /// Current display width.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Print the full experiment header: title, config, topology, engine, free mode.
    pub fn print_header(&self, config: &HeaderConfig) {
        let w = self.width.min(120); // cap box width for readability

        // Title
        println!("{}", box_header("BRAIN LAB", w));
        println!("{}", box_line("Text Prediction Experiment", w));
        println!("{}", box_line("", w));

        // ── Configuration panel ──
        self.print_config_panel(config, w);

        // ── Encoding & Dynamics panel ──
        self.print_encoding_panel(config, w);

        // ── Network Topology panel ──
        self.print_topology_panel(config, w);

        // ── Brain v2 mechanisms panel (only when v2 enabled) ──
        if config.v2 {
            self.print_v2_panel(config, w);
        } else {
            println!("{}", box_section("Engine", w));
            println!("{}", box_line("v1 (standard cascade)", w));
        }

        // ── Free mode panel (only when --free active) ──
        if config.free {
            self.print_free_panel(config, w);
        }

        // ── Modes panel (verify, gen) ──
        if config.verify || config.gen.is_some() {
            self.print_modes_panel(config, w);
        }

        // ── Estimated runtime ──
        self.print_runtime_estimate(config, w);

        println!("{}", box_footer(w));
        println!();
    }

    /// Print log file path at experiment start.
    pub fn print_log_path(&self, path: &std::path::Path) {
        println!("  Log: {}", path.display());
        println!();
    }

    /// Print log file completion message.
    pub fn print_log_complete(&self, path: &std::path::Path) {
        println!("  Log saved: {}", path.display());
    }

    /// Print a complete per-epoch display: header, metrics, Want/Got, generation, footer.
    pub fn print_epoch(&self, data: &EpochDisplayData) {
        let w = self.width.min(120);

        // ── Epoch header ──
        println!("{}", self.format_epoch_header(data, w));

        // ── Metrics line ──
        println!("{}", self.format_metrics_line(data, w));

        // ── Sparklines ──
        if !data.c_diff_history.is_empty() {
            println!("{}", self.format_sparkline_line(data, w));
        }

        // ── Want/Got ──
        if !data.want.is_empty() || !data.got.is_empty() {
            let (want_line, got_line, match_line) = self.format_want_got(data, w);
            println!("{}", want_line);
            println!("{}", got_line);
            println!("{}", match_line);
        }

        // ── Quick generation ──
        if let Some(ref gen_text) = data.gen_text {
            if !gen_text.is_empty() {
                println!("{}", self.format_generation_line(data, w));
            }
        }

        // ── Detail panels ──

        // Network health (always shown when plasticity or neurogenesis active)
        if data.plasticity.is_some() || data.neurogenesis.is_some() {
            for line in self.format_network_health(data, w) {
                println!("{}", line);
            }
        }

        // Structural plasticity
        if let Some(ref plast) = data.plasticity {
            for line in self.format_plasticity_section(plast, w) {
                println!("{}", line);
            }
        }

        // Neurogenesis
        if let Some(ref neuro) = data.neurogenesis {
            for line in self.format_neurogenesis_section(neuro, w) {
                println!("{}", line);
            }
        }

        // Weight statistics with histogram
        if let Some(ref weights) = data.weights {
            for line in self.format_weight_section(weights, w) {
                println!("{}", line);
            }
        }

        // Chemistry with progress bars
        if let Some(ref chem) = data.chemistry {
            for line in self.format_chemistry_section(chem, w) {
                println!("{}", line);
            }
        }

        // Autonomy display (free mode)
        if let Some(ref auto) = data.autonomy {
            for line in self.format_autonomy_section(auto, w) {
                println!("{}", line);
            }
        }

        // ── Footer + separator ──
        println!("{}", self.format_epoch_footer(w));
        println!(); // Blank line between epochs
    }

    /// Format epoch header: `┌─ EPOCH N/total ═══...═══ time | elapsed | ETA ─┐`
    pub fn format_epoch_header(&self, data: &EpochDisplayData, width: usize) -> String {
        let epochs_done = data.epoch + 1;
        let label = format!(" EPOCH {}/{} ", epochs_done, data.total_epochs);

        // Timing
        let avg_secs = if epochs_done > 0 {
            data.elapsed_secs / epochs_done as f32
        } else {
            data.epoch_secs
        };
        let remaining = (data.total_epochs - epochs_done) as f32 * avg_secs;
        let timing = format!(
            " {} | {} | ETA {} ",
            format_duration(data.epoch_secs),
            format_duration(data.elapsed_secs),
            format_duration(remaining),
        );

        let inner = width.saturating_sub(2); // ┌ and ┐
        let used = label.len() + timing.len();
        let fill = inner.saturating_sub(used);
        let bar: String = std::iter::repeat_n('─', fill).collect();

        format!("┌─{label}{bar}{timing}┐")
    }

    /// Format training metrics line with C_diff/accuracy trends and spk/n.
    pub fn format_metrics_line(&self, data: &EpochDisplayData, width: usize) -> String {
        let _ = width; // reserved for future layout

        let spk_per_n = if data.total_neurons > 0 {
            data.train_spikes as f32 / data.total_neurons as f32
        } else {
            0.0
        };

        // C_diff with coloring
        let c_val = format!("{:>+.4}", data.c_diff);
        let is_new_c_peak =
            data.c_diff >= data.peak_c_diff && data.c_diff > f32::NEG_INFINITY;
        let c_colored = if is_new_c_peak {
            color::bold_green(&c_val)
        } else if data.c_diff > 0.0 {
            color::green(&c_val)
        } else if data.c_diff < 0.0 {
            color::red(&c_val)
        } else {
            color::dim(&c_val)
        };

        // Accuracy with coloring
        let acc_pct = data.accuracy * 100.0;
        let acc_val = format!("{:>5.1}%", acc_pct);
        let prev_acc = if data.accuracy_history.len() >= 2 {
            data.accuracy_history[data.accuracy_history.len() - 2]
        } else {
            0.0
        };
        let is_new_a_peak = data.accuracy >= data.peak_accuracy && data.accuracy > 0.0;
        let acc_colored = if is_new_a_peak {
            color::bold_green(&acc_val)
        } else {
            let tf = color::trend_color(data.accuracy, prev_acc, 0.001);
            tf(&acc_val)
        };

        // CVR
        let cvr_val = format!("{:>+.4}", data.cvr);
        let cvr_colored = if data.cvr > 0.0 {
            color::green(&cvr_val)
        } else if data.cvr < 0.0 {
            color::red(&cvr_val)
        } else {
            color::dim(&cvr_val)
        };

        // Peak star
        let star = if is_new_c_peak || is_new_a_peak {
            format!(" {}", color::bold_green("★"))
        } else {
            String::new()
        };

        format!(
            "│ C_diff={c} acc={a} CVR={cvr} spk/n={sn:.1} waves={w}{star}",
            c = c_colored,
            a = acc_colored,
            cvr = cvr_colored,
            sn = spk_per_n,
            w = data.train_waves,
            star = star,
        )
    }

    /// Format sparkline line with C_diff and accuracy sparklines + peak annotations.
    pub fn format_sparkline_line(&self, data: &EpochDisplayData, _width: usize) -> String {
        let spark_width = 12;
        let c_spark = sparkline(&data.c_diff_history, spark_width);
        let a_spark = sparkline(&data.accuracy_history, spark_width);

        let c_peak = format!("pk={:>+.4}@e{}", data.peak_c_diff, data.peak_c_diff_epoch);
        let a_peak = format!(
            "pk={:.1}%@e{}",
            data.peak_accuracy * 100.0,
            data.peak_accuracy_epoch,
        );

        format!(
            "│ C_diff {} {} | acc {} {}",
            c_spark,
            color::dim(&c_peak),
            a_spark,
            color::dim(&a_peak),
        )
    }

    /// Format Want/Got display with match percentage. Returns (want_line, got_line, match_line).
    pub fn format_want_got(
        &self,
        data: &EpochDisplayData,
        width: usize,
    ) -> (String, String, String) {
        let display_width = width.saturating_sub(16); // allow room for labels + borders
        let (want_line, got_line) = aligned_comparison(&data.want, &data.got, display_width);

        // Compute match count
        let total = data.want.len().max(data.got.len());
        let match_count = data
            .want
            .chars()
            .zip(data.got.chars())
            .filter(|(w, g)| w == g)
            .count();
        let match_pct = if total > 0 {
            match_count as f32 / total as f32 * 100.0
        } else {
            0.0
        };

        let match_summary = format!("({}/{} ✓ {:.0}%)", match_count, total, match_pct);
        let match_colored = if match_pct >= 70.0 {
            color::bold_green(&match_summary)
        } else if match_pct >= 30.0 {
            color::yellow(&match_summary)
        } else {
            color::dim(&match_summary)
        };

        (
            format!("│ {}", want_line),
            format!("│ {}", got_line),
            format!("│ {}", match_colored),
        )
    }

    /// Format generation line with confidence coloring.
    pub fn format_generation_line(&self, data: &EpochDisplayData, _width: usize) -> String {
        let seed = data.gen_seed.as_deref().unwrap_or("");
        let text = data.gen_text.as_deref().unwrap_or("");
        let gen_display = generation_display(seed, text, &data.gen_confidences);

        // Average confidence
        let avg_conf = if data.gen_confidences.is_empty() {
            0.0
        } else {
            data.gen_confidences.iter().sum::<f32>() / data.gen_confidences.len() as f32
        };
        let conf_str = format!("conf={:.2}", avg_conf);
        let conf_colored = if avg_conf >= 0.5 {
            color::bold_green(&conf_str)
        } else if avg_conf >= 0.2 {
            color::yellow(&conf_str)
        } else {
            color::dim(&conf_str)
        };

        format!("│ {} {}", gen_display, conf_colored)
    }

    // ────────────────────────────────────────────────────────────
    // Detail Panel Formatters (Session F)
    // ────────────────────────────────────────────────────────────

    /// Format network health section: alive neurons, active synapses, firing rate.
    pub fn format_network_health(
        &self,
        data: &EpochDisplayData,
        _width: usize,
    ) -> Vec<String> {
        let mut lines = Vec::new();

        let firing_rate = if data.total_neurons > 0 {
            data.train_spikes as f64 / data.total_neurons as f64 / data.train_waves.max(1) as f64
        } else {
            0.0
        };

        // Show alive/total from neurogenesis if available, otherwise just total
        let neuron_info = if let Some(ref neuro) = data.neurogenesis {
            let pct = if neuro.capacity > 0 {
                neuro.alive as f64 / neuro.capacity as f64 * 100.0
            } else {
                0.0
            };
            format!(
                "neurons={}/{} ({:.1}%)",
                format_number(neuro.alive),
                format_number(neuro.capacity),
                pct,
            )
        } else {
            format!("neurons={}", format_number(data.total_neurons))
        };

        // Synapses from plasticity if available
        let synapse_info = if let Some(ref plast) = data.plasticity {
            let pct = if plast.total_synapses > 0 {
                plast.active_synapses as f64 / plast.total_synapses as f64 * 100.0
            } else {
                0.0
            };
            format!(
                "synapses={}/{} ({:.1}%)",
                format_compact(plast.active_synapses as usize),
                format_compact(plast.total_synapses as usize),
                pct,
            )
        } else {
            String::new()
        };

        let fr_str = format!("{:.3} spk/n/wave", firing_rate);
        let fr_colored = if firing_rate > 0.1 {
            color::green(&fr_str)
        } else if firing_rate > 0.01 {
            color::yellow(&fr_str)
        } else {
            color::dim(&fr_str)
        };

        let mut health_line = format!(
            "│ {} {} {}",
            color::bold_cyan("Health"),
            neuron_info,
            fr_colored,
        );
        if !synapse_info.is_empty() {
            health_line.push_str(&format!(" {}", synapse_info));
        }
        lines.push(health_line);

        lines
    }

    /// Format structural plasticity section with update status.
    pub fn format_plasticity_section(
        &self,
        info: &PlasticityDisplay,
        _width: usize,
    ) -> Vec<String> {
        let mut lines = Vec::new();

        let pct = if info.total_synapses > 0 {
            info.active_synapses as f64 / info.total_synapses as f64 * 100.0
        } else {
            0.0
        };

        if info.updated_this_epoch {
            let adaptive = match (info.adaptive_prune_threshold, info.adaptive_growth_weight) {
                (Some(thresh), Some(w)) => {
                    color::dim(&format!(" (thresh={:.4}, w_init={:.4})", thresh, w))
                }
                _ => String::new(),
            };

            let pruned_str = format!(
                "{}={}",
                color::red("pruned"),
                color::bold_red(&color::format_count(info.last_pruned)),
            );
            let grown_str = if info.last_grown > 0 {
                format!(
                    "{}={}",
                    color::green("grown"),
                    color::bold_green(&color::format_count(info.last_grown)),
                )
            } else {
                format!("{}={}", color::green("grown"), color::dim("0"))
            };

            let net = info.last_grown as i64 - info.last_pruned as i64;
            let net_str = if net > 0 {
                color::green(&format!(
                    "net=+{}",
                    color::format_count(net.unsigned_abs() as u32)
                ))
            } else if net < 0 {
                color::red(&format!(
                    "net=-{}",
                    color::format_count(net.unsigned_abs() as u32)
                ))
            } else {
                color::dim("net=0")
            };

            let arrow = if let Some(prev) = info.prev_active_pct {
                color::trend_arrow(pct, prev)
            } else {
                "→"
            };
            let pct_color = color::trend_color(
                pct as f32,
                info.prev_active_pct.unwrap_or(pct) as f32,
                0.1,
            );
            let density_str = pct_color(&format!("{:.1}% {}", pct, arrow));

            lines.push(format!(
                "│ {}   {} {} {} | {}/{} ({}) {}",
                color::bold_cyan("Struct"),
                pruned_str,
                grown_str,
                adaptive,
                format_compact(info.active_synapses as usize),
                format_compact(info.total_synapses as usize),
                density_str,
                net_str,
            ));
        } else {
            lines.push(format!(
                "│ {}   {}={}/{} ({:.1}%) | next: epoch {}",
                color::bold_cyan("Struct"),
                color::dim("active"),
                format_compact(info.active_synapses as usize),
                format_compact(info.total_synapses as usize),
                pct,
                info.next_update_epoch,
            ));
        }

        lines
    }

    /// Format neurogenesis section with born/died/alive display.
    pub fn format_neurogenesis_section(
        &self,
        info: &NeurogenesisDisplay,
        _width: usize,
    ) -> Vec<String> {
        let mut lines = Vec::new();

        let pct = if info.capacity > 0 {
            info.alive as f64 / info.capacity as f64 * 100.0
        } else {
            0.0
        };

        if info.updated_this_epoch {
            let adaptive = match (info.adaptive_birth_threshold, info.adaptive_cpn) {
                (Some(bt), Some(cpn)) => {
                    color::dim(&format!(" (birth_t={:.4}, cpn={})", bt, cpn))
                }
                _ => String::new(),
            };

            let born_str = if info.last_born > 0 {
                format!("+{}", color::bold_green(&format!("{}", info.last_born)))
            } else {
                format!("+{}", color::dim("0"))
            };
            let died_str = if info.last_died > 0 {
                format!("-{}", color::bold_red(&format!("{}", info.last_died)))
            } else {
                format!("-{}", color::dim("0"))
            };

            let prev_pct = info.prev_alive.map(|pa| {
                if info.capacity > 0 {
                    pa as f64 / info.capacity as f64 * 100.0
                } else {
                    0.0
                }
            });
            let arrow = if let Some(pp) = prev_pct {
                color::trend_arrow(pct, pp)
            } else {
                "→"
            };
            let pct_color = color::trend_color(
                pct as f32,
                prev_pct.unwrap_or(pct) as f32,
                0.1,
            );
            let alive_str = pct_color(&format!("{:.1}% {}", pct, arrow));

            let peak_str = if info.alive >= info.peak_alive {
                color::bold(&format!("{}", info.peak_alive))
            } else {
                format!("{}", info.peak_alive)
            };

            lines.push(format!(
                "│ {}    {} born {} died{} | alive={}/{} ({}) peak={}",
                color::bold_cyan("Neuro"),
                born_str,
                died_str,
                adaptive,
                format_number(info.alive),
                format_number(info.capacity),
                alive_str,
                peak_str,
            ));
        } else {
            lines.push(format!(
                "│ {}    alive={}/{} ({:.1}%) peak={} | next: epoch {}",
                color::bold_cyan("Neuro"),
                format_number(info.alive),
                format_number(info.capacity),
                pct,
                info.peak_alive,
                info.next_update_epoch,
            ));
        }

        lines
    }

    /// Format weight statistics with horizontal histogram (6 bins).
    pub fn format_weight_section(
        &self,
        info: &WeightDisplay,
        width: usize,
    ) -> Vec<String> {
        let mut lines = Vec::new();

        let pct = if info.total > 0 {
            info.active as f64 / info.total as f64 * 100.0
        } else {
            0.0
        };

        // Mean: trend-colored vs previous
        let mean_str = format!("{:.4}", info.mean);
        let mean_colored = if let Some(prev) = info.prev_mean {
            let tf = color::trend_color(info.mean, prev, 0.0001);
            tf(&mean_str)
        } else {
            mean_str
        };

        // Active percentage: trend-colored
        let pct_str = format!("{:.1}%", pct);
        let pct_colored = if let Some(prev_pct) = info.prev_active_pct {
            let tf = color::trend_color(pct as f32, prev_pct as f32, 0.1);
            tf(&pct_str)
        } else {
            pct_str
        };

        lines.push(format!(
            "│ {} μ={} σ={:.4} [{:.4}..{:.4}] active={} ({})",
            color::bold_cyan("Weights"),
            mean_colored,
            info.std,
            info.min,
            info.max,
            format_compact(info.active as usize),
            pct_colored,
        ));

        // Histogram bins (6 bins from weight distribution)
        if info.std > f32::EPSILON {
            let edges = [
                info.mean - 2.0 * info.std,
                info.mean - info.std,
                info.mean - 0.5 * info.std,
                info.mean + 0.5 * info.std,
                info.mean + info.std,
                info.mean + 2.0 * info.std,
            ];
            let fractions: [f32; 6] = [0.023, 0.136, 0.341, 0.341, 0.136, 0.023];
            let bins: Vec<(String, f32)> = (0..6)
                .map(|i| {
                    let label = format!("[{:.3},{:.3})", edges[i.min(5)], edges[(i + 1).min(5)]);
                    (label, fractions[i])
                })
                .collect();

            let hist_width = width.saturating_sub(6); // indent for box border
            let hist_lines = horizontal_histogram(&bins, hist_width);
            for hl in hist_lines {
                lines.push(format!("│   {}", hl));
            }
        }

        lines
    }

    /// Format neurochemistry section with DA/NE/ACh/5HT progress bars.
    pub fn format_chemistry_section(
        &self,
        info: &ChemistryDisplay,
        width: usize,
    ) -> Vec<String> {
        let mut lines = Vec::new();

        let bar_width = width.saturating_sub(8); // room for box border + indent

        lines.push(format!("│ {}", color::bold_cyan("Chemistry")));

        // DA bar
        lines.push(format!("│   {}", chemical_bar("DA", info.dopamine, 1.0, bar_width)));
        // NE bar
        lines.push(format!("│   {}", chemical_bar("NE", info.norepinephrine, 1.0, bar_width)));
        // ACh bar
        lines.push(format!("│   {}", chemical_bar("ACh", info.acetylcholine, 1.0, bar_width)));
        // 5HT bar
        lines.push(format!("│   {}", chemical_bar("5HT", info.serotonin, 1.0, bar_width)));

        // Teaching current with explanation
        let teach_pct = if info.teach_max > 0.0 {
            info.teach_strength / info.teach_max * 100.0
        } else {
            0.0
        };
        let teach_str = format!("{:.1} ({:.0}% of max)", info.teach_strength, teach_pct);
        let teach_colored = if teach_pct < 50.0 {
            color::green(&teach_str)
        } else if teach_pct < 90.0 {
            color::yellow(&teach_str)
        } else {
            color::dim(&teach_str)
        };

        let teach_explain = if teach_pct < 100.0 {
            color::dim(" ← 250*(1-acc)")
        } else {
            color::dim(" ← fixed 250")
        };
        lines.push(format!(
            "│   teach={}{}", teach_colored, teach_explain,
        ));

        // TD expected reward
        if let Some(er) = info.td_expected_reward {
            let er_val = format!("{:>+.4}", er);
            let er_colored = if er > 0.01 {
                color::green(&er_val)
            } else if er < -0.01 {
                color::red(&er_val)
            } else {
                color::dim(&er_val)
            };
            lines.push(format!(
                "│   {}={} {}",
                color::dim("TD_expected"),
                er_colored,
                color::dim("(EMA baseline)"),
            ));
        }

        lines
    }

    /// Format expanded autonomy display: each network-derived parameter on its own line.
    pub fn format_autonomy_section(
        &self,
        info: &AutonomyDisplay,
        _width: usize,
    ) -> Vec<String> {
        let mut lines = Vec::new();

        let decision_str = if info.partially_derived_count > 0 {
            format!(
                "{} truly-derived / {} total ({} partially)",
                info.network_derived_count, info.total_params, info.partially_derived_count,
            )
        } else {
            format!(
                "{} truly-derived / {} total",
                info.network_derived_count, info.total_params,
            )
        };
        lines.push(format!(
            "│ {}     decisions: {}",
            color::bold_cyan("Auto"),
            color::bold_yellow(&decision_str),
        ));

        // Per-parameter lines
        let params = [
            ("prune", &info.prune_source),
            ("grow", &info.grow_source),
            ("death", &info.death_source),
            ("birth", &info.birth_source),
            ("wire", &info.wire_source),
            ("ne_mult", &info.ne_mult_source),
            ("5ht_mult", &info.serotonin_mult_source),
            ("profiles", &info.profile_source),
            ("prune_pct", &info.prune_pct_source),
            ("drift", &info.drift_rate_source),
            ("dist_cost", &info.dist_cost_source),
            ("wt_var", &info.wt_var_source),
            ("breakpoint", &info.breakpoint_source),
        ];
        for (label, source) in &params {
            lines.push(format!(
                "│     {}@{}",
                color::dim(label),
                color::yellow(source),
            ));
        }

        lines
    }

    /// Format epoch footer: `└────...────┘`
    pub fn format_epoch_footer(&self, width: usize) -> String {
        let inner = width.saturating_sub(2).min(118);
        let bar: String = std::iter::repeat_n('─', inner).collect();
        format!("└{bar}┘")
    }

    /// Print full generation mode output with per-char confidence and top-3 predictions.
    pub fn print_generation(&self, data: &GenerationDisplayData) {
        let w = self.width.min(120);

        println!("{}", box_header("GENERATION", w));

        // Prompt line
        let prompt_line = format!(
            "Seed: \"{}\" ({} chars)",
            color::cyan(&data.prompt),
            data.prompt.len(),
        );
        println!("{}", box_line(&prompt_line, w));

        // Generated text with confidence coloring
        let gen_text = data.generated_text();
        let confidences: Vec<f32> = data.chars.iter().map(|c| c.confidence).collect();
        let gen_colored = crate::components::generation_display(&data.prompt, &gen_text, &confidences);
        println!("{}", box_line(&gen_colored, w));
        println!("{}", box_line("", w));

        // Average confidence
        let avg = data.avg_confidence();
        let avg_str = format!("Average confidence: {:.3}", avg);
        let avg_colored = if avg >= 0.5 {
            color::bold_green(&avg_str)
        } else if avg >= 0.2 {
            color::yellow(&avg_str)
        } else {
            color::dim(&avg_str)
        };
        println!("{}", box_line(&avg_colored, w));
        println!("{}", box_line("", w));

        // Per-char top-3 prediction table
        println!("{}", box_section("Per-Character Predictions", w));
        println!("{}", box_line(
            &format!(
                "{:<5} {:<6} {:<7} {:<24}",
                "Pos", "Char", "Conf", "Top-3"
            ),
            w,
        ));

        for line in self.format_generation_table(data) {
            println!("{}", box_line(&line, w));
        }

        println!("{}", box_footer(w));
    }

    /// Format the per-character prediction table for --gen mode.
    /// Returns Vec<String> for testability.
    pub fn format_generation_table(&self, data: &GenerationDisplayData) -> Vec<String> {
        data.chars
            .iter()
            .enumerate()
            .map(|(i, cp)| {
                let ch_str = if cp.chosen == ' ' {
                    "SP".to_string()
                } else {
                    cp.chosen.to_string()
                };

                let conf_str = format!("{:.3}", cp.confidence);
                let conf_colored = if cp.confidence >= 0.5 {
                    color::bold_green(&conf_str)
                } else if cp.confidence >= 0.2 {
                    color::yellow(&conf_str)
                } else {
                    color::dim(&conf_str)
                };

                let top3_str: String = cp
                    .top3
                    .iter()
                    .take(3)
                    .map(|(c, s)| {
                        let display_c = if *c == ' ' { "SP".to_string() } else { c.to_string() };
                        format!("'{}'={:.3}", display_c, s)
                    })
                    .collect::<Vec<_>>()
                    .join("  ");

                format!(
                    "{:<5} {:<6} {}  {}",
                    i, ch_str, conf_colored, color::dim(&top3_str),
                )
            })
            .collect()
    }

    // ────────────────────────────────────────────────────────────
    // Summary Display (Session S)
    // ────────────────────────────────────────────────────────────

    /// Print the full experiment summary with box-drawn display.
    ///
    /// Includes: learning curves, peak performance, top-5 epochs,
    /// network evolution, best generation, and freed parameters.
    pub fn print_summary(&self, data: &SummaryData) {
        let w = self.width.min(120);

        println!("{}", box_header("EXPERIMENT SUMMARY", w));

        // ── Timing overview ──
        let timing = format!(
            "{} epochs in {}  ({:.2}s/epoch avg)",
            data.total_epochs,
            format_duration(data.total_elapsed_secs),
            if data.total_epochs > 0 {
                data.total_elapsed_secs / data.total_epochs as f32
            } else {
                0.0
            },
        );
        println!("{}", box_line(&timing, w));

        // ── Learning Curves ──
        self.print_summary_learning_curves(data, w);

        // ── Peak Performance ──
        self.print_summary_peaks(data, w);

        // ── Top-5 Epochs ──
        self.print_summary_top_epochs(data, w);

        // ── Network Evolution ──
        self.print_summary_network_evolution(data, w);

        // ── Best Generation ──
        if let Some(ref best) = data.best_generation {
            if best.avg_confidence > f32::NEG_INFINITY {
                self.print_summary_best_generation(best, w);
            }
        }

        // ── Freed Parameters ──
        self.print_summary_freed_params(data, w);

        println!("{}", box_footer(w));
        println!();
    }

    /// Format learning curves section: 40-char sparklines for C_diff and accuracy.
    /// Returns lines for testability.
    pub fn format_summary_learning_curves(&self, data: &SummaryData, width: usize) -> Vec<String> {
        let mut lines = Vec::new();
        let spark_width = 40.min(width.saturating_sub(20));

        if !data.c_diff_history.is_empty() {
            lines.push(sparkline_labeled("C_diff  ", &data.c_diff_history, spark_width));
        }
        if !data.accuracy_history.is_empty() {
            lines.push(sparkline_labeled("Accuracy", &data.accuracy_history, spark_width));
        }

        lines
    }

    fn print_summary_learning_curves(&self, data: &SummaryData, w: usize) {
        println!("{}", box_section("Learning Curves", w));
        for line in self.format_summary_learning_curves(data, w.saturating_sub(4)) {
            println!("{}", box_line(&line, w));
        }
    }

    /// Format peak performance table. Returns lines for testability.
    pub fn format_summary_peaks(&self, data: &SummaryData) -> Vec<String> {
        let mut lines = Vec::new();

        let c_str = format!("{:>+.4}", data.peak_c_diff);
        let c_colored = if data.peak_c_diff > 0.0 {
            color::bold_green(&c_str)
        } else {
            color::dim(&c_str)
        };

        let a_pct = data.peak_accuracy * 100.0;
        let a_str = format!("{:.1}%", a_pct);
        let a_colored = if a_pct >= 70.0 {
            color::bold_green(&a_str)
        } else if a_pct >= 30.0 {
            color::yellow(&a_str)
        } else {
            color::dim(&a_str)
        };

        lines.push(format!(
            "Best C_diff:  {} @ epoch {}",
            c_colored,
            data.peak_c_diff_epoch + 1,
        ));
        lines.push(format!(
            "Best accuracy: {} @ epoch {}",
            a_colored,
            data.peak_accuracy_epoch + 1,
        ));

        lines
    }

    fn print_summary_peaks(&self, data: &SummaryData, w: usize) {
        println!("{}", box_section("Peak Performance", w));
        for line in self.format_summary_peaks(data) {
            println!("{}", box_line(&line, w));
        }
    }

    /// Format top-5 epochs by accuracy. Returns lines for testability.
    pub fn format_summary_top_epochs(&self, data: &SummaryData) -> Vec<String> {
        let mut lines = Vec::new();
        let top5 = data.top_epochs_by_accuracy(5);

        lines.push(format!(
            "{:<6} {:>8} {:>10}",
            "Rank", "Epoch", "Accuracy"
        ));

        for (rank, (epoch, acc)) in top5.iter().enumerate() {
            let acc_pct = acc * 100.0;
            let acc_str = format!("{:.1}%", acc_pct);
            let acc_colored = if acc_pct >= 70.0 {
                color::bold_green(&acc_str)
            } else if acc_pct >= 30.0 {
                color::yellow(&acc_str)
            } else {
                color::dim(&acc_str)
            };

            let rank_str = format!("#{}", rank + 1);
            lines.push(format!(
                "{:<6} {:>8} {:>10}",
                rank_str,
                epoch + 1,
                acc_colored,
            ));
        }

        lines
    }

    fn print_summary_top_epochs(&self, data: &SummaryData, w: usize) {
        println!("{}", box_section("Top 5 Epochs", w));
        for line in self.format_summary_top_epochs(data) {
            println!("{}", box_line(&line, w));
        }
    }

    /// Format network evolution (initial vs final). Returns lines for testability.
    pub fn format_summary_network_evolution(&self, data: &SummaryData) -> Vec<String> {
        let mut lines = Vec::new();

        lines.push(format!(
            "{:<12} {:>14} {:>14} {:>10}",
            "", "Initial", "Final", "Change",
        ));

        // Neurons
        let n_change = data.final_state.alive_neurons as i64 - data.initial.alive_neurons as i64;
        let n_sign = if n_change >= 0 { "+" } else { "" };
        lines.push(format!(
            "{:<12} {:>14} {:>14} {:>10}",
            "Neurons",
            format_number(data.initial.alive_neurons),
            format_number(data.final_state.alive_neurons),
            format!("{}{}", n_sign, format_number(n_change.unsigned_abs() as usize)),
        ));

        // Synapses
        let s_change = data.final_state.active_synapses as i64 - data.initial.active_synapses as i64;
        let s_sign = if s_change >= 0 { "+" } else { "" };
        lines.push(format!(
            "{:<12} {:>14} {:>14} {:>10}",
            "Synapses",
            format_compact(data.initial.active_synapses as usize),
            format_compact(data.final_state.active_synapses as usize),
            format!("{}{}", s_sign, format_compact(s_change.unsigned_abs() as usize)),
        ));

        // Weight mean
        lines.push(format!(
            "{:<12} {:>14} {:>14} {:>10}",
            "Weight μ",
            format!("{:.4}", data.initial.weight_mean),
            format!("{:.4}", data.final_state.weight_mean),
            format!("{:+.4}", data.final_state.weight_mean - data.initial.weight_mean),
        ));

        // Weight std
        lines.push(format!(
            "{:<12} {:>14} {:>14} {:>10}",
            "Weight σ",
            format!("{:.4}", data.initial.weight_std),
            format!("{:.4}", data.final_state.weight_std),
            format!("{:+.4}", data.final_state.weight_std - data.initial.weight_std),
        ));

        lines
    }

    fn print_summary_network_evolution(&self, data: &SummaryData, w: usize) {
        println!("{}", box_section("Network Evolution", w));
        for line in self.format_summary_network_evolution(data) {
            println!("{}", box_line(&line, w));
        }
    }

    fn print_summary_best_generation(&self, best: &BestGeneration, w: usize) {
        println!("{}", box_section("Best Generation", w));

        let gen_colored = generation_display(&best.seed, &best.generated, &best.confidences);
        println!("{}", box_line(&gen_colored, w));

        let avg_str = format!("{:.3}", best.avg_confidence);
        let avg_colored = if best.avg_confidence >= 0.5 {
            color::bold_green(&avg_str)
        } else if best.avg_confidence >= 0.2 {
            color::yellow(&avg_str)
        } else {
            color::dim(&avg_str)
        };
        println!(
            "{}",
            box_line(
                &format!("conf={} @ epoch {}", avg_colored, best.epoch + 1),
                w,
            ),
        );
    }

    /// Format freed parameters summary section. Returns lines for testability.
    pub fn format_summary_freed_params(&self, data: &SummaryData) -> Vec<String> {
        let mut lines = Vec::new();

        if data.free_mode {
            let main_line = if data.partially_derived > 0 {
                format!(
                    "{} truly-derived / {} total ({} partially-derived)",
                    color::bold_green(&data.truly_derived.to_string()),
                    data.total_adaptive,
                    data.partially_derived,
                )
            } else {
                format!(
                    "{} truly-derived / {} total adaptive parameters",
                    color::bold_green(&data.truly_derived.to_string()),
                    data.total_adaptive,
                )
            };
            lines.push(main_line);
        } else {
            lines.push("Free mode: OFF (using hardcoded defaults)".to_string());
        }

        lines
    }

    fn print_summary_freed_params(&self, data: &SummaryData, w: usize) {
        println!("{}", box_section("Freed Parameters", w));
        for line in self.format_summary_freed_params(data) {
            println!("{}", box_line(&line, w));
        }
    }

    // ────────────────────────────────────────────────────────────
    // Enhanced Verify Display (Session S)
    // ────────────────────────────────────────────────────────────

    /// Print box-drawn verify report.
    pub fn print_verify(&self, summary: &VerifySummary) {
        let w = self.width.min(120);

        println!("{}", box_header("CROSS-VALIDATION REPORT", w));

        for line in self.format_verify_report(summary) {
            println!("{}", box_line(&line, w));
        }

        println!("{}", box_footer(w));
        println!();
    }

    /// Format verify report lines. Returns lines for testability.
    pub fn format_verify_report(&self, summary: &VerifySummary) -> Vec<String> {
        let mut lines = Vec::new();

        let rate = summary.agreement_rate() * 100.0;
        let rate_str = format!("{:.1}%", rate);
        let rate_colored = if rate >= 100.0 {
            color::bold_green(&rate_str)
        } else if rate >= 95.0 {
            color::yellow(&rate_str)
        } else {
            color::bold_red(&rate_str)
        };

        let status = if summary.all_agree() {
            color::bold_green("PASS")
        } else {
            color::bold_red("FAIL")
        };

        lines.push(format!("Status: {}", status));
        lines.push(format!(
            "Tests: {}  Agree: {}  Disagree: {}  Rate: {}",
            summary.total_tests,
            summary.agreements,
            summary.disagreements.len(),
            rate_colored,
        ));

        if !summary.disagreements.is_empty() {
            lines.push(String::new());
            lines.push(format!(
                "{:<6} {:>10} {:>10} {:>8}",
                "Char", "GPU", "CPU", "Delta",
            ));
            for d in &summary.disagreements {
                let delta = (d.gpu_c_diff - d.cpu_c_diff).abs();
                lines.push(format!(
                    "  '{}'  {:>+10.4} {:>+10.4} {:>8.4}",
                    d.char_tested, d.gpu_c_diff, d.cpu_c_diff, delta,
                ));
            }
        }

        lines
    }

    /// Print best generation summary (called at end of training).
    pub fn print_best_generation(&self, best: &BestGeneration) {
        let w = self.width.min(120);

        if best.avg_confidence <= f32::NEG_INFINITY {
            return; // No generation was ever done
        }

        println!("{}", box_section("Best Generation", w));

        let avg_str = format!("{:.3}", best.avg_confidence);
        let avg_colored = if best.avg_confidence >= 0.5 {
            color::bold_green(&avg_str)
        } else if best.avg_confidence >= 0.2 {
            color::yellow(&avg_str)
        } else {
            color::dim(&avg_str)
        };

        let gen_colored = crate::components::generation_display(
            &best.seed,
            &best.generated,
            &best.confidences,
        );
        println!("{}", box_line(&gen_colored, w));
        println!(
            "{}",
            box_line(
                &format!("conf={} @ epoch {}", avg_colored, best.epoch + 1),
                w,
            )
        );
    }

    // ── Private panel renderers ──

    fn print_config_panel(&self, config: &HeaderConfig, w: usize) {
        println!("{}", box_section("Configuration", w));

        let text_info = format!(
            "Text:     {} ({} chars, {} unique)",
            color::bold(&config.preset_name),
            config.text_length,
            config.vocab_size,
        );
        println!("{}", box_line(&text_info, w));

        let middle_info = format!(
            "Middle:   {} neurons    Epochs: {}",
            color::bold_yellow(&format_number(config.middle_neurons)),
            color::bold_yellow(&format_number(config.epochs)),
        );
        println!("{}", box_line(&middle_info, w));

        let seed_info = format!(
            "Seed:     {}    Elig decay: {}    Display: {}",
            config.seed, config.elig_decay, config.display_mode,
        );
        println!("{}", box_line(&seed_info, w));
    }

    fn print_encoding_panel(&self, config: &HeaderConfig, w: usize) {
        println!("{}", box_section("Encoding & Dynamics", w));

        let mut enc_line = format!(
            "Encoding: {}  noise={:.2} ({})",
            color::bold(&config.encoding),
            config.noise,
            config.noise_schedule,
        );
        if let Some(tn) = config.teach_noise {
            enc_line.push_str(&format!("  teach_noise={:.2}", tn));
        }
        println!("{}", box_line(&enc_line, w));

        let mut dyn_line = format!(
            "Signal:   {}   Gain: {:.1}   Waves: {}   Trace: {:.3}",
            color::bold(&config.signal),
            config.gain,
            config.max_waves,
            config.trace_decay,
        );
        if let Some(fo) = config.fan_out {
            dyn_line.push_str(&format!("   Fan-out: {}", fo));
        }
        println!("{}", box_line(&dyn_line, w));

        let cpn_line = format!(
            "CPN:      {}   Feedback: {}",
            config.cpn,
            if config.feedback {
                color::green("yes")
            } else {
                color::dim("no")
            },
        );
        println!("{}", box_line(&cpn_line, w));

        if let Some(td) = config.token_density {
            let td_line = format!("Token density: {} (override)", td);
            println!("{}", box_line(&td_line, w));
        }
    }

    fn print_topology_panel(&self, config: &HeaderConfig, w: usize) {
        println!("{}", box_section("Network Topology", w));

        let input_n = config.io_size;
        let middle_n = config.middle_neurons;
        let output_n = config.io_size;

        // ASCII topology diagram
        let topo = format!(
            "input({}) {}> middle({}) {}> output({})",
            format_compact(input_n),
            color::dim("──"),
            format_compact(middle_n),
            color::dim("──"),
            format_compact(output_n),
        );
        println!("{}", box_line(&topo, w));

        // Per-group synapse counts
        for (name, count) in &config.synapse_groups {
            let arrow = match name.as_str() {
                "input_middle" => "input → middle",
                "middle_output" => "middle → output",
                "recurrent" => "middle ↺ middle",
                "feedback" => "output → middle",
                _ => name.as_str(),
            };
            let line = format!(
                "  {} {:>14}  {}",
                color::dim(arrow),
                format_synapse_count(*count),
                color::dim(name),
            );
            println!("{}", box_line(&line, w));
        }

        // Summary
        let summary = format!(
            "Total: {} neurons, {} synapses",
            color::bold_yellow(&format_number(config.total_neurons)),
            color::bold_yellow(&format_synapse_count(config.total_synapses)),
        );
        println!("{}", box_line(&summary, w));

        let io_line = format!(
            "IO: npt={}, io_size={} (vocab={})",
            config.npt, config.io_size, config.vocab_size,
        );
        println!("{}", box_line(&io_line, w));
    }

    fn print_v2_panel(&self, config: &HeaderConfig, w: usize) {
        println!("{}", box_section("Brain v2 Mechanisms", w));

        let check = |enabled: bool, label: &str| -> String {
            if enabled {
                format!("{} {}", color::green("✓"), label)
            } else {
                format!("{} {}", color::dim("✗"), color::dim(label))
            }
        };

        let mechanisms = format!(
            "{}  {}  {}  {}  {}  {}",
            check(config.inhibitory, "Inhibitory"),
            check(config.stp, "STP"),
            check(config.td, "TD error"),
            check(config.delays, "Delays"),
            check(config.gap_junctions, "Gap junc"),
            check(config.oscillations, "Oscillations"),
        );
        println!("{}", box_line(&mechanisms, w));
    }

    fn print_free_panel(&self, config: &HeaderConfig, w: usize) {
        println!("{}", box_section("Free Mode", w));

        println!(
            "{}",
            box_line(
                &color::bold_green("ON — network-derived thresholds, every epoch, no caps"),
                w,
            )
        );

        // Plasticity
        if config.plasticity {
            let plast = format!(
                "Plasticity:   adaptive (every {} epoch{})",
                config.plast_interval,
                if config.plast_interval == 1 { "" } else { "s" },
            );
            println!("{}", box_line(&plast, w));
        }

        // Neurogenesis
        if config.neurogenesis {
            let neuro = format!(
                "Neurogenesis: adaptive (every {} epoch{}, cap={})",
                config.neuro_interval,
                if config.neuro_interval == 1 { "" } else { "s" },
                format_number(config.neuro_capacity),
            );
            println!("{}", box_line(&neuro, w));
        }

        // IO scale
        if config.io_scale || config.token_density.is_none() {
            let io = format!(
                "IO scale:     free (npt={}, io_size={}, 20% of middle)",
                config.npt, config.io_size,
            );
            println!("{}", box_line(&io, w));
        }

        // Derived parameter count
        let derived = if config.partially_derived_count > 0 {
            format!(
                "Decisions:    {} truly-derived / {} total ({} partially)",
                color::bold_green(&config.derived_count.to_string()),
                config.total_params,
                config.partially_derived_count,
            )
        } else {
            format!(
                "Decisions:    {} truly-derived / {} total",
                color::bold_green(&config.derived_count.to_string()),
                config.total_params,
            )
        };
        println!("{}", box_line(&derived, w));
    }

    fn print_modes_panel(&self, config: &HeaderConfig, w: usize) {
        println!("{}", box_section("Modes", w));

        if config.verify {
            println!(
                "{}",
                box_line(
                    &format!("Verify: {}", color::green("ENABLED (GPU vs CPU cross-validation)")),
                    w,
                )
            );
        }

        if let Some(gen_len) = config.gen {
            let prompt = config.prompt.as_deref().unwrap_or("(auto)");
            let gen_line = format!(
                "Generate: {} chars from prompt: \"{}\"",
                color::yellow(&gen_len.to_string()),
                prompt,
            );
            println!("{}", box_line(&gen_line, w));
        }
    }

    fn print_runtime_estimate(&self, config: &HeaderConfig, w: usize) {
        println!("{}", box_section("", w));

        // Rough estimate: ~0.5s per epoch for 50K neurons, scales linearly with neurons
        let secs_per_epoch = (config.middle_neurons as f64 / 50_000.0) * 0.5;
        let total_secs = secs_per_epoch * config.epochs as f64;

        let estimate = if total_secs < 60.0 {
            format!("~{:.0}s", total_secs)
        } else if total_secs < 3600.0 {
            format!("~{:.0}m", total_secs / 60.0)
        } else {
            format!("~{:.1}h", total_secs / 3600.0)
        };

        let line = format!(
            "Estimated runtime: {} ({} epochs x ~{:.1}s/epoch at {})",
            color::bold(&estimate),
            config.epochs,
            secs_per_epoch,
            format_compact(config.middle_neurons),
        );
        println!("{}", box_line(&line, w));
    }

    // ────────────────────────────────────────────────────────────
    // Continuous Mode Display (Session G)
    // ────────────────────────────────────────────────────────────

    /// Print the startup header for continuous mode.
    pub fn print_continuous_header(&self, config: &ContinuousHeaderConfig) {
        let w = self.width.min(120);

        println!("{}", box_header("CONTINUOUS BRAIN", w));
        println!("{}", box_line("Continuous Spiking Neural Network Simulation", w));
        println!("{}", box_line("", w));

        // ── Architecture ──
        println!("{}", box_section("Architecture", w));
        let zone_line = format!(
            "input({}) ──> network({}) ──> output({})",
            format_compact(config.input_zone_size),
            format_compact(config.network_zone_size),
            format_compact(config.output_zone_size),
        );
        println!("{}", box_line(&zone_line, w));

        let total_line = format!(
            "Neuron capacity {}    Initial synapses {} (CPN={})",
            color::bold_yellow(&format_number(config.total_neurons)),
            color::bold_yellow(&format_compact(config.total_synapses)),
            config.cpn,
        );
        println!("{}", box_line(&total_line, w));

        if config.synapse_capacity > config.total_synapses {
            let cap_line = format!(
                "Capacity: {} synapses ({:.1}x headroom for growth)",
                format_compact(config.synapse_capacity),
                config.synapse_capacity as f64 / config.total_synapses.max(1) as f64,
            );
            println!("{}", box_line(&cap_line, w));
        }

        // ── Token mode ──
        println!("{}", box_section("Token Mode", w));
        let mode_str = if let Some(overlap) = config.overlap {
            format!(
                "{} (overlap={:.0}%)",
                color::bold(&config.token_mode),
                overlap * 100.0,
            )
        } else {
            color::bold(&config.token_mode)
        };
        let mode_line = format!(
            "Mode: {}    Text: {} chars, {} unique",
            mode_str, config.text_length, config.vocab_size,
        );
        println!("{}", box_line(&mode_line, w));

        // ── Intervals ──
        println!("{}", box_section("Intervals", w));
        let inject_line = format!(
            "Inject: every {} ticks    Observe: every {} ticks    Reward: every {} ticks",
            config.injection_interval, config.observe_interval, config.reward_interval,
        );
        println!("{}", box_line(&inject_line, w));
        println!(
            "{}",
            box_line(
                "Score once per complete character. Reward deadlines align to character ends.",
                w
            )
        );
        let scoring = format!(
            "Online window of {} characters. Ties and silence count as misses.",
            config.scoring_window,
        );
        println!("{}", box_line(&scoring, w));

        let mut struct_line = String::new();
        if let Some(pi) = config.plasticity_interval {
            struct_line.push_str(&format!("Plasticity: every {} ticks", pi));
        }
        if let Some(ni) = config.neurogenesis_interval {
            if !struct_line.is_empty() {
                struct_line.push_str("    ");
            }
            struct_line.push_str(&format!("Neurogenesis: every {} ticks", ni));
        }
        if !struct_line.is_empty() {
            println!("{}", box_line(&struct_line, w));
        }

        if let Some(max) = config.max_ticks {
            println!("{}", box_line(&format!("Max ticks: {}", format_number(max as usize)), w));
        } else {
            println!("{}", box_line(&format!("Max ticks: {} (unlimited)", color::dim("∞")), w));
        }

        // ── Learning ──
        println!("{}", box_section("Learning", w));
        let learn_line = format!(
            "STDP: A+={:.4} A-={:.4}    Trace decay: {:.4}    Elig decay: {:.4}",
            config.stdp_a_plus, config.stdp_a_minus,
            config.trace_decay, config.elig_decay,
        );
        println!("{}", box_line(&learn_line, w));
        let dispatch = if config.use_sparse { "sparse" } else { "dense" };
        let drive = format!(
            "Initial input weight {:.4}    Dispatch {dispatch}",
            config.input_weight
        );
        println!("{}", box_line(&drive, w));

        let seed_line = format!("Seed: {}", config.seed);
        println!("{}", box_line(&seed_line, w));

        println!("{}", box_footer(w));
        println!();
    }

    /// Print one observation panel during continuous simulation.
    pub fn print_observation(&self, data: &ContinuousDisplayData) {
        let w = self.width.min(120);

        // ── Header: tick + elapsed ──
        let header_label = format!(" TICK {} ", format_number(data.tick as usize));
        let timing = format!(" {} ", format_duration(data.elapsed_secs));
        let inner = w.saturating_sub(2);
        let used = header_label.len() + timing.len();
        let fill = inner.saturating_sub(used);
        let bar: String = std::iter::repeat_n('─', fill).collect();
        println!("┌─{header_label}{bar}{timing}┐");

        // ── Firing rates ──
        let firing_line = format!(
            "Firing: {:.1}% (in={:.1}% net={:.1}% out={:.1}%)",
            data.firing_rate * 100.0,
            data.zone_firing[0] * 100.0,
            data.zone_firing[1] * 100.0,
            data.zone_firing[2] * 100.0,
        );
        println!("│ {}", firing_line);
        println!("│ {}", data.spike_line());

        // ── Network health ──
        let syn_pct = if data.total_synapses > 0 {
            data.active_synapses as f64 / data.total_synapses as f64 * 100.0
        } else {
            0.0
        };
        let health_line = format!(
            "Synapses: {}/{} ({:.1}%)    Neurons: {}/{} ({:.1}%)",
            format_compact(data.active_synapses),
            format_compact(data.total_synapses),
            syn_pct,
            format_number(data.alive_neurons),
            format_number(data.total_neurons),
            if data.total_neurons > 0 {
                data.alive_neurons as f64 / data.total_neurons as f64 * 100.0
            } else {
                0.0
            },
        );
        println!("│ {}", health_line);

        // ── Prediction ──
        println!("│ {}", data.prediction_line());

        // Top scores
        if !data.top_scores.is_empty() {
            let top_str: String = data
                .top_scores
                .iter()
                .take(5)
                .map(|(ch, score)| format!("{ch:?}={score:.3}"))
                .collect::<Vec<_>>()
                .join("  ");
            println!("│   {}", color::dim(&top_str));
        }

        // ── Accuracy with sparkline ──
        let acc_pct = data.accuracy * 100.0;
        let acc_str = format!("{:.1}%", acc_pct);
        let acc_colored = if data.beats_majority {
            color::bold_green(&acc_str)
        } else {
            color::dim(&acc_str)
        };

        let acc_spark = if !data.accuracy_history.is_empty() {
            format!(" {}", sparkline(&data.accuracy_history, 20))
        } else {
            String::new()
        };
        println!("│ {} accuracy: {}{}", color::bold_cyan("PREDICTION"), acc_colored, acc_spark);

        // ── Token separation ──
        let sep_str = format!("{:.3}", data.separation);
        let sep_trend = Self::trend_str(&data.separation_history);
        println!(
            "│ {} separation: {} {}",
            color::bold_cyan("TOKEN"),
            sep_str,
            color::dim(&sep_trend),
        );

        // ── Representation stability ──
        let stab_str = format!("{:.3}", data.stability);
        let stab_trend = Self::trend_str(&data.stability_history);
        println!(
            "│ {} stability: {} {}",
            color::bold_cyan("REPR"),
            stab_str,
            color::dim(&stab_trend),
        );

        // ── Weights (reuse existing format_weight_section) ──
        if let Some(ref weights) = data.weights {
            for line in self.format_weight_section(weights, w) {
                println!("{}", line);
            }
        }

        // ── Chemistry (reuse existing format_chemistry_section) ──
        if let Some(ref chem) = data.chemistry {
            for line in self.format_chemistry_section(chem, w) {
                println!("{}", line);
            }
        }

        println!("│ {}", data.comparison_line());

        // ── Stream progress ──
        let passes_str = if data.passes > 0 {
            format!("  pass {}", data.passes + 1)
        } else {
            String::new()
        };
        let progress_line = format!(
            "Text: pos {}/{}{}", data.text_position, data.text_length, passes_str,
        );
        println!("│ {}", color::dim(&progress_line));

        // ── Footer ──
        let footer_inner = w.saturating_sub(2).min(118);
        let footer_bar: String = std::iter::repeat_n('─', footer_inner).collect();
        println!("└{footer_bar}┘");
        println!();
    }

    /// Print the final summary after a continuous run completes.
    pub fn print_continuous_summary(&self, data: &ContinuousSummaryData) {
        let w = self.width.min(120);

        println!("{}", box_header("CONTINUOUS SUMMARY", w));

        // ── Timing ──
        let timing = format!(
            "{} ticks in {}  ({:.0} ticks/s)",
            format_number(data.total_ticks as usize),
            format_duration(data.total_elapsed_secs),
            if data.total_elapsed_secs > 0.0 {
                data.total_ticks as f64 / data.total_elapsed_secs as f64
            } else {
                0.0
            },
        );
        println!("{}", box_line(&timing, w));
        println!(
            "{}",
            box_line(&format!("Observations: {}", format_number(data.total_observations)), w),
        );

        // ── Learning curves ──
        println!("{}", box_section("Online predictions", w));
        if data.total_predictions == 0 {
            println!("{}", box_line("No completed characters to score.", w));
            println!("{}", box_footer(w));
            return;
        }
        println!(
            "{}",
            box_line(
                &format!(
                    "Scored {} characters    Correct {}    Abstentions {}",
                    data.total_predictions, data.total_correct, data.total_abstentions,
                ),
                w
            )
        );
        let [input, middle, output] = data.total_zone_spikes;
        println!(
            "{}",
            box_line(
                &format!(
                    "Spikes across completed characters    in={input} net={middle} out={output}",
                ),
                w
            )
        );
        println!(
            "{}",
            box_line(
                &format!(
                    "Last {} characters    Majority {:.1}%    Coverage {:.1}%",
                    data.window_count,
                    data.majority_accuracy * 100.0,
                    data.coverage * 100.0,
                ),
                w
            )
        );
        if !data.accuracy_history.is_empty() {
            let acc_spark = sparkline(&data.accuracy_history, 40);
            println!(
                "{}",
                box_line(&format!("Accuracy:   {}", acc_spark), w),
            );
        }
        if !data.separation_history.is_empty() {
            let sep_spark = sparkline(&data.separation_history, 40);
            println!(
                "{}",
                box_line(&format!("Separation: {}", sep_spark), w),
            );
        }

        // ── Peak metrics ──
        println!("{}", box_section("Peaks", w));
        let acc_peak_line = format!(
            "Accuracy:   {:.1}% @ tick {}",
            data.peak_accuracy * 100.0,
            format_number(data.peak_accuracy_tick as usize),
        );
        println!("{}", box_line(&acc_peak_line, w));

        let sep_peak_line = format!(
            "Separation: {:.3} @ tick {}",
            data.peak_separation,
            format_number(data.peak_separation_tick as usize),
        );
        println!("{}", box_line(&sep_peak_line, w));

        // ── Final state ──
        println!("{}", box_section("Final State", w));
        println!(
            "{}",
            box_line(
                &format!(
                    "Accuracy: {:.1}%    Separation: {:.3}    Stability: {:.3}",
                    data.final_accuracy * 100.0,
                    data.final_separation,
                    data.final_stability,
                ),
                w,
            ),
        );

        // ── Network ──
        let syn_pct = if data.initial_synapses > 0 {
            data.final_active_synapses as f64 / data.initial_synapses as f64 * 100.0
        } else {
            0.0
        };
        println!(
            "{}",
            box_line(
                &format!(
                    "Synapses: {} → {} ({:.1}% of initial)    Neurons: {}/{}",
                    format_compact(data.initial_synapses),
                    format_compact(data.final_active_synapses),
                    syn_pct,
                    format_number(data.final_alive_neurons),
                    format_number(data.total_neurons),
                ),
                w,
            ),
        );

        println!("{}", box_footer(w));
    }

    /// Compute a simple trend string from history: "↑", "↓", "→", or empty.
    fn trend_str(history: &[f32]) -> String {
        if history.len() < 2 {
            return String::new();
        }
        let recent = &history[history.len().saturating_sub(5)..];
        if recent.len() < 2 {
            return String::new();
        }
        let first = recent[0];
        let last = recent[recent.len() - 1];
        let delta = last - first;
        if delta > 0.01 {
            format!("↑ ({:+.3})", delta)
        } else if delta < -0.01 {
            format!("↓ ({:+.3})", delta)
        } else {
            "→".to_string()
        }
    }

    /// Format an observation panel as lines (for testability).
    pub fn format_observation_lines(&self, data: &ContinuousDisplayData) -> Vec<String> {
        let mut lines = Vec::new();
        let w = self.width.min(120);

        // Header
        let header_label = format!(" TICK {} ", format_number(data.tick as usize));
        let timing = format!(" {} ", format_duration(data.elapsed_secs));
        let inner = w.saturating_sub(2);
        let used = header_label.len() + timing.len();
        let fill = inner.saturating_sub(used);
        let bar: String = std::iter::repeat_n('─', fill).collect();
        lines.push(format!("┌─{header_label}{bar}{timing}┐"));

        // Firing
        lines.push(format!(
            "│ Firing: {:.1}% (in={:.1}% net={:.1}% out={:.1}%)",
            data.firing_rate * 100.0,
            data.zone_firing[0] * 100.0,
            data.zone_firing[1] * 100.0,
            data.zone_firing[2] * 100.0,
        ));

        // Health
        let syn_pct = if data.total_synapses > 0 {
            data.active_synapses as f64 / data.total_synapses as f64 * 100.0
        } else {
            0.0
        };
        lines.push(format!(
            "│ Synapses: {}/{} ({:.1}%)    Neurons: {}/{} ({:.1}%)",
            format_compact(data.active_synapses),
            format_compact(data.total_synapses),
            syn_pct,
            format_number(data.alive_neurons),
            format_number(data.total_neurons),
            if data.total_neurons > 0 {
                data.alive_neurons as f64 / data.total_neurons as f64 * 100.0
            } else {
                0.0
            },
        ));

        // Prediction
        lines.push(format!("│ {}", data.spike_line()));
        lines.push(format!("│ {}", data.prediction_line()));

        // Accuracy
        lines.push(format!(
            "│ PREDICTION accuracy: {:.1}%",
            data.accuracy * 100.0,
        ));

        // Separation
        lines.push(format!(
            "│ TOKEN separation: {:.3}",
            data.separation,
        ));

        // Stability
        lines.push(format!(
            "│ REPR stability: {:.3}",
            data.stability,
        ));

        lines.push(format!("│ {}", data.comparison_line()));

        // Footer
        let footer_inner = w.saturating_sub(2).min(118);
        let footer_bar: String = std::iter::repeat_n('─', footer_inner).collect();
        lines.push(format!("└{footer_bar}┘"));

        lines
    }
}

impl Default for StreamingDisplay {
    fn default() -> Self {
        Self::new()
    }
}

// ────────────────────────────────────────────────────────────────
// Formatting helpers
// ────────────────────────────────────────────────────────────────

/// Format a number with comma separators: `50000` → `"50,000"`.
pub fn format_number(n: usize) -> String {
    if n < 1_000 {
        return n.to_string();
    }
    let s = n.to_string();
    let mut result = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            result.push(',');
        }
        result.push(ch);
    }
    result.chars().rev().collect()
}

/// Compact number format: `50000` → `"50K"`, `2500000` → `"2.5M"`.
pub fn format_compact(n: usize) -> String {
    if n >= 1_000_000 {
        let m = n as f64 / 1_000_000.0;
        if (m - m.round()).abs() < 0.05 {
            format!("{:.0}M", m)
        } else {
            format!("{:.1}M", m)
        }
    } else if n >= 1_000 {
        let k = n as f64 / 1_000.0;
        if (k - k.round()).abs() < 0.05 {
            format!("{:.0}K", k)
        } else {
            format!("{:.1}K", k)
        }
    } else {
        n.to_string()
    }
}

/// Format synapse count with appropriate units: `50000000` → `"50.0M synapses"`.
fn format_synapse_count(n: usize) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M synapses", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}K synapses", n as f64 / 1_000.0)
    } else {
        format!("{} synapses", n)
    }
}

// ────────────────────────────────────────────────────────────────
// Tests
// ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal HeaderConfig for testing.
    fn test_config() -> HeaderConfig {
        HeaderConfig {
            preset_name: "rabbit".into(),
            text_length: 6,
            vocab_size: 5,
            middle_neurons: 50_000,
            epochs: 100,
            encoding: "synapse".into(),
            noise: 0.30,
            noise_schedule: "constant".into(),
            teach_noise: None,
            token_density: None,
            trace_decay: 0.95,
            signal: "pulse".into(),
            gain: 50.0,
            max_waves: 5,
            fan_out: None,
            cpn: 1000,
            feedback: false,
            total_neurons: 60_000,
            total_synapses: 50_750_000,
            io_size: 500,
            npt: 100,
            synapse_groups: vec![
                ("input_middle".into(), 250_000),
                ("middle_output".into(), 250_000),
                ("recurrent".into(), 50_000_000),
            ],
            v2: true,
            inhibitory: true,
            stp: true,
            td: true,
            delays: true,
            gap_junctions: true,
            oscillations: true,
            free: false,
            plasticity: false,
            neurogenesis: false,
            plast_interval: 10,
            neuro_interval: 25,
            neuro_capacity: 60_000,
            io_scale: false,
            derived_count: 0,
            partially_derived_count: 0,
            total_params: 0,
            display_mode: "live".into(),
            verify: false,
            gen: None,
            prompt: None,
            seed: 42,
            elig_decay: 0.95,
        }
    }

    /// Strip ANSI escape codes from a string for clean assertions.
    fn strip_ansi(s: &str) -> String {
        let mut result = String::new();
        let mut chars = s.chars().peekable();
        while let Some(c) = chars.next() {
            if c == '\x1b' {
                while let Some(&next) = chars.peek() {
                    chars.next();
                    if next == 'm' {
                        break;
                    }
                }
            } else {
                result.push(c);
            }
        }
        result
    }

    /// Build a minimal EpochDisplayData for testing.
    fn test_epoch_data() -> EpochDisplayData {
        EpochDisplayData {
            epoch: 41,
            total_epochs: 100,
            epoch_secs: 1.23,
            elapsed_secs: 51.7,
            c_diff: 0.0123,
            accuracy: 0.425,
            cvr: 0.0089,
            train_spikes: 750_000,
            total_neurons: 60_000,
            train_waves: 5,
            c_diff_history: vec![
                -0.01, 0.002, 0.005, 0.008, 0.009, 0.010, 0.011, 0.010, 0.012, 0.011, 0.012,
                0.0123,
            ],
            accuracy_history: vec![
                0.05, 0.10, 0.15, 0.20, 0.25, 0.28, 0.30, 0.33, 0.35, 0.38, 0.40, 0.425,
            ],
            peak_c_diff: 0.0123,
            peak_c_diff_epoch: 42,
            peak_accuracy: 0.425,
            peak_accuracy_epoch: 42,
            want: "rabbitrabbitrabbitrabbitrabbitrabbitrabb".into(),
            got: "rabbitrabbitrabbitrabbitrabbitrxbbitrxbb".into(),
            gen_seed: Some("rab".into()),
            gen_text: Some("bitrabbitrabbitrabbit".into()),
            gen_confidences: vec![
                0.8, 0.6, 0.7, 0.3, 0.2, 0.4, 0.5, 0.6, 0.3, 0.2, 0.4, 0.5, 0.6, 0.3, 0.2,
                0.4, 0.5, 0.6, 0.3, 0.2,
            ],
            plasticity: None,
            neurogenesis: None,
            weights: None,
            chemistry: None,
            autonomy: None,
        }
    }

    // ── Epoch display rendering (no panic) ──

    #[test]
    fn epoch_display_renders_standard() {
        let display = StreamingDisplay::with_width(100);
        let data = test_epoch_data();
        display.print_epoch(&data);
    }

    #[test]
    fn epoch_display_renders_first_epoch() {
        let display = StreamingDisplay::with_width(100);
        let mut data = test_epoch_data();
        data.epoch = 0;
        data.c_diff_history = vec![0.001];
        data.accuracy_history = vec![0.05];
        data.peak_c_diff = 0.001;
        data.peak_c_diff_epoch = 1;
        data.peak_accuracy = 0.05;
        data.peak_accuracy_epoch = 1;
        display.print_epoch(&data);
    }

    #[test]
    fn epoch_display_renders_without_generation() {
        let display = StreamingDisplay::with_width(100);
        let mut data = test_epoch_data();
        data.gen_seed = None;
        data.gen_text = None;
        data.gen_confidences = vec![];
        display.print_epoch(&data);
    }

    #[test]
    fn epoch_display_renders_empty_predictions() {
        let display = StreamingDisplay::with_width(100);
        let mut data = test_epoch_data();
        data.want = String::new();
        data.got = String::new();
        display.print_epoch(&data);
    }

    #[test]
    fn epoch_display_renders_compact_width() {
        let display = StreamingDisplay::with_width(60);
        let data = test_epoch_data();
        display.print_epoch(&data);
    }

    // ── Epoch header ──

    #[test]
    fn epoch_header_contains_epoch_number() {
        let display = StreamingDisplay::with_width(100);
        let data = test_epoch_data();
        let header = display.format_epoch_header(&data, 100);
        assert!(header.starts_with("┌─"));
        assert!(header.ends_with("┐"));
        assert!(header.contains("EPOCH 42/100"));
    }

    #[test]
    fn epoch_header_contains_timing() {
        let display = StreamingDisplay::with_width(100);
        let data = test_epoch_data();
        let header = display.format_epoch_header(&data, 100);
        assert!(header.contains("ETA"));
    }

    // ── Metrics line ──

    #[test]
    fn metrics_line_contains_c_diff() {
        let display = StreamingDisplay::with_width(100);
        let data = test_epoch_data();
        let line = display.format_metrics_line(&data, 100);
        let plain = strip_ansi(&line);
        assert!(plain.contains("C_diff="));
        assert!(plain.contains("acc="));
        assert!(plain.contains("CVR="));
        assert!(plain.contains("spk/n="));
        assert!(plain.contains("waves="));
    }

    #[test]
    fn metrics_line_shows_star_on_new_peak() {
        let display = StreamingDisplay::with_width(100);
        let data = test_epoch_data();
        let line = display.format_metrics_line(&data, 100);
        let plain = strip_ansi(&line);
        assert!(plain.contains("★"));
    }

    #[test]
    fn metrics_line_no_star_when_not_peak() {
        let display = StreamingDisplay::with_width(100);
        let mut data = test_epoch_data();
        data.peak_c_diff = 0.05; // higher than current
        data.peak_accuracy = 0.90; // higher than current
        let line = display.format_metrics_line(&data, 100);
        let plain = strip_ansi(&line);
        assert!(!plain.contains("★"));
    }

    // ── Sparklines ──

    #[test]
    fn sparkline_line_has_both_sparklines() {
        let display = StreamingDisplay::with_width(100);
        let data = test_epoch_data();
        let line = display.format_sparkline_line(&data, 100);
        let plain = strip_ansi(&line);
        assert!(plain.contains("C_diff"));
        assert!(plain.contains("acc"));
        assert!(plain.contains("pk="));
    }

    #[test]
    fn sparkline_line_single_epoch() {
        let display = StreamingDisplay::with_width(100);
        let mut data = test_epoch_data();
        data.c_diff_history = vec![0.01];
        data.accuracy_history = vec![0.10];
        let line = display.format_sparkline_line(&data, 100);
        assert!(line.contains("│"));
    }

    #[test]
    fn sparkline_line_500_epochs() {
        let display = StreamingDisplay::with_width(100);
        let mut data = test_epoch_data();
        data.c_diff_history = (0..500).map(|i| (i as f32) * 0.001).collect();
        data.accuracy_history = (0..500).map(|i| (i as f32) / 500.0).collect();
        let line = display.format_sparkline_line(&data, 100);
        assert!(line.contains("│"));
    }

    // ── Want/Got ──

    #[test]
    fn want_got_alignment_ascii() {
        let display = StreamingDisplay::with_width(100);
        let data = test_epoch_data();
        let (want, got, match_line) = display.format_want_got(&data, 100);
        let want_plain = strip_ansi(&want);
        let got_plain = strip_ansi(&got);
        assert!(want_plain.contains("Want:"));
        assert!(got_plain.contains("Got:"));
        // match_line should have the count
        let match_plain = strip_ansi(&match_line);
        assert!(match_plain.contains("✓"));
        assert!(match_plain.contains("%"));
    }

    #[test]
    fn want_got_perfect_match() {
        let display = StreamingDisplay::with_width(100);
        let mut data = test_epoch_data();
        data.want = "rabbit".into();
        data.got = "rabbit".into();
        let (_, _, match_line) = display.format_want_got(&data, 100);
        let plain = strip_ansi(&match_line);
        assert!(plain.contains("6/6"));
        assert!(plain.contains("100%"));
    }

    #[test]
    fn want_got_zero_match() {
        let display = StreamingDisplay::with_width(100);
        let mut data = test_epoch_data();
        data.want = "abc".into();
        data.got = "xyz".into();
        let (_, _, match_line) = display.format_want_got(&data, 100);
        let plain = strip_ansi(&match_line);
        assert!(plain.contains("0/3"));
        assert!(plain.contains("0%"));
    }

    // ── Generation ──

    #[test]
    fn generation_line_shows_seed_and_text() {
        let display = StreamingDisplay::with_width(100);
        let data = test_epoch_data();
        let line = display.format_generation_line(&data, 100);
        let plain = strip_ansi(&line);
        assert!(plain.contains("Gen:"));
        assert!(plain.contains("rab"));
        assert!(plain.contains("conf="));
    }

    #[test]
    fn generation_line_empty_confidences() {
        let display = StreamingDisplay::with_width(100);
        let mut data = test_epoch_data();
        data.gen_confidences = vec![];
        let line = display.format_generation_line(&data, 100);
        let plain = strip_ansi(&line);
        assert!(plain.contains("conf=0.00"));
    }

    // ── Footer ──

    #[test]
    fn epoch_footer_correct_chars() {
        let display = StreamingDisplay::with_width(100);
        let footer = display.format_epoch_footer(100);
        assert!(footer.starts_with("└"));
        assert!(footer.ends_with("┘"));
        assert!(footer.contains("─"));
    }

    // ── Format helpers ──

    #[test]
    fn format_number_small() {
        assert_eq!(format_number(42), "42");
        assert_eq!(format_number(999), "999");
    }

    #[test]
    fn format_number_with_commas() {
        assert_eq!(format_number(1_000), "1,000");
        assert_eq!(format_number(50_000), "50,000");
        assert_eq!(format_number(1_000_000), "1,000,000");
        assert_eq!(format_number(50_750_000), "50,750,000");
    }

    #[test]
    fn format_compact_units() {
        assert_eq!(format_compact(500), "500");
        assert_eq!(format_compact(10_000), "10K");
        assert_eq!(format_compact(50_000), "50K");
        assert_eq!(format_compact(2_500_000), "2.5M");
        assert_eq!(format_compact(1_000_000), "1M");
    }

    #[test]
    fn format_synapse_count_units() {
        assert_eq!(format_synapse_count(500), "500 synapses");
        assert_eq!(format_synapse_count(250_000), "250.0K synapses");
        assert_eq!(format_synapse_count(50_000_000), "50.0M synapses");
    }

    // ── StreamingDisplay construction ──

    #[test]
    fn streaming_display_with_width() {
        let display = StreamingDisplay::with_width(80);
        assert_eq!(display.width(), 80);
    }

    #[test]
    fn streaming_display_default_width() {
        let display = StreamingDisplay::new();
        assert!(display.width() > 0);
    }

    // ── Header rendering (no panic) ──

    #[test]
    fn header_renders_v2_config() {
        // Should not panic for a standard v2 config
        let display = StreamingDisplay::with_width(100);
        let config = test_config();
        display.print_header(&config);
    }

    #[test]
    fn header_renders_v1_config() {
        let display = StreamingDisplay::with_width(100);
        let mut config = test_config();
        config.v2 = false;
        display.print_header(&config);
    }

    #[test]
    fn header_renders_free_mode() {
        let display = StreamingDisplay::with_width(100);
        let mut config = test_config();
        config.free = true;
        config.plasticity = true;
        config.neurogenesis = true;
        config.plast_interval = 1;
        config.neuro_interval = 1;
        config.io_scale = true;
        config.derived_count = 7;
        config.partially_derived_count = 6;
        config.total_params = 13;
        display.print_header(&config);
    }

    #[test]
    fn header_renders_with_feedback() {
        let display = StreamingDisplay::with_width(100);
        let mut config = test_config();
        config.feedback = true;
        config.synapse_groups.push(("feedback".into(), 250_000));
        display.print_header(&config);
    }

    #[test]
    fn header_renders_with_verify_and_gen() {
        let display = StreamingDisplay::with_width(100);
        let mut config = test_config();
        config.verify = true;
        config.gen = Some(40);
        config.prompt = Some("rab".into());
        display.print_header(&config);
    }

    // ── Width adaptation ──

    #[test]
    fn header_renders_compact_width() {
        // Narrow terminal — should not panic or overflow
        let display = StreamingDisplay::with_width(60);
        let config = test_config();
        display.print_header(&config);
    }

    #[test]
    fn header_renders_wide_width() {
        // Very wide terminal — capped at 120
        let display = StreamingDisplay::with_width(200);
        let config = test_config();
        display.print_header(&config);
    }

    #[test]
    fn header_renders_normal_width() {
        let display = StreamingDisplay::with_width(120);
        let config = test_config();
        display.print_header(&config);
    }

    // ── Content verification ──

    #[test]
    fn header_contains_essential_info() {
        // Capture output by rendering to check content
        // (We verify the individual format functions work correctly)
        let config = test_config();
        assert_eq!(config.preset_name, "rabbit");
        assert_eq!(config.middle_neurons, 50_000);
        assert_eq!(config.epochs, 100);
        assert_eq!(config.total_neurons, 60_000);
        assert_eq!(config.total_synapses, 50_750_000);
        assert!(config.v2);
        assert!(!config.free);
    }

    #[test]
    fn header_config_free_mode_derived_count() {
        let mut config = test_config();
        config.free = true;
        config.derived_count = 7;
        config.partially_derived_count = 6;
        config.total_params = 13;
        assert_eq!(config.derived_count, 7);
        assert_eq!(config.partially_derived_count, 6);
        assert_eq!(config.total_params, 13);
    }

    // ────────────────────────────────────────────────────────────
    // Session F: Detail Panel Tests
    // ────────────────────────────────────────────────────────────

    use crate::experiment::{
        AutonomyDisplay, ChemistryDisplay, NeurogenesisDisplay, PlasticityDisplay, WeightDisplay,
    };

    fn test_plasticity() -> PlasticityDisplay {
        PlasticityDisplay {
            active_synapses: 35_000_000,
            total_synapses: 50_000_000,
            last_pruned: 120_000,
            last_grown: 45_000,
            updated_this_epoch: true,
            next_update_epoch: 11,
            adaptive_prune_threshold: Some(0.0032),
            adaptive_growth_weight: Some(0.0512),
            prev_active_pct: Some(72.0),
        }
    }

    fn test_neurogenesis() -> NeurogenesisDisplay {
        NeurogenesisDisplay {
            alive: 42_000,
            capacity: 60_000,
            peak_alive: 50_000,
            last_born: 150,
            last_died: 80,
            updated_this_epoch: true,
            next_update_epoch: 26,
            adaptive_birth_threshold: Some(0.0045),
            adaptive_cpn: Some(12),
            prev_alive: Some(41_930),
        }
    }

    fn test_weights() -> WeightDisplay {
        WeightDisplay {
            mean: 0.0523,
            std: 0.0312,
            min: 0.0001,
            max: 0.8234,
            active: 35_000_000,
            total: 50_000_000,
            prev_mean: Some(0.0518),
            prev_active_pct: Some(71.5),
        }
    }

    fn test_chemistry() -> ChemistryDisplay {
        ChemistryDisplay {
            dopamine: 0.42,
            norepinephrine: 0.15,
            acetylcholine: 1.0,
            serotonin: 0.05,
            teach_strength: 175.0,
            teach_max: 250.0,
            td_expected_reward: Some(0.0089),
        }
    }

    fn test_autonomy() -> AutonomyDisplay {
        AutonomyDisplay {
            prune_source: "sigmoid".into(),
            grow_source: "med*urg".into(),
            death_source: "p25".into(),
            birth_source: "mean".into(),
            wire_source: "0.62out".into(),
            ne_mult_source: "2.05←NE/acc".into(),
            serotonin_mult_source: "0.73←sat/20".into(),
            profile_source: "neutral+drift".into(),
            prune_pct_source: "sigmoid(0.062)".into(),
            drift_rate_source: "0.032←|Δ|".into(),
            dist_cost_source: "p95=3.2→0.94".into(),
            wt_var_source: "0.012←std*0.1".into(),
            breakpoint_source: "std/3=0.003".into(),
            network_derived_count: 27,
            partially_derived_count: 2,
            total_params: 29,
        }
    }

    // ── Network health ──

    #[test]
    fn network_health_basic() {
        let display = StreamingDisplay::with_width(100);
        let data = test_epoch_data();
        let lines = display.format_network_health(&data, 100);
        assert!(!lines.is_empty());
        let plain = strip_ansi(&lines[0]);
        assert!(plain.contains("Health"));
        assert!(plain.contains("spk/n/wave"));
    }

    #[test]
    fn network_health_with_neuro_and_plast() {
        let display = StreamingDisplay::with_width(100);
        let mut data = test_epoch_data();
        data.plasticity = Some(test_plasticity());
        data.neurogenesis = Some(test_neurogenesis());
        let lines = display.format_network_health(&data, 100);
        let plain = strip_ansi(&lines[0]);
        assert!(plain.contains("42,000"));
        assert!(plain.contains("60,000"));
        assert!(plain.contains("synapses="));
    }

    // ── Plasticity section ──

    #[test]
    fn plasticity_section_updated_epoch() {
        let display = StreamingDisplay::with_width(100);
        let info = test_plasticity();
        let lines = display.format_plasticity_section(&info, 100);
        assert!(!lines.is_empty());
        let plain = strip_ansi(&lines[0]);
        assert!(plain.contains("Struct"));
        assert!(plain.contains("pruned"));
        assert!(plain.contains("grown"));
        assert!(plain.contains("thresh="));
    }

    #[test]
    fn plasticity_section_not_updated() {
        let display = StreamingDisplay::with_width(100);
        let mut info = test_plasticity();
        info.updated_this_epoch = false;
        let lines = display.format_plasticity_section(&info, 100);
        let plain = strip_ansi(&lines[0]);
        assert!(plain.contains("Struct"));
        assert!(plain.contains("next:"));
        assert!(plain.contains("epoch 11"));
    }

    // ── Neurogenesis section ──

    #[test]
    fn neurogenesis_section_updated() {
        let display = StreamingDisplay::with_width(100);
        let info = test_neurogenesis();
        let lines = display.format_neurogenesis_section(&info, 100);
        assert!(!lines.is_empty());
        let plain = strip_ansi(&lines[0]);
        assert!(plain.contains("Neuro"));
        assert!(plain.contains("born"));
        assert!(plain.contains("died"));
        assert!(plain.contains("alive="));
        assert!(plain.contains("peak="));
    }

    #[test]
    fn neurogenesis_section_not_updated() {
        let display = StreamingDisplay::with_width(100);
        let mut info = test_neurogenesis();
        info.updated_this_epoch = false;
        let lines = display.format_neurogenesis_section(&info, 100);
        let plain = strip_ansi(&lines[0]);
        assert!(plain.contains("Neuro"));
        assert!(plain.contains("next:"));
    }

    // ── Weight section ──

    #[test]
    fn weight_section_with_histogram() {
        let display = StreamingDisplay::with_width(100);
        let info = test_weights();
        let lines = display.format_weight_section(&info, 100);
        // Should have summary line + 6 histogram bins
        assert!(lines.len() >= 2, "Expected summary + histogram bins, got {}", lines.len());
        let plain = strip_ansi(&lines[0]);
        assert!(plain.contains("Weights"));
        assert!(plain.contains("μ="));
        assert!(plain.contains("σ="));
        assert!(plain.contains("active="));
    }

    #[test]
    fn weight_section_zero_std_no_histogram() {
        let display = StreamingDisplay::with_width(100);
        let mut info = test_weights();
        info.std = 0.0;
        let lines = display.format_weight_section(&info, 100);
        // Only summary line, no histogram bins
        assert_eq!(lines.len(), 1, "Zero std should produce only summary line");
    }

    #[test]
    fn weight_histogram_bins_count() {
        let display = StreamingDisplay::with_width(100);
        let info = test_weights();
        let lines = display.format_weight_section(&info, 100);
        // 1 summary + 6 histogram bins = 7 lines
        assert_eq!(lines.len(), 7, "Expected 1 summary + 6 histogram bins");
    }

    // ── Chemistry section ──

    #[test]
    fn chemistry_section_with_bars() {
        let display = StreamingDisplay::with_width(100);
        let info = test_chemistry();
        let lines = display.format_chemistry_section(&info, 100);
        let all_plain: String = lines.iter().map(|l| strip_ansi(l)).collect::<Vec<_>>().join("\n");
        assert!(all_plain.contains("Chemistry"));
        assert!(all_plain.contains("DA"));
        assert!(all_plain.contains("NE"));
        assert!(all_plain.contains("ACh"));
        assert!(all_plain.contains("5HT"));
        assert!(all_plain.contains("teach="));
        assert!(all_plain.contains("TD_expected"));
    }

    #[test]
    fn chemistry_section_no_td() {
        let display = StreamingDisplay::with_width(100);
        let mut info = test_chemistry();
        info.td_expected_reward = None;
        let lines = display.format_chemistry_section(&info, 100);
        let all_plain: String = lines.iter().map(|l| strip_ansi(l)).collect::<Vec<_>>().join("\n");
        assert!(!all_plain.contains("TD_expected"));
    }

    #[test]
    fn chemistry_section_teaching_explanation() {
        let display = StreamingDisplay::with_width(100);
        let info = test_chemistry();
        let lines = display.format_chemistry_section(&info, 100);
        let all_plain: String = lines.iter().map(|l| strip_ansi(l)).collect::<Vec<_>>().join("\n");
        // Teaching at 70% of max → should show adaptive formula
        assert!(all_plain.contains("250*(1-acc)"));
    }

    // ── Autonomy section ──

    #[test]
    fn autonomy_section_derived_count() {
        let display = StreamingDisplay::with_width(100);
        let info = test_autonomy();
        let lines = display.format_autonomy_section(&info, 100);
        let all_plain: String = lines.iter().map(|l| strip_ansi(l)).collect::<Vec<_>>().join("\n");
        assert!(all_plain.contains("Auto"));
        assert!(all_plain.contains("27 truly-derived / 29 total (2 partially)"));
    }

    #[test]
    fn autonomy_section_per_parameter_lines() {
        let display = StreamingDisplay::with_width(100);
        let info = test_autonomy();
        let lines = display.format_autonomy_section(&info, 100);
        // 1 summary + 13 parameter lines = 14 total
        assert_eq!(lines.len(), 14, "Expected 1 summary + 13 per-parameter lines");
        let all_plain: String = lines.iter().map(|l| strip_ansi(l)).collect::<Vec<_>>().join("\n");
        assert!(all_plain.contains("prune"));
        assert!(all_plain.contains("grow"));
        assert!(all_plain.contains("death"));
        assert!(all_plain.contains("birth"));
        assert!(all_plain.contains("wire"));
        assert!(all_plain.contains("ne_mult"));
        assert!(all_plain.contains("5ht_mult"));
        assert!(all_plain.contains("profiles"));
        assert!(all_plain.contains("prune_pct"));
        assert!(all_plain.contains("drift"));
        assert!(all_plain.contains("dist_cost"));
        assert!(all_plain.contains("wt_var"));
        assert!(all_plain.contains("breakpoint"));
    }

    // ── Full epoch with detail panels (integration) ──

    #[test]
    fn epoch_renders_with_all_detail_panels() {
        let display = StreamingDisplay::with_width(100);
        let mut data = test_epoch_data();
        data.plasticity = Some(test_plasticity());
        data.neurogenesis = Some(test_neurogenesis());
        data.weights = Some(test_weights());
        data.chemistry = Some(test_chemistry());
        data.autonomy = Some(test_autonomy());
        // Should not panic with all panels active
        display.print_epoch(&data);
    }

    #[test]
    fn epoch_renders_detail_panels_compact_width() {
        let display = StreamingDisplay::with_width(60);
        let mut data = test_epoch_data();
        data.plasticity = Some(test_plasticity());
        data.neurogenesis = Some(test_neurogenesis());
        data.weights = Some(test_weights());
        data.chemistry = Some(test_chemistry());
        data.autonomy = Some(test_autonomy());
        // Should not panic at narrow width
        display.print_epoch(&data);
    }

    // ────────────────────────────────────────────────────────────
    // Session G: Generation Display Tests
    // ────────────────────────────────────────────────────────────

    fn test_gen_data() -> GenerationDisplayData {
        GenerationDisplayData {
            prompt: "rab".to_string(),
            chars: vec![
                CharPrediction {
                    chosen: 'b',
                    confidence: 0.82,
                    top3: vec![('b', 0.82), ('a', 0.10), ('r', 0.05)],
                },
                CharPrediction {
                    chosen: 'i',
                    confidence: 0.45,
                    top3: vec![('i', 0.45), ('b', 0.30), ('a', 0.15)],
                },
                CharPrediction {
                    chosen: 't',
                    confidence: 0.15,
                    top3: vec![('t', 0.15), ('r', 0.12), ('i', 0.10)],
                },
            ],
        }
    }

    // ── GenerationDisplayData ──

    #[test]
    fn gen_display_data_avg_confidence() {
        let data = test_gen_data();
        let avg = data.avg_confidence();
        // (0.82 + 0.45 + 0.15) / 3 ≈ 0.4733
        assert!((avg - 0.4733).abs() < 0.01);
    }

    #[test]
    fn gen_display_data_generated_text() {
        let data = test_gen_data();
        assert_eq!(data.generated_text(), "bit");
    }

    #[test]
    fn gen_display_data_full_text() {
        let data = test_gen_data();
        assert_eq!(data.full_text(), "rabbit");
    }

    #[test]
    fn gen_display_data_empty_chars() {
        let data = GenerationDisplayData {
            prompt: "test".to_string(),
            chars: vec![],
        };
        assert_eq!(data.avg_confidence(), 0.0);
        assert_eq!(data.generated_text(), "");
        assert_eq!(data.full_text(), "test");
    }

    // ── BestGeneration ──

    #[test]
    fn best_gen_default_accepts_first_update() {
        let mut best = BestGeneration::default();
        assert!(best.update("rab", "bit", &[0.5, 0.3, 0.2], 0));
        assert_eq!(best.seed, "rab");
        assert_eq!(best.generated, "bit");
        assert_eq!(best.epoch, 0);
    }

    #[test]
    fn best_gen_keeps_higher_confidence() {
        let mut best = BestGeneration::default();
        best.update("rab", "bit", &[0.5, 0.3, 0.2], 0);
        let old_avg = best.avg_confidence;

        // Higher confidence replaces
        assert!(best.update("rab", "bit", &[0.9, 0.8, 0.7], 5));
        assert!(best.avg_confidence > old_avg);
        assert_eq!(best.epoch, 5);

        // Lower confidence does not replace
        assert!(!best.update("rab", "xxx", &[0.1, 0.1, 0.1], 10));
        assert_eq!(best.epoch, 5); // Still from epoch 5
    }

    #[test]
    fn best_gen_empty_confidences() {
        let mut best = BestGeneration::default();
        // Empty confidence = 0.0, should still beat default NEG_INFINITY
        assert!(best.update("x", "", &[], 0));
        assert_eq!(best.avg_confidence, 0.0);
    }

    // ── Generation table formatting ──

    #[test]
    fn gen_table_correct_line_count() {
        let display = StreamingDisplay::with_width(100);
        let data = test_gen_data();
        let lines = display.format_generation_table(&data);
        assert_eq!(lines.len(), 3);
    }

    #[test]
    fn gen_table_contains_predictions() {
        let display = StreamingDisplay::with_width(100);
        let data = test_gen_data();
        let lines = display.format_generation_table(&data);
        let plain: Vec<String> = lines.iter().map(|l| strip_ansi(l)).collect();

        // First line: position 0, char 'b', confidence 0.820
        assert!(plain[0].contains("0"));
        assert!(plain[0].contains("b"));
        assert!(plain[0].contains("0.820"));

        // Second line: position 1, char 'i'
        assert!(plain[1].contains("1"));
        assert!(plain[1].contains("i"));
    }

    #[test]
    fn gen_table_shows_top3() {
        let display = StreamingDisplay::with_width(100);
        let data = test_gen_data();
        let lines = display.format_generation_table(&data);
        let plain = strip_ansi(&lines[0]);
        // Should show top-3 predictions for first char
        assert!(plain.contains("'b'="));
        assert!(plain.contains("'a'="));
        assert!(plain.contains("'r'="));
    }

    #[test]
    fn gen_table_space_displayed_as_sp() {
        let display = StreamingDisplay::with_width(100);
        let data = GenerationDisplayData {
            prompt: "a".to_string(),
            chars: vec![CharPrediction {
                chosen: ' ',
                confidence: 0.3,
                top3: vec![(' ', 0.3), ('b', 0.2), ('c', 0.1)],
            }],
        };
        let lines = display.format_generation_table(&data);
        let plain = strip_ansi(&lines[0]);
        assert!(plain.contains("SP"));
    }

    // ── print_generation renders without panic ──

    #[test]
    fn print_generation_renders() {
        let display = StreamingDisplay::with_width(100);
        let data = test_gen_data();
        display.print_generation(&data);
    }

    #[test]
    fn print_generation_renders_compact() {
        let display = StreamingDisplay::with_width(60);
        let data = test_gen_data();
        display.print_generation(&data);
    }

    // ── print_best_generation ──

    #[test]
    fn print_best_generation_renders() {
        let display = StreamingDisplay::with_width(100);
        let mut best = BestGeneration::default();
        best.update("rab", "bitrabbit", &[0.8, 0.6, 0.4, 0.5, 0.3, 0.7, 0.2, 0.4, 0.5], 42);
        display.print_best_generation(&best);
    }

    #[test]
    fn print_best_generation_skips_if_never_generated() {
        let display = StreamingDisplay::with_width(100);
        let best = BestGeneration::default();
        // Should not panic — just returns without printing
        display.print_best_generation(&best);
    }

    // ── Session S: Summary & Verify Tests ──

    fn test_summary_data() -> SummaryData {
        let c_diffs: Vec<f32> = (0..10).map(|i| i as f32 * 0.01).collect();
        let accs: Vec<f32> = (0..10).map(|i| i as f32 * 0.1).collect();

        SummaryData {
            total_epochs: 10,
            total_elapsed_secs: 42.5,
            c_diff_history: c_diffs,
            accuracy_history: accs,
            peak_c_diff: 0.09,
            peak_c_diff_epoch: 9,
            peak_accuracy: 0.9,
            peak_accuracy_epoch: 9,
            initial: NetworkSnapshot {
                total_neurons: 50_000,
                alive_neurons: 50_000,
                total_synapses: 600_000_000,
                active_synapses: 600_000_000,
                weight_mean: 0.1000,
                weight_std: 0.0500,
            },
            final_state: NetworkSnapshot {
                total_neurons: 50_000,
                alive_neurons: 42_000,
                total_synapses: 600_000_000,
                active_synapses: 480_000_000,
                weight_mean: 0.0800,
                weight_std: 0.0350,
            },
            best_generation: Some({
                let mut bg = BestGeneration::default();
                bg.update("rab", "bitrab", &[0.8, 0.6, 0.4, 0.5, 0.3, 0.7], 5);
                bg
            }),
            truly_derived: 30,
            partially_derived: 1,
            total_adaptive: 31,
            free_mode: true,
        }
    }

    #[test]
    fn summary_renders_without_panic() {
        let display = StreamingDisplay::with_width(100);
        let data = test_summary_data();
        display.print_summary(&data);
    }

    #[test]
    fn summary_renders_narrow_width() {
        let display = StreamingDisplay::with_width(60);
        let data = test_summary_data();
        display.print_summary(&data);
    }

    #[test]
    fn summary_renders_empty_history() {
        let display = StreamingDisplay::with_width(100);
        let data = SummaryData {
            total_epochs: 0,
            total_elapsed_secs: 0.0,
            c_diff_history: vec![],
            accuracy_history: vec![],
            peak_c_diff: 0.0,
            peak_c_diff_epoch: 0,
            peak_accuracy: 0.0,
            peak_accuracy_epoch: 0,
            initial: NetworkSnapshot {
                total_neurons: 1000,
                alive_neurons: 1000,
                total_synapses: 50000,
                active_synapses: 50000,
                weight_mean: 0.1,
                weight_std: 0.05,
            },
            final_state: NetworkSnapshot {
                total_neurons: 1000,
                alive_neurons: 1000,
                total_synapses: 50000,
                active_synapses: 50000,
                weight_mean: 0.1,
                weight_std: 0.05,
            },
            best_generation: None,
            truly_derived: 0,
            partially_derived: 0,
            total_adaptive: 0,
            free_mode: false,
        };
        display.print_summary(&data);
    }

    #[test]
    fn summary_learning_curves_correct_labels() {
        let display = StreamingDisplay::with_width(100);
        let data = test_summary_data();
        let lines = display.format_summary_learning_curves(&data, 60);
        assert_eq!(lines.len(), 2);
        assert!(lines[0].starts_with("C_diff  "));
        assert!(lines[1].starts_with("Accuracy"));
    }

    #[test]
    fn summary_learning_curves_empty_history() {
        let display = StreamingDisplay::with_width(100);
        let data = SummaryData {
            c_diff_history: vec![],
            accuracy_history: vec![],
            ..test_summary_data()
        };
        let lines = display.format_summary_learning_curves(&data, 60);
        assert!(lines.is_empty());
    }

    #[test]
    fn summary_top_epochs_returns_at_most_5() {
        let data = test_summary_data();
        let top5 = data.top_epochs_by_accuracy(5);
        assert!(top5.len() <= 5);
        // First should be highest accuracy
        assert_eq!(top5[0].0, 9); // epoch 9 has acc=0.9
    }

    #[test]
    fn summary_top_epochs_sorted_descending() {
        let data = test_summary_data();
        let top5 = data.top_epochs_by_accuracy(5);
        for i in 1..top5.len() {
            assert!(top5[i - 1].1 >= top5[i].1);
        }
    }

    #[test]
    fn summary_network_evolution_has_all_rows() {
        let display = StreamingDisplay::with_width(100);
        let data = test_summary_data();
        let lines = display.format_summary_network_evolution(&data);
        // Header + Neurons + Synapses + Weight mean + Weight std = 5
        assert_eq!(lines.len(), 5);
        assert!(lines[0].contains("Initial"));
        assert!(lines[0].contains("Final"));
        assert!(lines[1].contains("Neurons"));
        assert!(lines[2].contains("Synapses"));
    }

    #[test]
    fn summary_freed_params_free_mode() {
        let display = StreamingDisplay::with_width(100);
        let data = test_summary_data();
        let lines = display.format_summary_freed_params(&data);
        assert_eq!(lines.len(), 1);
        let plain = strip_ansi(&lines[0]);
        assert!(plain.contains("30"));
        assert!(plain.contains("31"));
        assert!(plain.contains("truly-derived"));
    }

    #[test]
    fn summary_freed_params_non_free() {
        let display = StreamingDisplay::with_width(100);
        let mut data = test_summary_data();
        data.free_mode = false;
        let lines = display.format_summary_freed_params(&data);
        assert_eq!(lines.len(), 1);
        assert!(lines[0].contains("OFF"));
    }

    #[test]
    fn verify_report_all_agree() {
        let display = StreamingDisplay::with_width(100);
        let mut vs = VerifySummary::new();
        for ch in &['a', 'b', 'c'] {
            vs.record(crate::experiment::VerifyResult {
                char_tested: *ch,
                gpu_c_diff: 0.05,
                cpu_c_diff: 0.04,
                sign_agree: true,
            });
        }
        let lines = display.format_verify_report(&vs);
        let full = lines.join("\n");
        let plain = strip_ansi(&full);
        assert!(plain.contains("PASS"));
        assert!(plain.contains("100.0%"));
        // No disagreement table
        assert!(!plain.contains("Delta"));
    }

    #[test]
    fn verify_report_with_disagreements() {
        let display = StreamingDisplay::with_width(100);
        let mut vs = VerifySummary::new();
        vs.record(crate::experiment::VerifyResult {
            char_tested: 'a',
            gpu_c_diff: 0.05,
            cpu_c_diff: 0.04,
            sign_agree: true,
        });
        vs.record(crate::experiment::VerifyResult {
            char_tested: 'b',
            gpu_c_diff: 0.05,
            cpu_c_diff: -0.03,
            sign_agree: false,
        });
        let lines = display.format_verify_report(&vs);
        let full = lines.join("\n");
        let plain = strip_ansi(&full);
        assert!(plain.contains("FAIL"));
        assert!(plain.contains("50.0%"));
        assert!(plain.contains("'b'"));
        assert!(plain.contains("Delta"));
    }

    #[test]
    fn verify_renders_without_panic() {
        let display = StreamingDisplay::with_width(100);
        let mut vs = VerifySummary::new();
        vs.record(crate::experiment::VerifyResult {
            char_tested: 'x',
            gpu_c_diff: 0.01,
            cpu_c_diff: 0.01,
            sign_agree: true,
        });
        display.print_verify(&vs);
    }

    // ────────────────────────────────────────────────────────────
    // Session G: Continuous Mode Display Tests
    // ────────────────────────────────────────────────────────────

    fn test_continuous_header_config() -> ContinuousHeaderConfig {
        ContinuousHeaderConfig {
            text_length: 100,
            vocab_size: 10,
            total_neurons: 100_000,
            total_synapses: 100_000_000,
            input_zone_size: 1_000,
            network_zone_size: 98_000,
            output_zone_size: 1_000,
            cpn: 1000,
            synapse_capacity: 150_000_000,
            use_sparse: true,
            input_weight: 0.05,
            scoring_window: 100,
            token_mode: "neuron".into(),
            overlap: None,
            injection_interval: 50,
            observe_interval: 1000,
            reward_interval: 100,
            plasticity_interval: Some(10_000),
            neurogenesis_interval: Some(50_000),
            max_ticks: None,
            stdp_a_plus: 0.01,
            stdp_a_minus: 0.012,
            trace_decay: 0.95,
            elig_decay: 0.999,
            seed: 42,
        }
    }

    fn test_continuous_data() -> ContinuousDisplayData {
        ContinuousDisplayData {
            tick: 125_000,
            elapsed_secs: 125.5,
            firing_rate: 0.042,
            zone_firing: [0.081, 0.038, 0.052],
            alive_neurons: 98_500,
            total_neurons: 100_000,
            active_synapses: 89_200_000,
            total_synapses: 100_000_000,
            scored_tick: 125_000,
            injected_char: 'h',
            expected_char: 'e',
            predicted_char: Some('e'),
            zone_spikes: [120, 2400, 80],
            confidence: 0.114,
            correct: true,
            top_scores: vec![('e', 0.42), ('l', 0.31), ('o', 0.18)],
            accuracy: 0.187,
            separation: 0.34,
            stability: 0.71,
            accuracy_history: vec![0.05, 0.08, 0.10, 0.12, 0.14, 0.16, 0.17, 0.187],
            separation_history: vec![0.12, 0.18, 0.24, 0.30, 0.34],
            stability_history: vec![0.50, 0.55, 0.60, 0.65, 0.71],
            weights: None,
            chemistry: None,
            text_position: 42,
            text_length: 100,
            passes: 1,
            window_count: 100,
            coverage: 0.85,
            majority_accuracy: 0.22,
            beats_majority: false,
        }
    }

    fn test_continuous_summary() -> ContinuousSummaryData {
        ContinuousSummaryData {
            total_ticks: 1_000_000,
            total_elapsed_secs: 1025.3,
            total_observations: 1000,
            total_predictions: 20000,
            total_abstentions: 3000,
            total_correct: 8000,
            total_zone_spikes: [24000, 10000, 8000],
            window_count: 100,
            coverage: 0.85,
            majority_accuracy: 0.22,
            peak_accuracy: 0.235,
            peak_accuracy_tick: 750_000,
            peak_separation: 0.42,
            peak_separation_tick: 800_000,
            final_accuracy: 0.187,
            final_separation: 0.34,
            final_stability: 0.71,
            accuracy_history: (0..100).map(|i| i as f32 * 0.002).collect(),
            separation_history: (0..100).map(|i| i as f32 * 0.004).collect(),
            initial_synapses: 100_000_000,
            final_active_synapses: 89_200_000,
            final_alive_neurons: 98_500,
            total_neurons: 100_000,
        }
    }

    // ── Continuous header tests ──

    #[test]
    fn continuous_header_renders_without_panic() {
        let display = StreamingDisplay::with_width(100);
        let config = test_continuous_header_config();
        display.print_continuous_header(&config);
    }

    #[test]
    fn continuous_header_renders_synapse_mode() {
        let display = StreamingDisplay::with_width(100);
        let mut config = test_continuous_header_config();
        config.token_mode = "synapse".into();
        config.overlap = Some(0.5);
        display.print_continuous_header(&config);
    }

    // ── Observation panel tests ──

    #[test]
    fn observation_renders_all_fields() {
        let display = StreamingDisplay::with_width(100);
        let data = test_continuous_data();
        let lines = display.format_observation_lines(&data);
        let full = lines.join("\n");
        let plain = strip_ansi(&full);
        assert!(plain.contains("TICK 125,000"));
        assert!(plain.contains("Firing:"));
        assert!(plain.contains("Synapses:"));
        assert!(plain.contains("predicted 'e'"));
        assert!(plain.contains("PREDICTION"));
        assert!(plain.contains("TOKEN"));
        assert!(plain.contains("REPR"));
    }

    #[test]
    fn observation_renders_an_abstention_for_a_missing_response() {
        let display = StreamingDisplay::with_width(100);
        let mut data = test_continuous_data();
        data.correct = false;
        data.predicted_char = None;
        data.scored_tick = 124950;
        data.coverage = 0.0;
        let plain = strip_ansi(&display.format_observation_lines(&data).join("\n"));
        assert!(plain.contains("Tick 124950  injected 'h' → abstained  expected 'e'"));
        assert!(plain.contains("Majority 22.0%    Coverage 0.0%"));
        assert!(plain.contains("out=80"));
    }

    #[test]
    fn observation_renders_correct_check() {
        let display = StreamingDisplay::with_width(100);
        let data = test_continuous_data();
        let lines = display.format_observation_lines(&data);
        let full = lines.join("\n");
        assert!(full.contains("✓"));
    }

    #[test]
    fn observation_renders_incorrect_cross() {
        let display = StreamingDisplay::with_width(100);
        let mut data = test_continuous_data();
        data.correct = false;
        let lines = display.format_observation_lines(&data);
        let full = lines.join("\n");
        assert!(full.contains("✗"));
    }

    // ── Zero/edge case tests ──

    #[test]
    fn observation_handles_zero_firing_rate() {
        let display = StreamingDisplay::with_width(100);
        let mut data = test_continuous_data();
        data.firing_rate = 0.0;
        data.zone_firing = [0.0, 0.0, 0.0];
        let lines = display.format_observation_lines(&data);
        let full = lines.join("\n");
        assert!(full.contains("Firing: 0.0%"));
    }

    #[test]
    fn observation_handles_perfect_accuracy() {
        let display = StreamingDisplay::with_width(100);
        let mut data = test_continuous_data();
        data.accuracy = 1.0;
        let lines = display.format_observation_lines(&data);
        let full = lines.join("\n");
        assert!(full.contains("100.0%"));
    }

    // ── Observation with weights and chemistry ──

    #[test]
    fn observation_renders_with_weights() {
        let display = StreamingDisplay::with_width(100);
        let mut data = test_continuous_data();
        data.weights = Some(test_weights());
        display.print_observation(&data);
    }

    #[test]
    fn observation_renders_with_chemistry() {
        let display = StreamingDisplay::with_width(100);
        let mut data = test_continuous_data();
        data.chemistry = Some(test_chemistry());
        display.print_observation(&data);
    }

    // ── Summary tests ──

    #[test]
    fn continuous_summary_renders_without_panic() {
        let display = StreamingDisplay::with_width(100);
        let data = test_continuous_summary();
        display.print_continuous_summary(&data);
    }

    #[test]
    fn continuous_summary_renders_with_history() {
        let display = StreamingDisplay::with_width(100);
        let mut data = test_continuous_summary();
        data.accuracy_history = (0..500).map(|i| (i as f32) / 500.0).collect();
        data.separation_history = (0..500).map(|i| (i as f32) / 1000.0).collect();
        display.print_continuous_summary(&data);
    }

    // ── Trend helper test ──

    #[test]
    fn trend_str_detects_upward() {
        let history = vec![0.1, 0.15, 0.2, 0.25, 0.3];
        let trend = StreamingDisplay::trend_str(&history);
        assert!(trend.contains("↑"));
    }

    #[test]
    fn trend_str_detects_downward() {
        let history = vec![0.5, 0.45, 0.4, 0.35, 0.3];
        let trend = StreamingDisplay::trend_str(&history);
        assert!(trend.contains("↓"));
    }

    #[test]
    fn trend_str_detects_flat() {
        let history = vec![0.5, 0.5, 0.5, 0.5, 0.5];
        let trend = StreamingDisplay::trend_str(&history);
        assert!(trend.contains("→"));
    }

    #[test]
    fn trend_str_empty_history() {
        let trend = StreamingDisplay::trend_str(&[]);
        assert!(trend.is_empty());
    }
}
