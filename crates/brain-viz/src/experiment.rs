//! Experiment display modes, generation protocol, and cross-validation.
//!
//! Three display modes for experiment output:
//! - **Summary**: Epoch table printed after all training completes
//! - **Live**: Real-time progress with sparklines for C_diff and accuracy
//! - **Debug**: Verbose logging of every training/test metric
//!
//! Also provides:
//! - `GenerationResult` for autoregressive character prediction output
//! - `VerifySummary` for GPU vs CPU cross-validation tracking

use std::fmt;

// ────────────────────────────────────────────────────────────────
// Display Mode
// ────────────────────────────────────────────────────────────────

/// Display mode for experiment output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DisplayMode {
    /// Print a table of all epoch results after training completes.
    Summary,
    /// Show real-time progress with sparklines.
    #[default]
    Live,
    /// Log every metric in full detail.
    Debug,
}

impl DisplayMode {
    /// Parse display mode from CLI flag name.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "summary" => Some(DisplayMode::Summary),
            "live" => Some(DisplayMode::Live),
            "debug" => Some(DisplayMode::Debug),
            _ => None,
        }
    }

    /// Display name.
    pub fn name(&self) -> &'static str {
        match self {
            DisplayMode::Summary => "summary",
            DisplayMode::Live => "live",
            DisplayMode::Debug => "debug",
        }
    }
}

impl fmt::Display for DisplayMode {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}", self.name())
    }
}

// ────────────────────────────────────────────────────────────────
// Epoch Row (display-friendly epoch data)
// ────────────────────────────────────────────────────────────────

/// One epoch's metrics in display-friendly form.
///
/// Decoupled from brain-tasks::EpochMetrics so brain-viz
/// doesn't depend on brain-tasks.
#[derive(Debug, Clone)]
pub struct EpochRow {
    pub epoch: usize,
    pub total_epochs: usize,
    pub c_diff: f32,
    pub d_diff: f32,
    pub accuracy: f32,
    pub train_spikes: u64,
    pub train_waves: usize,
    pub test_count: usize,
    pub cvr: f32,
    /// Total neurons in network (for spk/n)
    pub total_neurons: usize,
    /// This epoch's wall-clock duration in seconds
    pub epoch_secs: f32,
    /// Total elapsed time since experiment start in seconds
    pub elapsed_secs: f32,
    // ── Weight statistics (Session C) ──
    /// Mean of active (non-zero) recurrent weights
    pub weight_mean: f32,
    /// Standard deviation of active recurrent weights
    pub weight_std: f32,
    /// Minimum active weight
    pub weight_min: f32,
    /// Maximum active weight
    pub weight_max: f32,
    /// Count of active (non-zero) synapses
    pub active_synapses: u64,
    /// Total allocated synapses
    pub total_synapses: u64,
    /// Firing rate: spikes per neuron per wave
    pub firing_rate: f32,
}

/// Structural plasticity state for display (printed every epoch when enabled).
#[derive(Debug, Clone)]
pub struct PlasticityDisplay {
    /// Number of active (non-pruned) synapses
    pub active_synapses: u64,
    /// Total allocated synapses
    pub total_synapses: u64,
    /// Last update: synapses pruned (0 if no update this epoch)
    pub last_pruned: u32,
    /// Last update: synapses grown (0 if no update this epoch)
    pub last_grown: u32,
    /// True if structural update ran this epoch
    pub updated_this_epoch: bool,
    /// Next epoch when update will run
    pub next_update_epoch: usize,
    /// Adaptive prune threshold (network-derived, shown in free mode)
    pub adaptive_prune_threshold: Option<f32>,
    /// Adaptive growth initial weight (network-derived, shown in free mode)
    pub adaptive_growth_weight: Option<f32>,
    /// Previous epoch's active percentage (for trend arrows)
    pub prev_active_pct: Option<f64>,
}

/// Neurogenesis state for display (printed every epoch when enabled).
#[derive(Debug, Clone)]
pub struct NeurogenesisDisplay {
    /// Currently alive neurons
    pub alive: usize,
    /// Total capacity (pre-allocated slots)
    pub capacity: usize,
    /// Peak alive count ever
    pub peak_alive: usize,
    /// Last update: neurons born (0 if no update this epoch)
    pub last_born: u32,
    /// Last update: neurons died (0 if no update this epoch)
    pub last_died: u32,
    /// True if neurogenesis ran this epoch
    pub updated_this_epoch: bool,
    /// Next epoch when update will run
    pub next_update_epoch: usize,
    /// Adaptive birth threshold (network-derived, shown in free mode)
    pub adaptive_birth_threshold: Option<f32>,
    /// Adaptive connections per newborn (network-derived, shown in free mode)
    pub adaptive_cpn: Option<u32>,
    /// Previous epoch's alive count (for trend arrows)
    pub prev_alive: Option<usize>,
}

/// Weight statistics for display (printed every epoch).
#[derive(Debug, Clone)]
pub struct WeightDisplay {
    /// Mean of active weights
    pub mean: f32,
    /// Standard deviation of active weights
    pub std: f32,
    /// Minimum active weight
    pub min: f32,
    /// Maximum active weight
    pub max: f32,
    /// Count of active (non-zero) synapses
    pub active: u64,
    /// Total allocated synapses
    pub total: u64,
    /// Previous epoch's mean for trend coloring
    pub prev_mean: Option<f32>,
    /// Previous epoch's active percentage for trend coloring
    pub prev_active_pct: Option<f64>,
}

/// Chemistry state for display (printed every epoch when chemicals are active).
#[derive(Debug, Clone)]
pub struct ChemistryDisplay {
    /// Dopamine level applied this epoch
    pub dopamine: f32,
    /// Norepinephrine level
    pub norepinephrine: f32,
    /// Acetylcholine level
    pub acetylcholine: f32,
    /// Serotonin level
    pub serotonin: f32,
    /// Teaching current strength used this epoch
    pub teach_strength: f32,
    /// Maximum possible teaching current (for percentage)
    pub teach_max: f32,
    /// TD expected reward baseline (None if TD not enabled)
    pub td_expected_reward: Option<f32>,
}

/// Autonomy indicators for free mode display.
#[derive(Debug, Clone)]
pub struct AutonomyDisplay {
    /// Description of prune threshold origin (e.g., "5%ile")
    pub prune_source: String,
    /// Description of growth weight origin (e.g., "median")
    pub grow_source: String,
    /// Description of death threshold origin (e.g., "p25")
    pub death_source: String,
    /// Description of birth threshold origin (e.g., "mean")
    pub birth_source: String,
    /// Description of wire ratio origin (e.g., "traces" or "0.50")
    pub wire_source: String,
    /// Current NE multiplier value and source (e.g., "2.05←NE/acc")
    pub ne_mult_source: String,
    /// Current serotonin multiplier value and source (e.g., "0.73←sat/20")
    pub serotonin_mult_source: String,
    /// Chemical profile origin (e.g., "neutral+drift" or "preset")
    pub profile_source: String,
    /// Prune percentile source (e.g., "sigmoid(0.062)" or "5%ile")
    pub prune_pct_source: String,
    /// Drift rate source (e.g., "0.032←|Δ|" or "0.01 fixed")
    pub drift_rate_source: String,
    /// Distance cost source (e.g., "p95=3.21→0.93" or "3.0/max")
    pub dist_cost_source: String,
    /// Weight variance source (e.g., "0.012←std*0.1" or "0.01 fixed")
    pub wt_var_source: String,
    /// C_diff breakpoint source (e.g., "std/3=0.003" or "fixed 0.01")
    pub breakpoint_source: String,
    /// Number of parameters truly derived from network state each epoch
    pub network_derived_count: usize,
    /// Number of parameters partially derived (formula + hardcoded constants)
    pub partially_derived_count: usize,
    /// Total adaptive parameters (truly + partially)
    pub total_params: usize,
}

// ────────────────────────────────────────────────────────────────
// Experiment Display
// ────────────────────────────────────────────────────────────────

/// Renders experiment progress in the selected display mode.
///
/// Summary mode accumulates silently and prints a table at the end.
/// Live mode prints a progress line per epoch with sparklines.
/// Debug mode prints detailed metrics per epoch.
pub struct ExperimentDisplay {
    mode: DisplayMode,
    c_diff_history: Vec<f32>,
    accuracy_history: Vec<f32>,
    rows: Vec<EpochRow>,
    peak_c_diff: f32,
    peak_c_diff_epoch: usize,
    peak_accuracy: f32,
    peak_accuracy_epoch: usize,
}

impl ExperimentDisplay {
    /// Create a new display with the given mode.
    pub fn new(mode: DisplayMode) -> Self {
        Self {
            mode,
            c_diff_history: Vec::new(),
            accuracy_history: Vec::new(),
            rows: Vec::new(),
            peak_c_diff: f32::NEG_INFINITY,
            peak_c_diff_epoch: 0,
            peak_accuracy: 0.0,
            peak_accuracy_epoch: 0,
        }
    }

    /// The current display mode.
    pub fn mode(&self) -> DisplayMode {
        self.mode
    }

    /// Record and display an epoch result.
    ///
    /// For Summary mode: accumulates silently.
    /// For Live mode: prints a progress bar line with sparkline.
    /// For Debug mode: prints detailed metrics.
    pub fn record_epoch(&mut self, row: EpochRow) {
        self.c_diff_history.push(row.c_diff);
        self.accuracy_history.push(row.accuracy);

        // Track peaks
        if row.c_diff > self.peak_c_diff {
            self.peak_c_diff = row.c_diff;
            self.peak_c_diff_epoch = row.epoch + 1;
        }
        if row.accuracy > self.peak_accuracy {
            self.peak_accuracy = row.accuracy;
            self.peak_accuracy_epoch = row.epoch + 1;
        }

        match self.mode {
            DisplayMode::Summary => {
                // Accumulate silently; print_summary_table() shows everything
            }
            DisplayMode::Live => {
                self.print_live_line(&row);
            }
            DisplayMode::Debug => {
                self.print_debug_line(&row);
            }
        }

        self.rows.push(row);
    }

    /// Print the live-mode progress line with sparklines, peaks, and density.
    fn print_live_line(&self, row: &EpochRow) {
        use crate::color;

        let bar_len = 20;
        let progress = (row.epoch + 1) as f32 / row.total_epochs as f32;
        let bar = color::colored_bar(progress, bar_len);

        let c_spark = sparkline(&self.c_diff_history, 12);
        let a_spark = sparkline(&self.accuracy_history, 12);

        let spk_per_n = if row.total_neurons > 0 {
            row.train_spikes as f32 / row.total_neurons as f32
        } else {
            0.0
        };

        // ETA: avg time per epoch × remaining epochs
        let epochs_done = row.epoch + 1;
        let avg_secs = if epochs_done > 0 {
            row.elapsed_secs / epochs_done as f32
        } else {
            row.epoch_secs
        };
        let remaining = (row.total_epochs - epochs_done) as f32 * avg_secs;
        let eta = format_duration(remaining);

        // C_diff coloring: green if positive, red if negative, bold on new peak
        let c_val = format!("{:>+.4}", row.c_diff);
        let is_new_c_peak = row.c_diff >= self.peak_c_diff && row.c_diff > f32::NEG_INFINITY;
        let c_colored = if is_new_c_peak {
            color::bold_green(&c_val)
        } else if row.c_diff > 0.0 {
            color::green(&c_val)
        } else if row.c_diff < 0.0 {
            color::red(&c_val)
        } else {
            color::dim(&c_val)
        };

        // Accuracy coloring: trend vs previous epoch
        let acc_pct = row.accuracy * 100.0;
        let acc_val = format!("{:>5.1}%", acc_pct);
        let prev_acc = if self.accuracy_history.len() >= 2 {
            self.accuracy_history[self.accuracy_history.len() - 2]
        } else {
            0.0
        };
        let is_new_a_peak = row.accuracy >= self.peak_accuracy && row.accuracy > 0.0;
        let acc_colored = if is_new_a_peak {
            color::bold_green(&acc_val)
        } else {
            let tf = color::trend_color(row.accuracy, prev_acc, 0.001);
            tf(&acc_val)
        };

        // Best values: bold when current epoch is the peak
        let best_c_str = format!("{:>+.4}", self.peak_c_diff);
        let best_a_str = format!("{:.1}%", self.peak_accuracy * 100.0);
        let best_c = if is_new_c_peak { color::bold(&best_c_str) } else { best_c_str };
        let best_a = if is_new_a_peak { color::bold(&best_a_str) } else { best_a_str };

        // Peak star marker
        let star = if is_new_c_peak || is_new_a_peak {
            format!(" {}", color::bold_green("★"))
        } else {
            String::new()
        };

        // Timing: dim
        let timing = color::dim(&format!(
            "{}/ep ({}, ETA {})",
            format_duration(row.epoch_secs),
            format_duration(row.elapsed_secs),
            eta,
        ));

        // CVR coloring: green if positive, red if negative
        let cvr_val = format!("{:>+.4}", row.cvr);
        let cvr_colored = if row.cvr > 0.0 {
            color::green(&cvr_val)
        } else if row.cvr < 0.0 {
            color::red(&cvr_val)
        } else {
            color::dim(&cvr_val)
        };

        println!(
            "[{bar}] {epoch:>3}/{total} | C_diff={c} {cs} | acc={a} {as_} | CVR={cvr} | best: C={bc} A={ba} | spk/n={sn:.0} | {timing}{star}",
            epoch = epochs_done,
            total = row.total_epochs,
            c = c_colored,
            cs = c_spark,
            a = acc_colored,
            as_ = a_spark,
            cvr = cvr_colored,
            bc = best_c,
            ba = best_a,
            sn = spk_per_n,
            timing = timing,
            star = star,
        );
    }

    /// Print structural plasticity status line.
    pub fn print_plasticity_line(info: &PlasticityDisplay) {
        use crate::color;

        let pct = if info.total_synapses > 0 {
            info.active_synapses as f64 / info.total_synapses as f64 * 100.0
        } else {
            0.0
        };
        let active_m = info.active_synapses as f64 / 1_000_000.0;
        let total_m = info.total_synapses as f64 / 1_000_000.0;

        if info.updated_this_epoch {
            let adaptive = match (info.adaptive_prune_threshold, info.adaptive_growth_weight) {
                (Some(thresh), Some(w)) => color::dim(&format!(" (thresh={:.4}, w_init={:.4})", thresh, w)),
                _ => String::new(),
            };

            // Pruned: red label + bold_red count
            let pruned_str = format!("{}={}", color::red("pruned"), color::bold_red(&color::format_count(info.last_pruned)));
            // Grown: green label + bold_green count (dim if zero)
            let grown_str = if info.last_grown > 0 {
                format!("{}={}", color::green("grown"), color::bold_green(&color::format_count(info.last_grown)))
            } else {
                format!("{}={}", color::green("grown"), color::dim("0"))
            };

            // Net delta
            let net = info.last_grown as i64 - info.last_pruned as i64;
            let net_str = if net > 0 {
                color::green(&format!("net=+{}", color::format_count(net.unsigned_abs() as u32)))
            } else if net < 0 {
                color::red(&format!("net=-{}", color::format_count(net.unsigned_abs() as u32)))
            } else {
                color::dim("net=0")
            };

            // Density with trend arrow
            let arrow = if let Some(prev) = info.prev_active_pct {
                color::trend_arrow(pct, prev)
            } else {
                "→"
            };

            let pct_color = color::trend_color(pct as f32, info.prev_active_pct.unwrap_or(pct) as f32, 0.1);
            let density_str = pct_color(&format!("{:.1}% {}", pct, arrow));

            println!(
                "  {}   {} {} {} | {:.1}M/{:.1}M ({}) {}",
                color::bold_cyan("Struct"),
                pruned_str, grown_str, adaptive,
                active_m, total_m, density_str, net_str,
            );
        } else {
            println!(
                "  {}   {}={:.1}M/{:.1}M ({:.1}%) | next update: epoch {}",
                color::bold_cyan("Struct"),
                color::dim("active"), active_m, total_m, pct, info.next_update_epoch,
            );
        }
    }

    /// Print neurogenesis status line.
    pub fn print_neurogenesis_line(info: &NeurogenesisDisplay) {
        use crate::color;

        let pct = if info.capacity > 0 {
            info.alive as f64 / info.capacity as f64 * 100.0
        } else {
            0.0
        };

        if info.updated_this_epoch {
            let adaptive = match (info.adaptive_birth_threshold, info.adaptive_cpn) {
                (Some(bt), Some(cpn)) => color::dim(&format!(" (birth_t={:.4}, cpn={})", bt, cpn)),
                _ => String::new(),
            };

            // Born: green (dim if zero, bold_green if non-zero)
            let born_str = if info.last_born > 0 {
                format!("+{}", color::bold_green(&format!("{}", info.last_born)))
            } else {
                format!("+{}", color::dim("0"))
            };

            // Died: red (dim if zero, bold_red if non-zero)
            let died_str = if info.last_died > 0 {
                format!("-{}", color::bold_red(&format!("{}", info.last_died)))
            } else {
                format!("-{}", color::dim("0"))
            };

            // Alive percentage: trend-colored with arrow
            let prev_pct = info.prev_alive.map(|pa| {
                if info.capacity > 0 { pa as f64 / info.capacity as f64 * 100.0 } else { 0.0 }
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

            // Peak: bold if current epoch set it
            let peak_str = if info.alive >= info.peak_alive {
                color::bold(&format!("{}", info.peak_alive))
            } else {
                format!("{}", info.peak_alive)
            };

            println!(
                "  {}    {} born {} died{} | alive={}/{} ({}) peak={}",
                color::bold_cyan("Neuro"),
                born_str, died_str, adaptive,
                info.alive, info.capacity, alive_str, peak_str,
            );
        } else {
            println!(
                "  {}    alive={}/{} ({:.1}%) peak={} | next update: epoch {}",
                color::bold_cyan("Neuro"),
                info.alive, info.capacity, pct, info.peak_alive, info.next_update_epoch,
            );
        }
    }

    /// Print weight statistics line.
    pub fn print_weight_line(info: &WeightDisplay) {
        use crate::color;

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

        let active_m = info.active as f64 / 1_000_000.0;

        println!(
            "  {} \u{03bc}={} \u{03c3}={:.4} [{:.4}..{:.4}] | active={:.1}M ({})",
            color::bold_cyan("Weights"),
            mean_colored,
            info.std,
            info.min,
            info.max,
            active_m,
            pct_colored,
        );
    }

    /// Print chemistry state line.
    pub fn print_chemistry_line(info: &ChemistryDisplay) {
        use crate::color;

        let da_str = format!("{:>+.2}", info.dopamine);
        let da_colored = if info.dopamine > 0.0 {
            color::green(&da_str)
        } else if info.dopamine < 0.0 {
            color::red(&da_str)
        } else {
            color::dim(&da_str)
        };

        let ne_str = format!("{:.2}", info.norepinephrine);
        let ne_colored = if info.norepinephrine > 0.1 {
            color::yellow(&ne_str)
        } else {
            color::dim(&ne_str)
        };

        let ach_str = format!("{:.1}", info.acetylcholine);
        let ach_colored = if info.acetylcholine > 0.5 {
            color::green(&ach_str)
        } else {
            color::dim(&ach_str)
        };

        let sht_str = format!("{:.1}", info.serotonin);
        let sht_colored = if info.serotonin > 0.1 {
            color::cyan(&sht_str)
        } else {
            color::dim(&sht_str)
        };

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

        let td_str = match info.td_expected_reward {
            Some(er) => {
                let er_val = format!("{:>+.4}", er);
                let er_colored = if er > 0.01 {
                    color::green(&er_val)
                } else if er < -0.01 {
                    color::red(&er_val)
                } else {
                    color::dim(&er_val)
                };
                format!(" | {}={}", color::dim("TD_E"), er_colored)
            }
            None => String::new(),
        };

        println!(
            "  {}     DA={} NE={} ACh={} 5HT={} | teach={}{}",
            color::bold_cyan("Chem"),
            da_colored, ne_colored, ach_colored, sht_colored,
            teach_colored, td_str,
        );
    }

    /// Print autonomy indicators (free mode only).
    pub fn print_autonomy_line(info: &AutonomyDisplay) {
        use crate::color;

        let decision_str = format!(
            "{} truly-derived / {} total",
            info.network_derived_count, info.total_params,
        );
        println!(
            "  {}     {}@{} {}@{} {}@{} {}@{} {}@{} | decisions: {}",
            color::bold_cyan("Auto"),
            color::dim("prune"), color::yellow(&info.prune_source),
            color::dim("grow"), color::yellow(&info.grow_source),
            color::dim("death"), color::yellow(&info.death_source),
            color::dim("birth"), color::yellow(&info.birth_source),
            color::dim("wire"), color::yellow(&info.wire_source),
            color::bold_yellow(&decision_str),
        );
    }

    /// Print the debug-mode verbose output.
    fn print_debug_line(&self, row: &EpochRow) {
        let spk_per_n = if row.total_neurons > 0 {
            row.train_spikes as f32 / row.total_neurons as f32
        } else {
            0.0
        };
        println!(
            "[DEBUG] Epoch {epoch}/{total}:",
            epoch = row.epoch + 1,
            total = row.total_epochs,
        );
        println!("  C_diff:   {:>+.6}", row.c_diff);
        println!("  D_diff:   {:>+.6}", row.d_diff);
        println!("  Accuracy: {:.2}%", row.accuracy * 100.0);
        println!("  CVR:      {:>+.6}", row.cvr);
        println!(
            "  Train:    {} spikes, {} waves, {:.1} spk/n",
            row.train_spikes, row.train_waves, spk_per_n
        );
        println!("  Test:     {} chars measured", row.test_count);
        if row.active_synapses > 0 {
            let active_pct = row.active_synapses as f64 / row.total_synapses.max(1) as f64 * 100.0;
            println!(
                "  Weights:  \u{03bc}={:.4} \u{03c3}={:.4} [{:.4}..{:.4}] active={}/{}({:.1}%)",
                row.weight_mean, row.weight_std, row.weight_min, row.weight_max,
                row.active_synapses, row.total_synapses, active_pct,
            );
        }
        if row.firing_rate > 0.0 {
            println!("  Firing:   {:.3} spk/n/wave", row.firing_rate);
        }
        println!(
            "  Peak:     C_diff={:>+.4} (e{}), accuracy={:.1}% (e{})",
            self.peak_c_diff, self.peak_c_diff_epoch,
            self.peak_accuracy * 100.0, self.peak_accuracy_epoch,
        );
        println!(
            "  Time:     {} this epoch, {} elapsed, ETA {}",
            format_duration(row.epoch_secs),
            format_duration(row.elapsed_secs),
            {
                let epochs_done = row.epoch + 1;
                let avg = if epochs_done > 0 { row.elapsed_secs / epochs_done as f32 } else { row.epoch_secs };
                format_duration((row.total_epochs - epochs_done) as f32 * avg)
            },
        );
    }

    /// Print the full summary table of all recorded epochs.
    ///
    /// For Summary mode this is the primary output. For Live/Debug modes
    /// it can be called at the end as a final report.
    pub fn print_summary_table(&self) {
        if self.rows.is_empty() {
            return;
        }

        println!();
        println!("Epoch Results");
        println!("{}", "-".repeat(78));
        println!(
            "{:>5} {:>8} {:>8} {:>7} {:>8} {:>10} {:>8}",
            "Epoch", "C_diff", "D_diff", "Acc%", "CVR", "Spikes", "Waves"
        );
        println!("{}", "-".repeat(78));

        for row in &self.rows {
            println!(
                "{:>5} {:>+8.4} {:>+8.4} {:>6.1}% {:>+8.4} {:>10} {:>8}",
                row.epoch + 1,
                row.c_diff,
                row.d_diff,
                row.accuracy * 100.0,
                row.cvr,
                row.train_spikes,
                row.train_waves,
            );
        }
        println!("{}", "-".repeat(78));

        let last_c = self.c_diff_history.last().copied().unwrap_or(0.0);
        let first_c = self.c_diff_history.first().copied().unwrap_or(0.0);

        // Rolling 10-epoch averages
        let n = self.c_diff_history.len();
        let avg10_c = if n >= 10 {
            self.c_diff_history[n - 10..].iter().sum::<f32>() / 10.0
        } else {
            self.c_diff_history.iter().sum::<f32>() / n.max(1) as f32
        };
        let avg10_a = if n >= 10 {
            self.accuracy_history[n - 10..].iter().sum::<f32>() / 10.0
        } else {
            self.accuracy_history.iter().sum::<f32>() / n.max(1) as f32
        };

        println!(
            "Peak C_diff:    {:>+.4} (epoch {})",
            self.peak_c_diff, self.peak_c_diff_epoch
        );
        println!(
            "Peak accuracy:  {:.1}% (epoch {})",
            self.peak_accuracy * 100.0, self.peak_accuracy_epoch
        );
        println!(
            "Final avg(10):  C_diff={:>+.4}, accuracy={:.1}%",
            avg10_c,
            avg10_a * 100.0
        );
        println!(
            "C_diff trend:   {:>+.4} (first={:>+.4}, last={:>+.4})",
            last_c - first_c,
            first_c,
            last_c
        );
        println!("Epochs: {}", self.rows.len());

        // Weight stats trend: first vs last
        if let (Some(first_row), Some(last_row)) = (self.rows.first(), self.rows.last()) {
            if last_row.active_synapses > 0 {
                println!(
                    "Final weights:  \u{03bc}={:.4} \u{03c3}={:.4} [{:.4}..{:.4}] active={}",
                    last_row.weight_mean, last_row.weight_std,
                    last_row.weight_min, last_row.weight_max,
                    last_row.active_synapses,
                );
                if first_row.active_synapses > 0 {
                    let mean_delta = last_row.weight_mean - first_row.weight_mean;
                    let active_delta = last_row.active_synapses as i64 - first_row.active_synapses as i64;
                    println!(
                        "Weight trend:   \u{0394}\u{03bc}={:>+.4}, \u{0394}active={:>+}",
                        mean_delta, active_delta,
                    );
                }
            }
        }

        // Total experiment time
        if let Some(last) = self.rows.last() {
            let avg_ep = last.elapsed_secs / self.rows.len() as f32;
            println!(
                "Total time: {} ({}/epoch avg)",
                format_duration(last.elapsed_secs),
                format_duration(avg_ep),
            );
        }

        if self.c_diff_history.len() > 1 {
            println!(
                "C_diff sparkline:   {}",
                sparkline(&self.c_diff_history, 40)
            );
            println!(
                "Accuracy sparkline: {}",
                sparkline(&self.accuracy_history, 40)
            );
        }
    }

    /// Get recorded rows.
    pub fn rows(&self) -> &[EpochRow] {
        &self.rows
    }

    /// C_diff history (all epochs).
    pub fn c_diff_history(&self) -> &[f32] {
        &self.c_diff_history
    }

    /// Accuracy history (all epochs).
    pub fn accuracy_history(&self) -> &[f32] {
        &self.accuracy_history
    }

    /// Peak C_diff value and epoch.
    pub fn peak_c_diff(&self) -> (f32, usize) {
        (self.peak_c_diff, self.peak_c_diff_epoch)
    }

    /// Peak accuracy value and epoch.
    pub fn peak_accuracy(&self) -> (f32, usize) {
        (self.peak_accuracy, self.peak_accuracy_epoch)
    }
}

// ────────────────────────────────────────────────────────────────
// Sparklines
// ────────────────────────────────────────────────────────────────

// ────────────────────────────────────────────────────────────────
// Duration Formatting
// ────────────────────────────────────────────────────────────────

/// Format seconds into human-readable duration.
///
/// - `< 60s`: "12.3s"
/// - `< 3600s`: "5m 23s"
/// - `>= 3600s`: "2h 15m"
pub fn format_duration(secs: f32) -> String {
    if secs < 60.0 {
        format!("{:.1}s", secs)
    } else if secs < 3600.0 {
        let m = (secs / 60.0) as u32;
        let s = (secs % 60.0) as u32;
        format!("{}m {}s", m, s)
    } else {
        let h = (secs / 3600.0) as u32;
        let m = ((secs % 3600.0) / 60.0) as u32;
        format!("{}h {}m", h, m)
    }
}

// ────────────────────────────────────────────────────────────────
// Sparklines (delegated to components module)
// ────────────────────────────────────────────────────────────────

pub use crate::components::sparkline;

// ────────────────────────────────────────────────────────────────
// Generation
// ────────────────────────────────────────────────────────────────

/// Result of autoregressive character generation.
#[derive(Debug, Clone)]
pub struct GenerationResult {
    /// The seed prompt.
    pub prompt: String,
    /// Generated characters (after the prompt).
    pub generated: Vec<char>,
}

impl GenerationResult {
    /// Full output: prompt + generated text.
    pub fn full_text(&self) -> String {
        let gen: String = self.generated.iter().collect();
        format!("{}{}", self.prompt, gen)
    }
}

impl fmt::Display for GenerationResult {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let gen: String = self.generated.iter().collect();
        write!(f, "{}", gen)
    }
}

/// Print generation result.
pub fn print_generation(result: &GenerationResult) {
    println!();
    println!(
        "Generation ({} chars from \"{}\"):",
        result.generated.len(),
        result.prompt
    );
    println!("  \"{}\"", result.full_text());
}

// ────────────────────────────────────────────────────────────────
// Cross-Validation (Verify Mode)
// ────────────────────────────────────────────────────────────────

/// Cross-validation result for a single measurement.
#[derive(Debug, Clone)]
pub struct VerifyResult {
    pub char_tested: char,
    pub gpu_c_diff: f32,
    pub cpu_c_diff: f32,
    pub sign_agree: bool,
}

/// Check if GPU and CPU measurements agree in sign.
///
/// Both zero counts as agreement. One zero and one non-zero counts as disagreement.
pub fn cross_validate(gpu: f32, cpu: f32) -> bool {
    if gpu == 0.0 && cpu == 0.0 {
        return true;
    }
    if gpu == 0.0 || cpu == 0.0 {
        return false;
    }
    gpu.signum() == cpu.signum()
}

/// Summary of cross-validation across an epoch.
#[derive(Debug, Clone)]
pub struct VerifySummary {
    pub total_tests: usize,
    pub agreements: usize,
    pub disagreements: Vec<VerifyResult>,
}

impl VerifySummary {
    pub fn new() -> Self {
        Self {
            total_tests: 0,
            agreements: 0,
            disagreements: Vec::new(),
        }
    }

    /// Record a single verify result.
    pub fn record(&mut self, result: VerifyResult) {
        self.total_tests += 1;
        if result.sign_agree {
            self.agreements += 1;
        } else {
            self.disagreements.push(result);
        }
    }

    /// Agreement rate (0.0 to 1.0).
    pub fn agreement_rate(&self) -> f32 {
        if self.total_tests == 0 {
            1.0
        } else {
            self.agreements as f32 / self.total_tests as f32
        }
    }

    /// Did all measurements agree?
    pub fn all_agree(&self) -> bool {
        self.disagreements.is_empty()
    }
}

impl Default for VerifySummary {
    fn default() -> Self {
        Self::new()
    }
}

/// Print cross-validation summary.
pub fn print_verify_summary(summary: &VerifySummary) {
    println!();
    println!("Cross-Validation (GPU vs CPU)");
    println!("{}", "-".repeat(50));
    println!(
        "Tests: {} | Agree: {} | Disagree: {} | Rate: {:.1}%",
        summary.total_tests,
        summary.agreements,
        summary.disagreements.len(),
        summary.agreement_rate() * 100.0,
    );

    if !summary.disagreements.is_empty() {
        println!();
        println!("Disagreements:");
        for d in &summary.disagreements {
            println!(
                "  '{}': GPU={:>+.4} CPU={:>+.4}",
                d.char_tested, d.gpu_c_diff, d.cpu_c_diff
            );
        }
    }

    if summary.all_agree() {
        println!("PASS: All measurements agree in sign.");
    } else {
        println!(
            "WARN: {} sign disagreements detected.",
            summary.disagreements.len()
        );
    }
}

// ────────────────────────────────────────────────────────────────
// Tests
// ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn make_row(epoch: usize, total: usize, c_diff: f32, accuracy: f32) -> EpochRow {
        EpochRow {
            epoch,
            total_epochs: total,
            c_diff,
            d_diff: c_diff * 0.5,
            accuracy,
            train_spikes: (epoch as u64 + 1) * 100,
            train_waves: epoch + 3,
            test_count: 50,
            cvr: c_diff * 0.8,
            total_neurons: 52000,
            epoch_secs: 2.5,
            elapsed_secs: (epoch as f32 + 1.0) * 2.5,
            weight_mean: 0.05,
            weight_std: 0.03,
            weight_min: 0.001,
            weight_max: 0.5,
            active_synapses: 7_200_000,
            total_synapses: 100_000_000,
            firing_rate: 0.12,
        }
    }

    // ── Duration Formatting Tests ──

    #[test]
    fn format_duration_seconds() {
        assert_eq!(format_duration(0.0), "0.0s");
        assert_eq!(format_duration(12.3), "12.3s");
        assert_eq!(format_duration(59.9), "59.9s");
    }

    #[test]
    fn format_duration_minutes() {
        assert_eq!(format_duration(60.0), "1m 0s");
        assert_eq!(format_duration(323.0), "5m 23s");
        assert_eq!(format_duration(3599.0), "59m 59s");
    }

    #[test]
    fn format_duration_hours() {
        assert_eq!(format_duration(3600.0), "1h 0m");
        assert_eq!(format_duration(8100.0), "2h 15m");
    }

    // ── Display Mode Tests ──

    #[test]
    fn display_mode_from_name_all_modes() {
        assert_eq!(DisplayMode::from_name("summary"), Some(DisplayMode::Summary));
        assert_eq!(DisplayMode::from_name("live"), Some(DisplayMode::Live));
        assert_eq!(DisplayMode::from_name("debug"), Some(DisplayMode::Debug));
        assert_eq!(DisplayMode::from_name("bogus"), None);
    }

    #[test]
    fn display_mode_default_is_live() {
        assert_eq!(DisplayMode::default(), DisplayMode::Live);
    }

    // ── Summary Display Tests ──

    #[test]
    fn summary_display_accumulates_rows_silently() {
        let mut display = ExperimentDisplay::new(DisplayMode::Summary);
        display.record_epoch(make_row(0, 3, 0.01, 0.25));
        display.record_epoch(make_row(1, 3, 0.05, 0.50));

        assert_eq!(display.rows().len(), 2);
        assert_eq!(display.c_diff_history.len(), 2);
        assert!((display.c_diff_history[0] - 0.01).abs() < f32::EPSILON);
        assert!((display.accuracy_history[1] - 0.50).abs() < f32::EPSILON);
    }

    #[test]
    fn summary_table_renders_without_panic() {
        let mut display = ExperimentDisplay::new(DisplayMode::Summary);
        for i in 0..5 {
            display.record_epoch(make_row(i, 5, 0.01 * (i as f32 + 1.0), 0.1 * (i as f32 + 1.0)));
        }
        display.print_summary_table();
    }

    // ── Sparkline Tests ──

    #[test]
    fn sparkline_empty_returns_empty() {
        assert_eq!(sparkline(&[], 10), "");
        assert_eq!(sparkline(&[1.0], 0), "");
    }

    #[test]
    fn sparkline_monotonic_uses_full_range() {
        let values: Vec<f32> = (0..8).map(|i| i as f32).collect();
        let s = sparkline(&values, 8);
        let chars: Vec<char> = s.chars().collect();
        assert_eq!(chars.len(), 8);
        assert_eq!(chars[0], '\u{2581}'); // lowest
        assert_eq!(chars[7], '\u{2588}'); // highest
    }

    #[test]
    fn sparkline_uniform_shows_middle() {
        let values = vec![5.0; 10];
        let s = sparkline(&values, 10);
        assert!(s.chars().all(|c| c == '\u{2584}')); // middle block
    }

    #[test]
    fn sparkline_downsamples_long_data() {
        let values: Vec<f32> = (0..100).map(|i| i as f32).collect();
        let s = sparkline(&values, 10);
        assert_eq!(s.chars().count(), 10);
    }

    // ── Generation Tests ──

    #[test]
    fn generation_result_full_text_includes_prompt() {
        let result = GenerationResult {
            prompt: "the ".into(),
            generated: vec!['c', 'a', 't'],
        };
        assert_eq!(result.full_text(), "the cat");
        assert_eq!(format!("{result}"), "cat");
    }

    #[test]
    fn generation_result_empty_generated() {
        let result = GenerationResult {
            prompt: "hello".into(),
            generated: vec![],
        };
        assert_eq!(result.full_text(), "hello");
        assert_eq!(format!("{result}"), "");
    }

    // ── Cross-Validation Tests ──

    #[test]
    fn cross_validate_same_sign_agrees() {
        assert!(cross_validate(0.1, 0.2));
        assert!(cross_validate(-0.1, -0.2));
        assert!(cross_validate(0.0, 0.0));
    }

    #[test]
    fn cross_validate_different_sign_disagrees() {
        assert!(!cross_validate(0.1, -0.2));
        assert!(!cross_validate(-0.1, 0.2));
        assert!(!cross_validate(0.0, 0.1));
        assert!(!cross_validate(0.1, 0.0));
    }

    #[test]
    fn verify_summary_tracks_agreements_and_disagreements() {
        let mut summary = VerifySummary::new();
        summary.record(VerifyResult {
            char_tested: 'a',
            gpu_c_diff: 0.1,
            cpu_c_diff: 0.15,
            sign_agree: true,
        });
        summary.record(VerifyResult {
            char_tested: 'b',
            gpu_c_diff: 0.05,
            cpu_c_diff: -0.02,
            sign_agree: false,
        });
        summary.record(VerifyResult {
            char_tested: 'c',
            gpu_c_diff: -0.1,
            cpu_c_diff: -0.05,
            sign_agree: true,
        });

        assert_eq!(summary.total_tests, 3);
        assert_eq!(summary.agreements, 2);
        assert_eq!(summary.disagreements.len(), 1);
        assert_eq!(summary.disagreements[0].char_tested, 'b');
        assert!(!summary.all_agree());
        assert!((summary.agreement_rate() - 2.0 / 3.0).abs() < 0.01);
    }

    #[test]
    fn verify_summary_all_agree_when_no_disagreements() {
        let mut summary = VerifySummary::new();
        summary.record(VerifyResult {
            char_tested: 'x',
            gpu_c_diff: 0.1,
            cpu_c_diff: 0.2,
            sign_agree: true,
        });
        assert!(summary.all_agree());
        assert!((summary.agreement_rate() - 1.0).abs() < f32::EPSILON);
    }

    // ── Weight Display Tests (Session C) ──

    #[test]
    fn weight_line_renders_without_panic() {
        ExperimentDisplay::print_weight_line(&WeightDisplay {
            mean: 0.042,
            std: 0.031,
            min: 0.001,
            max: 0.847,
            active: 7_200_000,
            total: 100_000_000,
            prev_mean: Some(0.040),
            prev_active_pct: Some(8.0),
        });
    }

    #[test]
    fn weight_line_zero_total_renders() {
        ExperimentDisplay::print_weight_line(&WeightDisplay {
            mean: 0.0,
            std: 0.0,
            min: 0.0,
            max: 0.0,
            active: 0,
            total: 0,
            prev_mean: None,
            prev_active_pct: None,
        });
    }

    // ── Chemistry Display Tests (Session C) ──

    #[test]
    fn chemistry_line_renders_without_panic() {
        ExperimentDisplay::print_chemistry_line(&ChemistryDisplay {
            dopamine: 0.12,
            norepinephrine: 0.31,
            acetylcholine: 1.0,
            serotonin: 0.0,
            teach_strength: 187.5,
            teach_max: 250.0,
            td_expected_reward: None,
        });
    }

    #[test]
    fn chemistry_line_all_zeros_renders() {
        ExperimentDisplay::print_chemistry_line(&ChemistryDisplay {
            dopamine: 0.0,
            norepinephrine: 0.0,
            acetylcholine: 0.0,
            serotonin: 0.0,
            teach_strength: 0.0,
            teach_max: 0.0,
            td_expected_reward: None,
        });
    }

    // ── Autonomy Display Tests (Session C) ──

    #[test]
    fn autonomy_line_renders_without_panic() {
        ExperimentDisplay::print_autonomy_line(&AutonomyDisplay {
            prune_source: "sigmoid".to_string(),
            grow_source: "median".to_string(),
            death_source: "p25".to_string(),
            birth_source: "mean".to_string(),
            wire_source: "0.50".to_string(),
            ne_mult_source: "2.00←NE/acc".to_string(),
            serotonin_mult_source: "0.70←sat/0".to_string(),
            profile_source: "neutral+drift".to_string(),
            prune_pct_source: "sigmoid(0.05)".to_string(),
            drift_rate_source: "0.01←|Δ|".to_string(),
            dist_cost_source: "p95→0.5".to_string(),
            wt_var_source: "0.01←std*0.1".to_string(),
            breakpoint_source: "std/3=0.003".to_string(),
            network_derived_count: 23,
            partially_derived_count: 2,
            total_params: 25,
        });
    }

    // ── EpochRow Weight Fields Tests (Session C) ──

    #[test]
    fn epoch_row_weight_fields_stored_in_display() {
        let mut display = ExperimentDisplay::new(DisplayMode::Summary);
        let row = make_row(0, 5, 0.01, 0.2);

        assert!((row.weight_mean - 0.05).abs() < f32::EPSILON);
        assert!((row.weight_std - 0.03).abs() < f32::EPSILON);
        assert!((row.weight_min - 0.001).abs() < f32::EPSILON);
        assert!((row.weight_max - 0.5).abs() < f32::EPSILON);
        assert_eq!(row.active_synapses, 7_200_000);
        assert_eq!(row.total_synapses, 100_000_000);
        assert!((row.firing_rate - 0.12).abs() < f32::EPSILON);

        display.record_epoch(row);
        assert_eq!(display.rows().len(), 1);
    }

    // ── Summary Table With Weights (Session C) ──

    #[test]
    fn summary_table_with_weights_renders_without_panic() {
        let mut display = ExperimentDisplay::new(DisplayMode::Summary);
        for i in 0..5 {
            let mut row = make_row(i, 5, 0.01 * (i as f32 + 1.0), 0.1 * (i as f32 + 1.0));
            // Simulate weight changes across epochs
            row.weight_mean = 0.05 + 0.001 * i as f32;
            row.active_synapses = 7_200_000 - (i as u64 * 100_000);
            display.record_epoch(row);
        }
        // Should print weight trend in summary without panic
        display.print_summary_table();
    }

    // ── Debug Mode With Weights (Session C) ──

    #[test]
    fn debug_mode_shows_weight_stats() {
        let mut display = ExperimentDisplay::new(DisplayMode::Debug);
        display.record_epoch(make_row(0, 3, 0.02, 0.1));
        // Should print weight stats in debug output without panic
    }
}
