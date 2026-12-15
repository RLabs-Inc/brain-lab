//! Adaptive parameter computation for free mode.
//!
//! In free mode, every threshold is derived from the network's current state.
//! These functions compute plasticity, neurogenesis, and weight statistics
//! from live network data each epoch.

use brain_core::{ChemicalProfile, NeurogenesisParams, PlasticityParams};

use crate::LabArgs;

// ────────────────────────────────────────────────────────────────
// Weight Statistics
// ────────────────────────────────────────────────────────────────

/// Statistics computed from a weight buffer's active (non-zero) weights.
#[derive(Debug, Clone)]
pub struct WeightStats {
    pub mean: f32,
    pub std: f32,
    pub min: f32,
    pub max: f32,
    pub median: f32,
    pub active_count: u64,
    pub total_count: u64,
}

impl WeightStats {
    /// Returns a zero-valued WeightStats for an empty or all-zero buffer.
    pub fn empty(total: u64) -> Self {
        Self {
            mean: 0.0,
            std: 0.0,
            min: 0.0,
            max: 0.0,
            median: 0.0,
            active_count: 0,
            total_count: total,
        }
    }
}

/// Compute weight statistics from a weight buffer.
///
/// Returns a `WeightStats` with mean, std, min, max, median of non-zero weights,
/// plus active and total counts. If no active weights exist, returns zeros.
pub fn compute_weight_stats(weights: &[f32]) -> WeightStats {
    let mut active: Vec<f32> = weights.iter().filter(|&&w| w > 0.0).copied().collect();
    let n = active.len();
    let total = weights.len() as u64;

    if n == 0 {
        return WeightStats::empty(total);
    }

    let sum: f64 = active.iter().map(|&w| w as f64).sum();
    let mean = (sum / n as f64) as f32;

    let var_sum: f64 = active.iter().map(|&w| {
        let d = w as f64 - mean as f64;
        d * d
    }).sum();
    let std = (var_sum / n as f64).sqrt() as f32;

    let min = active.iter().cloned().fold(f32::INFINITY, f32::min);
    let max = active.iter().cloned().fold(f32::NEG_INFINITY, f32::max);

    // Median requires sorted data
    active.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
    let median = if n.is_multiple_of(2) {
        (active[n / 2 - 1] + active[n / 2]) / 2.0
    } else {
        active[n / 2]
    };

    WeightStats {
        mean,
        std,
        min,
        max,
        median,
        active_count: n as u64,
        total_count: total,
    }
}

// ────────────────────────────────────────────────────────────────
// Continuous Prune Percentile (Session M: Parameter #10)
// ────────────────────────────────────────────────────────────────

/// Compute a continuous prune percentile from C_diff and its rolling std.
///
/// Replaces the old 3-tier system (2%/5%/10%) with a smooth sigmoid:
///   `sigmoid(-c_diff / c_diff_std) * 0.08 + 0.02`
///
/// Behavior:
/// - When C_diff is very negative relative to its std → prune aggressively (~10%)
/// - When C_diff is very positive relative to its std → prune gently (~2%)
/// - When C_diff is near zero → moderate pruning (~6%)
/// - Result is always in [0.02, 0.10] — safe range for structural plasticity
///
/// If `c_diff_std` is zero or near-zero, returns 0.05 (moderate default).
pub fn continuous_prune_percentile(c_diff: f32, c_diff_std: f32) -> f32 {
    // Guard: no variance → moderate default
    if c_diff_std < 1e-8 {
        return 0.05;
    }

    // Normalized signal: negative c_diff → positive input → higher sigmoid → more pruning
    let z = -c_diff / c_diff_std;
    let sigmoid = 1.0 / (1.0 + (-z).exp());

    // Map sigmoid [0,1] → [0.02, 0.10]
    sigmoid * 0.08 + 0.02
}

// ────────────────────────────────────────────────────────────────
// Adaptive Plasticity (Free Mode)
// ────────────────────────────────────────────────────────────────

/// Compute plasticity parameters from the network's own weight distribution.
///
/// In free mode, every threshold is derived from the network's current state:
/// - Prune percentile = continuous sigmoid of C_diff (Session M: param #10)
/// - Prune threshold = that percentile of active weights
/// - Growth initial weight = median × urgency factor (sparser network → stronger new weights)
/// - Density target = 1.0 (growth gate always open, co-activity controls growth)
/// - Distance max = f32::MAX (no hard cutoff, exponential cost still applies)
///
/// `recent_c_diff`: rolling average of recent C_diff values (None = no history → 5%)
/// `c_diff_std`: rolling std of C_diff history (None = no history → moderate)
///
/// `density`: active_synapses / total_synapses for this group (0.0–1.0)
///   - Growth weight scales with deficit: median × (1 + (1 - density))
///   - At 50% density → 1.5× median, at 10% density → 1.9× median
pub fn compute_adaptive_plasticity(
    weights: &[f32],
    recent_c_diff: Option<f32>,
    c_diff_std: Option<f32>,
    density: f32,
) -> PlasticityParams {
    let mut active: Vec<f32> = weights.iter().filter(|&&w| w > 0.0).copied().collect();
    active.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());

    let n = active.len();

    // Continuous prune percentile from C_diff signal (replaces 3-tier)
    let prune_pct = match (recent_c_diff, c_diff_std) {
        (Some(cd), Some(std)) => continuous_prune_percentile(cd, std),
        (Some(cd), None) => {
            // Fallback: no std available yet, use magnitude-based heuristic
            if cd < 0.0 { 0.10 } else if cd > 0.01 { 0.02 } else { 0.05 }
        }
        _ => 0.05, // No history → moderate default
    };
    let prune_idx = ((n as f32 * prune_pct) as usize).min(n.saturating_sub(1));
    let prune_thresh = if n > 20 { active[prune_idx] } else { 1e-6 };

    // Urgency-scaled growth weight: sparser network gets stronger new synapses
    let median_weight = if n > 0 { active[n / 2] } else { 0.1 };
    let urgency = (1.0 - density).clamp(0.0, 1.0);
    let growth_weight = median_weight * (1.0 + urgency);

    PlasticityParams {
        prune_weight_threshold: prune_thresh.max(1e-6),
        prune_percentile: prune_pct,
        growth_distance_max: f32::MAX,
        growth_initial_weight: growth_weight,
        density_target: 1.0,
        density_tolerance: 0.0,
        interval: 1,
    }
}

// ────────────────────────────────────────────────────────────────
// Adaptive Neurogenesis (Free Mode)
// ────────────────────────────────────────────────────────────────

/// Compute neurogenesis parameters from the network's own activity and connectivity.
///
/// In free mode, everything is network-derived:
/// - Birth threshold = mean regional activity (births where activity is above average)
/// - Max births/deaths = uncapped (pressure magnitude self-limits)
/// - Connections per newborn = mean connections per alive neuron
/// - Newborn weight = median active weight (same as structural plasticity)
/// - Outgoing ratio = mean(pre_trace) / (mean(pre_trace) + mean(post_trace))
pub fn compute_adaptive_neurogenesis(
    traces: &[f32],
    post_traces: &[f32],
    alive_count: usize,
    capacity: usize,
    weights: &[f32],
) -> NeurogenesisParams {
    let active_traces: Vec<f32> = traces.iter().filter(|&&t| t > 0.0).copied().collect();
    let mean_activity = if !active_traces.is_empty() {
        active_traces.iter().sum::<f32>() / active_traces.len() as f32
    } else {
        0.5
    };

    let mut active_weights: Vec<f32> = weights.iter().filter(|&&w| w > 0.0).copied().collect();
    active_weights.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
    let median_weight = if !active_weights.is_empty() {
        active_weights[active_weights.len() / 2]
    } else {
        0.1
    };

    let active_syn = active_weights.len();
    let cpn = if alive_count > 0 { active_syn / alive_count } else { 10 };

    // Death fitness: weight_threshold = p25 of active weights (bottom quartile is "weak")
    let weight_threshold = if active_weights.len() > 4 {
        active_weights[active_weights.len() / 4]
    } else {
        0.3 // fallback
    };

    // Death fitness: min_connection_count from weight distribution percentile (Session Q)
    let min_connection_count = adapt_min_connection_count(&active_weights, cpn);

    // Adaptive wire ratio: regions with more outgoing activity need more outgoing connections
    // Session Q: removed clamp(0.1, 0.9) → natural [0.0, 1.0] bounds
    let mean_pre = if !active_traces.is_empty() {
        active_traces.iter().sum::<f32>() / active_traces.len() as f32
    } else {
        1.0
    };
    let active_post: Vec<f32> = post_traces.iter().filter(|&&t| t > 0.0).copied().collect();
    let mean_post = if !active_post.is_empty() {
        active_post.iter().sum::<f32>() / active_post.len() as f32
    } else {
        1.0
    };
    let outgoing_ratio = if mean_pre + mean_post > 0.0 {
        mean_pre / (mean_pre + mean_post)
    } else {
        0.5
    };

    NeurogenesisParams {
        birth_threshold: mean_activity,
        death_percentile: mean_activity,
        max_births_per_step: (capacity.saturating_sub(alive_count)) as u32,
        max_deaths_per_step: alive_count as u32,
        newborn_max_distance: f32::MAX,
        newborn_initial_weight: median_weight,
        connections_per_newborn: cpn.max(1) as u32,
        interval: 1,
        weight_threshold,
        min_connection_count,
        outgoing_ratio,
    }
}

// ────────────────────────────────────────────────────────────────
// Chemical Profile Drift
// ────────────────────────────────────────────────────────────────

/// Compute the rolling standard deviation of C_diff history.
///
/// Used to derive adaptive breakpoints: `threshold = rolling_std / 3.0`
/// (Session M: parameter #12). Returns 0.0 for empty or single-element history.
pub fn rolling_c_diff_std(history: &[f32]) -> f32 {
    let n = history.len();
    if n < 2 {
        return 0.0;
    }

    let mean = history.iter().sum::<f32>() / n as f32;
    let var = history.iter().map(|&x| {
        let d = x - mean;
        d * d
    }).sum::<f32>() / n as f32;

    var.sqrt()
}

/// Compute the scaled drift rate from C_diff delta magnitude.
///
/// Replaces the fixed 0.01 drift rate with a magnitude-proportional rate:
///   `drift_rate = (|c_diff_delta| * 10.0).min(0.05)`
///
/// (Session M: parameter #11)
///
/// Behavior:
/// - Small delta (0.001) → drift rate 0.01 (same as old fixed rate)
/// - Medium delta (0.003) → drift rate 0.03
/// - Large delta (0.01+) → drift rate 0.05 (capped)
/// - Zero/tiny delta → returns 0.0 (no drift)
pub fn scaled_drift_rate(c_diff_delta: f32) -> f32 {
    let magnitude = c_diff_delta.abs();
    if magnitude < 0.0005 {
        return 0.0; // Below noise floor → no drift
    }
    (magnitude * 10.0).min(0.05)
}

/// Drift chemical profiles based on C_diff improvement.
///
/// The drift magnitude is now proportional to `|c_diff_delta|` (Session M: param #11),
/// replacing the old fixed 0.01 rate. Direction: positive delta → amplify dominant
/// chemical, negative → dampen.
///
/// All scales clamped to [0.05, 2.0] to prevent collapse or explosion.
pub fn drift_chemical_profiles(profiles: &mut [ChemicalProfile], c_diff_delta: f32) {
    let rate = scaled_drift_rate(c_diff_delta);
    if rate == 0.0 {
        return; // Stable: no drift
    }

    let drift = if c_diff_delta > 0.0 {
        rate  // Amplify: things are working
    } else {
        -rate // Dampen: things aren't working
    };

    for profile in profiles.iter_mut() {
        // Find the dominant chemical (highest scale)
        let scales = [
            profile.dopamine_scale,
            profile.ne_scale,
            profile.ach_scale,
            profile.serotonin_scale,
        ];
        let max_idx = scales
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(i, _)| i)
            .unwrap_or(0);

        // Apply drift to dominant chemical
        let target = match max_idx {
            0 => &mut profile.dopamine_scale,
            1 => &mut profile.ne_scale,
            2 => &mut profile.ach_scale,
            _ => &mut profile.serotonin_scale,
        };
        *target = (*target + drift).clamp(0.05, 2.0);
    }
}

// ────────────────────────────────────────────────────────────────
// Adaptive Distance Cost (Session M: Parameter #13)
// ────────────────────────────────────────────────────────────────

/// Compute adaptive distance cost from p95 of active synapse distances.
///
/// Replaces the fixed `3.0 / growth_distance_max` formula. Instead of using
/// a theoretical maximum distance, uses the actual 95th percentile of
/// existing synapse distances as the "effective max" for the exponential
/// decay formula: `growth_probability = exp(-distance_cost * distance)`.
///
/// At p95, probability ≈ 5% (matching the old formula's intent at max_dist).
///
/// Returns 0.0 if no distance data available (growth is distance-blind).
pub fn adaptive_distance_cost(distances: &[f32]) -> f32 {
    let mut active: Vec<f32> = distances.iter().filter(|&&d| d > 0.0).copied().collect();
    if active.is_empty() {
        return 0.0;
    }

    active.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
    let p95_idx = (active.len() as f32 * 0.95) as usize;
    let p95_idx = p95_idx.min(active.len() - 1);
    let p95_dist = active[p95_idx];

    if p95_dist <= 0.0 {
        return 0.0;
    }

    // At p95 distance, growth probability = exp(-cost * p95) ≈ 5%
    // -ln(0.05) ≈ 3.0, so cost = 3.0 / p95
    3.0 / p95_dist
}

// ────────────────────────────────────────────────────────────────
// Adaptive Weight Variance (Session M: Parameter #14)
// ────────────────────────────────────────────────────────────────

/// Compute adaptive weight variance for new synapse growth.
///
/// Replaces the fixed `0.01` variance with `std(active_weights) * 0.1`.
/// This means new synapses are born with variance proportional to the
/// existing weight distribution — networks with diverse weights get
/// more diverse new weights, tight distributions get tight new weights.
///
/// Returns 0.01 (old default) when no active weights or std is zero.
pub fn adaptive_weight_variance(weight_stats: &WeightStats) -> f32 {
    if weight_stats.active_count == 0 || weight_stats.std <= 0.0 {
        return 0.01; // fallback to old default
    }
    (weight_stats.std * 0.1).max(0.001) // floor at 0.001 to avoid degenerate zero-variance
}

// ────────────────────────────────────────────────────────────────
// Adaptive Chemical Multipliers
// ────────────────────────────────────────────────────────────────

/// Adapt the norepinephrine multiplier based on NE-accuracy correlation.
///
/// The NE multiplier controls how much norepinephrine amplifies learning
/// in the modulation formula: `(1 + ne * ne_multiplier)`.
///
/// When high NE correlates with accuracy improvement (positive `accuracy_delta`),
/// increase the multiplier — NE is helping. When NE is high but accuracy drops,
/// decrease — NE is hurting. Asymmetric rates: increase +0.05, decrease -0.02
/// (bias toward keeping amplification, since NE novelty signals are valuable).
///
/// Clamped to [0.5, 5.0]: below 0.5 NE has almost no effect; above 5.0
/// a single NE=1.0 event gives 6x amplification which destabilizes.
pub fn adapt_ne_multiplier(current: f32, ne_level: f32, accuracy_delta: f32) -> f32 {
    // Only adapt when NE is meaningful (above noise floor)
    if ne_level < 0.05 {
        return current;
    }

    let adjustment = if accuracy_delta > 0.0 {
        0.05 // NE correlates with improvement → amplify
    } else if accuracy_delta < 0.0 {
        -0.02 // NE correlates with decline → dampen
    } else {
        0.0
    };

    (current + adjustment).clamp(0.5, 5.0)
}

/// Adapt the serotonin multiplier based on satisfaction frequency.
///
/// The serotonin multiplier controls dampening in the modulation formula:
/// `(1 - serotonin * serotonin_multiplier)`.
///
/// `satisfaction_count`: epochs (in a recent window) where serotonin > 0.
/// `window_size`: total epochs in the window.
///
/// If satisfaction is rare (< 20% of epochs), increase the multiplier so that
/// when satisfaction DOES occur, its dampening effect is stronger — the network
/// takes the hint more seriously. If satisfaction is frequent (> 50%), decrease —
/// too much dampening stalls learning. Asymmetric: +0.03 / -0.02.
///
/// Clamped to [0.1, 1.5]: below 0.1 serotonin has no effect; above 1.5
/// a serotonin=1.0 event gives negative modulation (1 - 1.5 = -0.5) which inverts
/// the reward signal — dangerous.
pub fn adapt_serotonin_multiplier(
    current: f32,
    satisfaction_count: usize,
    window_size: usize,
) -> f32 {
    if window_size == 0 {
        return current;
    }

    let rate = satisfaction_count as f32 / window_size as f32;

    let adjustment = if rate < 0.2 {
        0.03 // Satisfaction rare → make it count more
    } else if rate > 0.5 {
        -0.02 // Satisfaction too frequent → reduce dampening
    } else {
        0.0 // Healthy range — no change
    };

    (current + adjustment).clamp(0.1, 1.5)
}

// ────────────────────────────────────────────────────────────────
// Adaptive TD Alpha (Session N: Parameter #15)
// ────────────────────────────────────────────────────────────────

/// Compute adaptive TD learning rate (alpha) from C_diff volatility.
///
/// Replaces the fixed `0.02` alpha. When C_diff is volatile (high rolling std),
/// the network is in a rapidly changing regime and needs a faster-tracking
/// baseline. When C_diff is stable, a slower alpha prevents noise from
/// corrupting the expected reward estimate.
///
/// Formula: `alpha = base_alpha * (1 + volatility)` clamped to [0.005, 0.1]
/// where `volatility = rolling_std(last_20_c_diff_values)`.
///
/// - Stable network (std ≈ 0) → alpha ≈ 0.02 (same as old default)
/// - Moderate volatility (std ≈ 0.05) → alpha ≈ 0.03
/// - High volatility (std ≈ 0.2) → alpha ≈ 0.06
/// - Extreme volatility → capped at 0.1
pub fn adaptive_td_alpha(c_diff_history: &[f32]) -> f32 {
    let base_alpha = 0.02;

    let volatility = rolling_c_diff_std(c_diff_history);
    (base_alpha * (1.0 + volatility * 5.0)).clamp(0.005, 0.1)
}

// ────────────────────────────────────────────────────────────────
// Adaptive TD Error Window (Session N: Parameter #16)
// ────────────────────────────────────────────────────────────────

/// Compute adaptive TD error history window size from epoch duration.
///
/// Replaces the fixed window of 50. Longer epochs (bigger networks, more data)
/// produce fewer epochs per unit time, so the window should be smaller to
/// remain responsive. Shorter epochs can afford a longer window for stability.
///
/// Formula: `window = (50 * epoch_timescale).round()` clamped to [20, 200]
/// where `epoch_timescale = baseline_secs / avg_epoch_secs` (inverse: fast epochs → larger window).
///
/// Baseline is 5.0 seconds (typical for 50K neuron networks).
///
/// - 5s epochs → window = 50 (same as old default)
/// - 1s epochs → window = 200 (capped, fast epochs can store more)
/// - 25s epochs → window = 20 (minimum, slow epochs need fewer samples)
pub fn adaptive_td_error_window(avg_epoch_secs: f32) -> usize {
    if avg_epoch_secs <= 0.0 {
        return 50; // fallback to default
    }
    let baseline_secs = 5.0;
    let timescale = baseline_secs / avg_epoch_secs;
    (50.0 * timescale).round().clamp(20.0, 200.0) as usize
}

// ────────────────────────────────────────────────────────────────
// Adaptive Surprise Min History (Session N: Parameter #17)
// ────────────────────────────────────────────────────────────────

/// Compute adaptive minimum history length before surprise threshold adapts.
///
/// Replaces the fixed `10` minimum. When the network has a higher effective
/// learning rate (fast synaptic changes), the error distribution shifts
/// quickly and we need fewer samples to get a representative picture.
/// When learning is slow, we need more samples for statistical stability.
///
/// `td_alpha`: current TD learning rate (adaptive from parameter #15)
/// `base_alpha`: the default TD alpha (0.02)
///
/// Formula: `min_hist = (10 * base_alpha / td_alpha).round()` clamped to [5, 50]
///
/// - Default alpha (0.02) → min_hist = 10 (same as old default)
/// - Fast alpha (0.04) → min_hist = 5 (learning fast, fewer samples needed)
/// - Slow alpha (0.01) → min_hist = 20 (learning slow, more samples for stability)
pub fn adaptive_surprise_min_history(td_alpha: f32) -> usize {
    let base_alpha = 0.02;
    if td_alpha <= 0.0 {
        return 10; // fallback
    }
    (10.0 * base_alpha / td_alpha).round().clamp(5.0, 50.0) as usize
}

// ────────────────────────────────────────────────────────────────
// Adaptive Satisfaction Floor (Session N: Parameter #18)
// ────────────────────────────────────────────────────────────────

/// Compute adaptive satisfaction floor from actual C_diff performance data.
///
/// Replaces the fixed `2.0 / vocab_size` satisfaction floor. Instead of using
/// a hardcoded numerator, uses the mean C_diff observed when the network is
/// performing well (accuracy > 50%). This grounds the satisfaction threshold
/// in what the network has actually achieved, not an arbitrary constant.
///
/// When the network consistently achieves C_diff of 0.15 during good epochs,
/// the satisfaction floor becomes 0.15 — serotonin fires when expected reward
/// reaches a level the network has demonstrably achieved.
///
/// Returns `2.0 / vocab_size` as fallback when no performance data is available.
pub fn adaptive_satisfaction_floor(
    c_diff_when_accurate: &[f32],
    vocab_size: usize,
) -> f32 {
    if c_diff_when_accurate.is_empty() || vocab_size == 0 {
        return if vocab_size > 0 {
            2.0 / vocab_size as f32
        } else {
            0.3 // absolute fallback
        };
    }

    let mean = c_diff_when_accurate.iter().sum::<f32>() / c_diff_when_accurate.len() as f32;
    // Clamp to reasonable range: at least chance level, at most near-perfect
    mean.clamp(1.0 / vocab_size as f32, 0.8)
}

// ────────────────────────────────────────────────────────────────
// Adaptive IO Size Ratio (Session N: Parameter #19)
// ────────────────────────────────────────────────────────────────

/// Compute adaptive IO size ratio from vocab/middle relationship.
///
/// Replaces the fixed `0.2` (20%) of middle neurons used for IO. The optimal
/// ratio depends on how many distinct characters need to be represented in the
/// IO layer relative to the total network capacity.
///
/// Formula: `ratio = (vocab_size * 2.0 / middle).clamp(0.05, 0.4)`
///
/// Intuition: each character needs enough neurons for a distinguishable pattern.
/// With 22 chars and 50K neurons, `22 * 2 / 50000 = 0.00088` → clamped to 0.05.
/// With 100 chars and 5K neurons, `100 * 2 / 5000 = 0.04` → clamped to 0.05.
/// With 26 chars and 500 neurons, `26 * 2 / 500 = 0.104` → 10.4% of brain for IO.
///
/// The `* 2.0` factor provides headroom for encoding patterns to be sufficiently
/// distinct (each char gets ~2× minimum needed neurons).
pub fn adaptive_io_ratio(vocab_size: usize, middle: usize) -> f32 {
    if middle == 0 {
        return 0.2; // fallback to old default
    }
    (vocab_size as f32 * 2.0 / middle as f32).clamp(0.05, 0.4)
}

// ────────────────────────────────────────────────────────────────
// Adaptive NPT Minimum (Session N: Parameter #20)
// ────────────────────────────────────────────────────────────────

/// Compute adaptive minimum neurons-per-token from vocabulary size.
///
/// Replaces the fixed `100` minimum for npt. The minimum number of neurons
/// needed per token depends on the vocabulary: more characters need fewer
/// neurons per character (patterns can be sparser since there's more total IO),
/// while fewer characters with more neurons per token gives better signal.
///
/// Formula: `min_npt = (vocab_size * 3).max(50)`
///
/// - 3 chars → min_npt = 50 (floor, smallest meaningful pattern)
/// - 10 chars → min_npt = 50 (floor still applies)
/// - 22 chars → min_npt = 66
/// - 50 chars → min_npt = 150
/// - 100 chars → min_npt = 300
///
/// The `* 3` factor ensures each token gets at least 3× the bare minimum
/// for a distinguishable activation pattern.
pub fn adaptive_npt_minimum(vocab_size: usize) -> usize {
    (vocab_size * 3).max(50)
}

// ────────────────────────────────────────────────────────────────
// Adaptive STDP a_plus (Session O: Parameter #21)
// ────────────────────────────────────────────────────────────────

/// Compute adaptive STDP LTP rate from current weight distribution.
///
/// Adjusts a_plus to maintain a target weight distribution mean:
/// - If mean weight is drifting up (above target): decrease a_plus
/// - If mean weight is drifting down (below target): increase a_plus
///
/// Formula: `a_plus = base * (target_mean / current_mean).clamp(0.5, 2.0)`
///
/// `base` is 0.01 (the biological default from literature).
/// `target_mean` is the desired equilibrium — typically the initial weight (0.1).
///
/// Returns value in [0.005, 0.02] — safe range for STDP stability.
pub fn adapt_stdp_a_plus(weight_stats: &WeightStats, target_mean: f32) -> f32 {
    let base = 0.01_f32;

    if weight_stats.active_count == 0 || weight_stats.mean < 1e-8 {
        return base;
    }

    let ratio = (target_mean / weight_stats.mean).clamp(0.5, 2.0);
    base * ratio
}

// ────────────────────────────────────────────────────────────────
// Adaptive STDP a_minus (Session O: Parameter #22)
// ────────────────────────────────────────────────────────────────

/// Compute adaptive STDP LTD rate tracking a_plus with an adaptive ratio.
///
/// Maintains E/I balance by adjusting the a_minus/a_plus ratio based on
/// the fraction of excitatory synapses in the network:
/// - More excitatory → higher ratio (more depression to compensate)
/// - More inhibitory → lower ratio (less depression needed)
///
/// Formula: `a_minus = a_plus * 1.2 * excitatory_fraction`
///
/// The base ratio 1.2 comes from the original hardcoded 0.012/0.01 = 1.2.
/// `excitatory_fraction` is active_excitatory / total_active (0.0–1.0).
///
/// When `excitatory_fraction` is unknown, pass 1.0 to get the default ratio.
pub fn adapt_stdp_a_minus(a_plus: f32, excitatory_fraction: f32) -> f32 {
    let ratio = 1.2 * excitatory_fraction.clamp(0.5, 1.5);
    a_plus * ratio
}

// ────────────────────────────────────────────────────────────────
// Adaptive Eligibility Decay (Session O: Parameter #23)
// ────────────────────────────────────────────────────────────────

/// Compute adaptive eligibility decay from task context length.
///
/// Eligibility traces need to persist long enough for reward signals to
/// arrive and reinforce the correct synapses. Longer sequences need
/// slower decay (higher values) so traces survive across more timesteps.
///
/// Formula: `elig_decay = 1.0 - (1.0 / context_length).clamp(0.01, 0.2)`
///
/// - context_length=5 → elig_decay = 0.80 (fast decay, short memory)
/// - context_length=10 → elig_decay = 0.90
/// - context_length=20 → elig_decay = 0.95
/// - context_length=100 → elig_decay = 0.99 (slow decay, long memory)
///
/// Result is clamped to [0.80, 0.99] for numerical stability.
pub fn adapt_elig_decay(context_length: usize) -> f32 {
    if context_length == 0 {
        return 0.95; // safe default
    }
    let decay_rate = (1.0_f32 / context_length as f32).clamp(0.01, 0.2);
    1.0 - decay_rate
}

// ────────────────────────────────────────────────────────────────
// Adaptive Initial Weights (Session O: Parameter #24)
// ────────────────────────────────────────────────────────────────

/// Compute adaptive initial synapse weight from fan-in (Xavier initialization).
///
/// Standard neural network initialization: weights scale with 1/sqrt(fan_in)
/// to maintain activation variance across layers regardless of width.
///
/// `fan_in = pre_population_size * connection_probability`
///
/// Result is clamped to [0.01, 0.5] for biological plausibility.
pub fn adapt_initial_weights(pre_size: usize, conn_prob: f32) -> f32 {
    let fan_in = (pre_size as f32 * conn_prob).max(1.0);
    (1.0 / fan_in.sqrt()).clamp(0.01, 0.5)
}

// ────────────────────────────────────────────────────────────────
// Adaptive Connection Probability (Session O: Parameter #25)
// ────────────────────────────────────────────────────────────────

/// Compute adaptive connection probability from target activation density.
///
/// Each post-synaptic neuron needs enough incoming connections so that
/// when `target_activation` fraction of pre-neurons fire, the summed
/// current crosses threshold.
///
/// Formula: `prob = target_activation / (mean_weight * pre_size)`
///
/// `target_activation` is the desired fraction of active input (typically 0.1).
/// `mean_weight` is the expected initial weight (from adapt_initial_weights).
/// `pre_size` is the pre-synaptic population size.
///
/// Result is clamped to [0.01, 0.3] — too dense wastes memory, too sparse
/// prevents signal propagation.
pub fn adapt_conn_prob(target_activation: f32, mean_weight: f32, pre_size: usize) -> f32 {
    if pre_size == 0 || mean_weight < 1e-8 {
        return 0.05; // safe default
    }
    (target_activation / (mean_weight * pre_size as f32)).clamp(0.01, 0.3)
}

// ────────────────────────────────────────────────────────────────
// Adaptive Middle Population Noise (Session O: Parameter #26)
// ────────────────────────────────────────────────────────────────

/// Compute adaptive Izhikevich parameter noise from weight distribution.
///
/// More weight variance → more neuron heterogeneity → better diversity of
/// firing patterns. This creates a positive feedback loop where the network
/// develops diverse representations.
///
/// Formula: `noise = weight_std * 2.0`, clamped to [0.01, 0.3]
///
/// - Tight weights (std~0.01) → noise~0.02 (nearly homogeneous)
/// - Moderate weights (std~0.05) → noise~0.10 (standard heterogeneity)
/// - Spread weights (std~0.15) → noise~0.30 (maximum heterogeneity)
///
/// At build time (no weight stats yet), pass a WeightStats with the planned
/// initial weight as std to get a reasonable starting noise.
pub fn adapt_middle_noise(weight_stats: &WeightStats) -> f32 {
    if weight_stats.active_count == 0 {
        return 0.1; // fallback to old default
    }
    (weight_stats.std * 2.0).clamp(0.01, 0.3)
}

// ────────────────────────────────────────────────────────────────
// Adaptive STP tau_f (Session P: Parameter #27)
// ────────────────────────────────────────────────────────────────

/// Compute adaptive STP facilitation time constant from mean inter-spike interval.
///
/// Facilitation recovery should scale with the network's natural firing rhythm.
/// Faster-firing networks need shorter facilitation windows; slower networks
/// need longer windows to capture meaningful temporal correlations.
///
/// Formula: `tau_f = mean_isi * 3.0` (recovery ~3× the average firing interval)
///
/// `mean_isi` is estimated from firing rate: `1000.0 / firing_rate` (ms).
/// If firing rate is zero or very low, returns the default 1500.0 ms.
///
/// Result clamped to [500, 5000] ms — below 500 facilitation decays too fast
/// to accumulate; above 5000 it persists unrealistically long.
pub fn adapt_stp_tau_f(firing_rate: f32) -> f32 {
    if firing_rate < 0.001 {
        return 1500.0; // default: no meaningful firing data
    }
    let mean_isi_ms = 1000.0 / firing_rate;
    (mean_isi_ms * 3.0).clamp(500.0, 5000.0)
}

// ────────────────────────────────────────────────────────────────
// Adaptive STP tau_d (Session P: Parameter #28)
// ────────────────────────────────────────────────────────────────

/// Compute adaptive STP depression time constant from tau_f.
///
/// Maintains a biologically plausible ratio between facilitation and depression
/// recovery. Depression should recover faster than facilitation (tau_d < tau_f)
/// so that brief pauses restore vesicles while facilitation persists longer.
///
/// Formula: `tau_d = tau_f / 7.5`
///
/// The 7.5 ratio comes from typical cortical values: tau_f=1500ms, tau_d=200ms
/// → ratio = 7.5. This preserves the balance across different firing regimes.
///
/// Result clamped to [50, 1000] ms.
pub fn adapt_stp_tau_d(tau_f: f32) -> f32 {
    (tau_f / 7.5).clamp(50.0, 1000.0)
}

// ────────────────────────────────────────────────────────────────
// Adaptive STP u_base (Session P: Parameter #29)
// ────────────────────────────────────────────────────────────────

/// Compute adaptive STP base release probability from firing rate statistics.
///
/// Higher firing rates indicate the network needs more vesicle release per spike
/// to maintain effective transmission. Lower rates allow more conservative release.
///
/// `firing_rate`: spikes per neuron per wave (from epoch statistics)
/// `target_rate`: desired baseline firing rate (typically 0.1 = 10% of neurons active)
///
/// Formula: `u_base = (firing_rate / target_rate).clamp(0.05, 0.5)`
///
/// - Low firing (rate << target) → u_base → 0.05 (conserve vesicles)
/// - Normal firing (rate ≈ target) → u_base ≈ target-tracking
/// - High firing (rate >> target) → u_base → 0.5 (maximum release)
pub fn adapt_stp_u_base(firing_rate: f32, target_rate: f32) -> f32 {
    if target_rate < 1e-8 {
        return 0.2; // default
    }
    (firing_rate / target_rate).clamp(0.05, 0.5)
}

// ────────────────────────────────────────────────────────────────
// Adaptive Theta Frequency (Session P: Parameter #30)
// ────────────────────────────────────────────────────────────────

/// Compute adaptive theta frequency from task temporal structure.
///
/// Theta oscillations should complete one cycle per context window — the idea
/// is that theta phases organize sequential processing of input tokens.
///
/// `context_length`: number of characters in the training text
/// `dt`: simulation timestep in seconds (typically 0.001 = 1ms)
/// `waves_per_step`: average waves per injection (how many cascade steps per token)
///
/// Formula: `theta_freq = 1.0 / (context_length * waves_per_step * dt)`
///
/// This gives one full theta cycle spanning the entire context, so that
/// different tokens map to different theta phases.
///
/// Result clamped to [3.0, 12.0] Hz — physiological theta range.
pub fn adapt_theta_freq(context_length: usize, waves_per_step: f32, dt: f32) -> f32 {
    if context_length == 0 || dt <= 0.0 || waves_per_step <= 0.0 {
        return 7.0; // default
    }
    let cycle_time_s = context_length as f32 * waves_per_step * dt;
    (1.0 / cycle_time_s).clamp(3.0, 12.0)
}

// ────────────────────────────────────────────────────────────────
// Adaptive Gamma Frequency (Session P: Parameter #31)
// ────────────────────────────────────────────────────────────────

/// Compute adaptive gamma frequency from gamma-accuracy correlation.
///
/// Tracks whether gamma oscillations help or hurt learning. When high gamma
/// correlates with accuracy improvement, increase gamma frequency to sharpen
/// temporal precision. When it hurts, decrease to relax timing constraints.
///
/// `base_gamma`: starting gamma frequency (40.0 Hz default)
/// `correlation`: rolling correlation between gamma activity and accuracy delta.
///   Positive = gamma helps, negative = gamma hurts. Range approx [-1, 1].
///
/// Formula: `gamma_freq = base_gamma * (1.0 + correlation * 0.5)`
///
/// - Strong positive correlation (0.8) → gamma = 40 * 1.4 = 56 Hz
/// - No correlation (0.0) → gamma = 40 Hz (unchanged)
/// - Negative correlation (-0.5) → gamma = 40 * 0.75 = 30 Hz
///
/// Result clamped to [20, 80] Hz — below 20 isn't gamma, above 80 is biologically extreme.
pub fn adapt_gamma_freq(base_gamma: f32, correlation: f32) -> f32 {
    (base_gamma * (1.0 + correlation * 0.5)).clamp(20.0, 80.0)
}

// ────────────────────────────────────────────────────────────────
// Adaptive Gap Junction Rates (Session P: Parameter #32)
// ────────────────────────────────────────────────────────────────

/// Compute adaptive gap junction plasticity rates from network synchrony.
///
/// Gap junctions strengthen when neurons fire synchronously and weaken when
/// they fire independently. The plasticity rates should reflect how much
/// synchrony the network currently exhibits:
///
/// High synchrony → strengthen gLTP (reward correlated firing), reduce gLTD
/// Low synchrony → strengthen gLTD (prune unused junctions), reduce gLTP
///
/// `synchrony`: fraction of neuron pairs that fire within 1 timestep of each other.
///   Estimated from firing rate as `firing_rate.powi(2)` (probability of coincident firing).
///   Range [0.0, 1.0], typically very small.
///
/// Returns `(gj_ltp_rate, gj_ltd_rate, gj_burst_threshold)`.
///
/// Rates clamped to [0.0001, 0.01] for stability.
/// Burst threshold tracks inversely with synchrony: high sync → lower threshold
/// (easier to detect bursts), low sync → higher threshold (more conservative).
pub fn adapt_gj_rates(synchrony: f32) -> (f32, f32, f32) {
    let sync = synchrony.clamp(0.0, 1.0);

    // Base rates: 0.001 (ltp), 0.005 (ltd) — from GpuNetwork defaults
    // Scale LTP up with synchrony, LTD down (and vice versa)
    let ltp_rate = (0.001 * (1.0 + sync * 5.0)).clamp(0.0001, 0.01);
    let ltd_rate = (0.005 * (1.0 - sync * 2.0)).clamp(0.0001, 0.01);

    // Burst threshold: lower when synchrony is high (easier to trigger depression)
    let threshold = (0.5 * (1.0 - sync * 0.5)).clamp(0.2, 0.8);

    (ltp_rate, ltd_rate, threshold)
}

// ────────────────────────────────────────────────────────────────
// Session Q: Metal Kernel Liberation — Adaptive Functions
// ────────────────────────────────────────────────────────────────

// Adaptive Grid Size (Session Q: Parameter #33)
// GRID_SIZE was hardcoded as #define 8 in neurogenesis.metal.
// Now scales with cube root of alive neurons: denser networks get finer grids.

/// Compute adaptive grid size from alive neuron count.
///
/// Formula: `cbrt(alive_count).clamp(4, 16)`
/// - 64 neurons → grid 4 (4³=64 cells, 1 per cell)
/// - 512 neurons → grid 8 (original default)
/// - 4096 neurons → grid 16 (maximum)
/// - 50K neurons → grid 16 (capped at max)
pub fn adapt_grid_size(alive_count: usize) -> u32 {
    ((alive_count as f64).cbrt() as u32).clamp(4, 16)
}

// Adaptive Death Pressure Combination Mode (Session Q: Parameter #34)
// Previously hardcoded as max(weak, few) in finalize_death_pressure.
// Now the network chooses based on accuracy trajectory.

/// Select death pressure combination mode from accuracy trajectory.
///
/// Returns: 0=max (default), 1=product (strict), 2=average (balanced)
/// - Accuracy improving → mode 2 (average, less aggressive culling)
/// - Accuracy declining → mode 1 (product, more aggressive culling)
/// - Stable or early → mode 0 (max, original behavior)
pub fn adapt_death_pressure_mode(accuracy: f32, accuracy_prev: f32) -> u32 {
    let delta = accuracy - accuracy_prev;
    if delta > 0.01 {
        2 // Improving → balanced (don't disrupt what's working)
    } else if delta < -0.01 {
        1 // Declining → strict (aggressively remove dead weight)
    } else {
        0 // Stable → original max behavior
    }
}

// Adaptive Growth Threshold Activity Weight (Session Q: Parameter #35)
// Previously hardcoded as (pre + post) / 2 in compute_growth_threshold.
// Now weighted by relative activity: weight toward whichever side is more active.

/// Compute growth threshold activity weight from pre/post trace means.
///
/// Returns weight ∈ [0, 1] where:
/// - 0.5 = equal weighting (original behavior)
/// - >0.5 = bias toward pre activity (grow more where pre neurons fire)
/// - <0.5 = bias toward post activity (grow more where post neurons fire)
///
/// Formula: `mean_pre / (mean_pre + mean_post)`
pub fn adapt_growth_activity_weight(mean_pre: f32, mean_post: f32) -> f32 {
    let total = mean_pre + mean_post;
    if total > 0.0 {
        (mean_pre / total).clamp(0.0, 1.0)
    } else {
        0.5 // fallback: equal weighting
    }
}

// Adaptive Birth Sigmoid K (Session Q: Parameter #36)
// Previously birth probability was linear: min(pressure, 1.0).
// Now uses sigmoid: 1 / (1 + exp(-k * (pressure - 0.5)))
// k adapts based on birth effectiveness.

/// Compute adaptive birth sigmoid steepness from birth effectiveness.
///
/// `born_last`: neurons born in the last neurogenesis cycle
/// `alive_count`: current alive count
/// `capacity`: maximum population capacity
///
/// Returns k ∈ [1.0, 12.0] where:
/// - k=1 → gentle sigmoid (nearly linear, more births)
/// - k=12 → steep sigmoid (only high-pressure cells birth)
/// - Increases when network is near capacity (be selective)
/// - Decreases when network has room (encourage growth)
pub fn adapt_birth_sigmoid_k(alive_count: usize, capacity: usize) -> f32 {
    let occupancy = alive_count as f32 / capacity as f32;
    // Low occupancy → gentle sigmoid (k~2, encourage births)
    // High occupancy → steep sigmoid (k~10, be selective)
    (occupancy * 10.0 + 1.0).clamp(1.0, 12.0)
}

// Adaptive Outgoing Ratio (Session Q: Parameter #37)
// Previously clamped to [0.1, 0.9] in compute_adaptive_neurogenesis.
// Now uses natural [0.0, 1.0] bounds — network decides directionality.
// (Change applied directly in compute_adaptive_neurogenesis below)

// Adaptive Min Connection Count (Session Q: Parameter #38)
// Previously `active_syn / alive * 0.1` with hardcoded 0.1 multiplier.
// Now uses p10 of weight distribution as a proxy for minimum meaningful
// connection strength, making it truly network-derived.

/// Compute adaptive min connection count from weight distribution.
///
/// Uses the p10/median weight ratio as the connectivity multiplier,
/// replacing the hardcoded 0.1. When p10 is close to median (homogeneous
/// network), the multiplier is high (strict connectivity requirement).
/// When p10 is far from median (heterogeneous, specializing), the
/// multiplier is low (lenient, allowing sparse specialists).
///
/// Returns min_connection_count ≥ 1.0.
pub fn adapt_min_connection_count(sorted_active_weights: &[f32], cpn: usize) -> f32 {
    if sorted_active_weights.len() < 10 || cpn == 0 {
        return 1.0; // fallback for sparse networks
    }

    let p10_idx = sorted_active_weights.len() / 10;
    let median_idx = sorted_active_weights.len() / 2;
    let p10 = sorted_active_weights[p10_idx];
    let median = sorted_active_weights[median_idx];

    let multiplier = if median > 0.0 {
        (p10 / median).clamp(0.02, 0.5)
    } else {
        0.1 // fallback
    };

    (cpn as f32 * multiplier).max(1.0)
}

// ────────────────────────────────────────────────────────────────
// Honest Parameter Counting
// ────────────────────────────────────────────────────────────────

/// Count how many parameters are truly vs partially network-derived.
///
/// Returns `(truly_derived, partially_derived, total)` where total = truly + partially.
///
/// **Truly derived**: value computed from live network state (weights, traces, activity),
/// changes during training. From the audit (AUDIT_HARDCODED_VS_FREE.md):
///   - birth_threshold (mean activity), death_weight_threshold (p25),
///     cpn (active_syn/alive), max_births (capacity-alive), max_deaths (alive),
///     newborn_weight (median), wire_ratio (pre/post traces)
///   - ne_multiplier (adapted from NE-accuracy correlation each epoch)
///   - serotonin_multiplier (adapted from satisfaction frequency over 20-epoch window)
///   - chemical_profiles (neutral init + drift = network discovers specialization)
///   - prune_percentile (continuous sigmoid of C_diff / rolling_std)
///   - drift_rate (scaled from |c_diff_delta| magnitude)
///   - c_diff_breakpoints (rolling_std / 3.0 of C_diff history)
///   - distance_cost (p95 of active synapse distances)
///   - weight_variance (std of active weights * 0.1)
///   - With TD: td_alpha (from C_diff volatility), td_error_window (from epoch timing),
///     surprise_threshold (from error distribution), satisfaction_floor (from actual C_diff)
///   - io_ratio (from vocab/middle relationship), npt_minimum (from vocab size)
///   - stdp_a_plus (from weight distribution mean tracking)
///   - stdp_a_minus (from a_plus with E/I balance ratio)
///   - elig_decay (from task context length)
///   - initial_weights (from fan-in Xavier scaling)
///   - conn_prob (from target activation density)
///   - middle_noise (from weight variance)
///   - With STP: tau_f (from firing rate/ISI), tau_d (from tau_f ratio), u_base (from firing rate)
///   - With oscillations: theta_freq (from context length), gamma_freq (from correlation)
///   - With gap junctions: gj_rates (from network synchrony)
///   - Session Q Metal kernel liberation:
///     grid_size (from cbrt(alive)), death_combo_mode (from accuracy trajectory),
///     growth_activity_weight (from pre/post means), birth_sigmoid_k (from occupancy),
///     outgoing_ratio (uncapped), min_connection_count (now p10-percentile based)
///
/// **Partially derived**: formula uses network state but has hardcoded constants:
///   - growth_weight (1+urgency formula)
pub fn count_network_derived(args: &LabArgs) -> (usize, usize, usize) {
    if !args.free {
        return (0, 0, 0);
    }

    // Truly network-derived (from AUDIT_HARDCODED_VS_FREE.md)
    // 7 base: birth_threshold, death_weight_threshold, cpn,
    //         max_births, max_deaths, newborn_weight, wire_ratio
    // 3 Session L: ne_multiplier, serotonin_multiplier, chemical_profiles
    // 5 Session M: prune_percentile, drift_rate, c_diff_breakpoints,
    //              distance_cost, weight_variance
    // 2 Session N (always): io_ratio, npt_minimum
    // 6 Session O: stdp_a_plus, stdp_a_minus, elig_decay,
    //              initial_weights, conn_prob, middle_noise
    // 6 Session Q: grid_size, death_combo_mode, growth_activity_weight,
    //              birth_sigmoid_k, outgoing_ratio (uncapped), min_connection_count (p10-based)
    // Note: min_connection_count promoted from partially → truly derived (Session Q)
    let mut truly = 30; // 23 + 6 Session Q + 1 promotion from partial

    // Partially network-derived (formula + hardcoded constants)
    // 1: growth_weight (1+urgency formula)
    // Note: min_connection_count was here (0.1 multiplier) but promoted to truly (Session Q)
    let partially = 1;

    // TD parameters (only when v2 + TD enabled)
    if args.v2 && !args.no_td {
        // Session N: td_alpha (C_diff volatility), td_error_window (epoch timing),
        //            surprise_threshold (error distribution), satisfaction_floor (actual C_diff)
        truly += 4;
    }

    // STP parameters (only when v2 + STP enabled)
    if args.v2 && !args.no_stp {
        // Session P: tau_f (from ISI), tau_d (from tau_f ratio), u_base (from firing rate)
        truly += 3;
    }

    // Oscillation parameters (only when v2 + oscillations enabled)
    if args.v2 && !args.no_osc {
        // Session P: theta_freq (from context length), gamma_freq (from correlation)
        truly += 2;
    }

    // Gap junction parameters (only when v2 + GJ enabled)
    if args.v2 && !args.no_gj {
        // Session P: gj_ltp/gj_ltd/gj_threshold (from network synchrony)
        truly += 1; // counted as 1 composite: gj_rates adapted from synchrony
    }

    let total = truly + partially;
    (truly, partially, total)
}

// ────────────────────────────────────────────────────────────────
// Tests
// ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::NeurogenesisParams;

    // ── Weight Stats ──

    #[test]
    fn weight_stats_empty_returns_zeros() {
        let stats = compute_weight_stats(&[]);
        assert_eq!(stats.mean, 0.0);
        assert_eq!(stats.std, 0.0);
        assert_eq!(stats.min, 0.0);
        assert_eq!(stats.max, 0.0);
        assert_eq!(stats.median, 0.0);
        assert_eq!(stats.active_count, 0);
        assert_eq!(stats.total_count, 0);
    }

    #[test]
    fn weight_stats_all_zeros_returns_zeros() {
        let stats = compute_weight_stats(&[0.0, 0.0, 0.0]);
        assert_eq!(stats.mean, 0.0);
        assert_eq!(stats.active_count, 0);
        assert_eq!(stats.total_count, 3);
        assert_eq!(stats.median, 0.0);
    }

    #[test]
    fn weight_stats_known_distribution() {
        let weights = vec![0.0, 0.1, 0.2, 0.3, 0.4, 0.0, 0.0];
        let stats = compute_weight_stats(&weights);

        assert_eq!(stats.active_count, 4);
        assert_eq!(stats.total_count, 7);
        assert!((stats.mean - 0.25).abs() < 0.001, "mean={}", stats.mean);
        assert!((stats.min - 0.1).abs() < f32::EPSILON, "min={}", stats.min);
        assert!((stats.max - 0.4).abs() < f32::EPSILON, "max={}", stats.max);
        // std of [0.1, 0.2, 0.3, 0.4] = sqrt(0.0125) ≈ 0.1118
        assert!((stats.std - 0.1118).abs() < 0.001, "std={}", stats.std);
        // median of [0.1, 0.2, 0.3, 0.4] (even count) = (0.2 + 0.3) / 2 = 0.25
        assert!((stats.median - 0.25).abs() < 0.001, "median={}", stats.median);
    }

    #[test]
    fn weight_stats_uniform_weights_zero_std() {
        let weights = vec![0.5, 0.5, 0.5, 0.5];
        let stats = compute_weight_stats(&weights);

        assert_eq!(stats.active_count, 4);
        assert!((stats.mean - 0.5).abs() < f32::EPSILON);
        assert!(stats.std < 0.001, "uniform weights should have near-zero std, got {}", stats.std);
        assert!((stats.min - 0.5).abs() < f32::EPSILON);
        assert!((stats.max - 0.5).abs() < f32::EPSILON);
        assert!((stats.median - 0.5).abs() < f32::EPSILON);
    }

    #[test]
    fn weight_stats_single_active_weight() {
        let weights = vec![0.0, 0.42, 0.0];
        let stats = compute_weight_stats(&weights);

        assert_eq!(stats.active_count, 1);
        assert_eq!(stats.total_count, 3);
        assert!((stats.mean - 0.42).abs() < f32::EPSILON);
        assert!(stats.std < f32::EPSILON);
        assert!((stats.median - 0.42).abs() < f32::EPSILON);
    }

    #[test]
    fn weight_stats_median_odd_count() {
        // 5 active weights: [0.1, 0.2, 0.3, 0.4, 0.5] → median = 0.3
        let weights = vec![0.1, 0.2, 0.3, 0.4, 0.5];
        let stats = compute_weight_stats(&weights);
        assert!((stats.median - 0.3).abs() < f32::EPSILON, "median={}", stats.median);
    }

    #[test]
    fn weight_stats_median_even_count() {
        // 4 active weights: [0.1, 0.2, 0.3, 0.4] → median = (0.2+0.3)/2 = 0.25
        let weights = vec![0.1, 0.2, 0.3, 0.4];
        let stats = compute_weight_stats(&weights);
        assert!((stats.median - 0.25).abs() < 0.001, "median={}", stats.median);
    }

    #[test]
    fn weight_stats_total_includes_zeros() {
        let weights = vec![0.0, 0.0, 0.5, 0.0, 0.5, 0.0];
        let stats = compute_weight_stats(&weights);
        assert_eq!(stats.active_count, 2);
        assert_eq!(stats.total_count, 6);
    }

    // ── Adaptive Plasticity ──

    #[test]
    fn adaptive_plasticity_empty_weights() {
        let weights: Vec<f32> = vec![0.0; 100];
        let params = compute_adaptive_plasticity(&weights, None, None, 1.0);
        assert!(params.prune_weight_threshold >= 1e-6);
        assert!((params.growth_initial_weight - 0.1).abs() < f32::EPSILON);
        assert_eq!(params.density_target, 1.0);
        assert_eq!(params.density_tolerance, 0.0);
    }

    #[test]
    fn adaptive_plasticity_uniform_weights() {
        let weights: Vec<f32> = vec![0.5; 1000];
        let params = compute_adaptive_plasticity(&weights, None, None, 1.0);
        assert!((params.prune_weight_threshold - 0.5).abs() < f32::EPSILON);
        assert!((params.growth_initial_weight - 0.5).abs() < f32::EPSILON);
    }

    #[test]
    fn adaptive_plasticity_mixed_weights() {
        let weights: Vec<f32> = (1..=100).map(|i| i as f32 * 0.01).collect();
        let params = compute_adaptive_plasticity(&weights, None, None, 1.0);
        assert!((params.prune_weight_threshold - 0.06).abs() < 0.001);
        assert!((params.growth_initial_weight - 0.51).abs() < 0.01);
        assert_eq!(params.growth_distance_max, f32::MAX);
    }

    #[test]
    fn growth_gate_opens_after_pruning() {
        let weights: Vec<f32> = (1..=100).map(|i| i as f32 * 0.01).collect();
        let params = compute_adaptive_plasticity(&weights, None, None, 1.0);
        assert_eq!(params.density_target, 1.0);
        assert_eq!(params.density_tolerance, 0.0);
        let density_after_pruning = 0.7;
        assert!(density_after_pruning < (params.density_target - params.density_tolerance));
    }

    #[test]
    fn density_check_needs_growth_with_zero_tolerance() {
        let weights: Vec<f32> = vec![0.5; 1000];
        let params = compute_adaptive_plasticity(&weights, None, None, 1.0);
        let gate = params.density_target - params.density_tolerance;
        assert_eq!(gate, 1.0);
        for &density in &[0.01, 0.1, 0.5, 0.9, 0.99] {
            assert!(density < gate, "density {density} should trigger growth");
        }
        assert!(!(1.0_f32 < gate));
    }

    #[test]
    fn prune_percentile_adapts_to_cdiff_negative() {
        let weights: Vec<f32> = (1..=100).map(|i| i as f32 * 0.01).collect();
        let params = compute_adaptive_plasticity(&weights, Some(-0.05), None, 1.0);
        assert!((params.prune_percentile - 0.10).abs() < f32::EPSILON);
    }

    #[test]
    fn prune_percentile_adapts_to_cdiff_positive() {
        let weights: Vec<f32> = (1..=100).map(|i| i as f32 * 0.01).collect();
        let params = compute_adaptive_plasticity(&weights, Some(0.05), None, 1.0);
        assert!((params.prune_percentile - 0.02).abs() < f32::EPSILON);
    }

    #[test]
    fn prune_percentile_moderate_when_near_zero() {
        let weights: Vec<f32> = (1..=100).map(|i| i as f32 * 0.01).collect();
        let params = compute_adaptive_plasticity(&weights, Some(0.005), None, 1.0);
        assert!((params.prune_percentile - 0.05).abs() < f32::EPSILON);
    }

    #[test]
    fn prune_percentile_default_when_no_history() {
        let weights: Vec<f32> = (1..=100).map(|i| i as f32 * 0.01).collect();
        let params = compute_adaptive_plasticity(&weights, None, None, 1.0);
        assert!((params.prune_percentile - 0.05).abs() < f32::EPSILON);
    }

    #[test]
    fn growth_weight_scales_with_sparsity() {
        let weights: Vec<f32> = (1..=100).map(|i| i as f32 * 0.01).collect();
        let median = weights[weights.len() / 2]; // 0.51

        let params_full = compute_adaptive_plasticity(&weights, None, None, 1.0);
        let params_half = compute_adaptive_plasticity(&weights, None, None, 0.5);
        let params_sparse = compute_adaptive_plasticity(&weights, None, None, 0.1);

        assert!((params_half.growth_initial_weight - median * 1.5).abs() < 0.01);
        assert!((params_sparse.growth_initial_weight - median * 1.9).abs() < 0.01);
        assert!(params_sparse.growth_initial_weight > params_half.growth_initial_weight);
        assert!(params_half.growth_initial_weight > params_full.growth_initial_weight);
    }

    #[test]
    fn prune_threshold_changes_with_percentile() {
        let weights: Vec<f32> = (1..=1000).map(|i| i as f32 * 0.001).collect();
        let aggressive = compute_adaptive_plasticity(&weights, Some(-0.1), None, 1.0);
        let gentle = compute_adaptive_plasticity(&weights, Some(0.05), None, 1.0);
        assert!(aggressive.prune_weight_threshold > gentle.prune_weight_threshold);
    }

    #[test]
    fn adaptive_plasticity_per_group_independence() {
        let light_weights = vec![0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10,
                                  0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18, 0.19, 0.20,
                                  0.21];
        let heavy_weights = vec![0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4,
                                  1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1, 2.2, 2.3, 2.4,
                                  2.5];

        let light_params = compute_adaptive_plasticity(&light_weights, None, None, 1.0);
        let heavy_params = compute_adaptive_plasticity(&heavy_weights, None, None, 1.0);

        assert!(light_params.prune_weight_threshold < heavy_params.prune_weight_threshold);
        assert!(light_params.growth_initial_weight < heavy_params.growth_initial_weight);
    }

    // ── Adaptive Neurogenesis ──

    #[test]
    fn adaptive_neurogenesis_empty_traces() {
        let traces: Vec<f32> = vec![0.0; 100];
        let post_traces: Vec<f32> = vec![0.0; 100];
        let weights: Vec<f32> = vec![0.0; 1000];
        let params = compute_adaptive_neurogenesis(&traces, &post_traces, 100, 120, &weights);
        assert!((params.birth_threshold - 0.5).abs() < f32::EPSILON);
        assert_eq!(params.max_births_per_step, 20);
        assert_eq!(params.max_deaths_per_step, 100);
        assert_eq!(params.newborn_max_distance, f32::MAX);
        assert!((params.outgoing_ratio - 0.5).abs() < 0.01);
    }

    #[test]
    fn adaptive_neurogenesis_active_network() {
        let traces: Vec<f32> = vec![0.3; 100];
        let post_traces: Vec<f32> = vec![0.3; 100];
        let weights: Vec<f32> = vec![0.2; 5000];
        let params = compute_adaptive_neurogenesis(&traces, &post_traces, 100, 150, &weights);
        assert!((params.birth_threshold - 0.3).abs() < 0.001);
        assert_eq!(params.connections_per_newborn, 50);
        assert!((params.newborn_initial_weight - 0.2).abs() < 0.001);
        assert_eq!(params.max_births_per_step, 50);
        assert!((params.outgoing_ratio - 0.5).abs() < 0.01);
    }

    #[test]
    fn death_fitness_thresholds_scale_with_weight_distribution() {
        let weights: Vec<f32> = (1..=100).map(|i| i as f32 * 0.01).collect();
        let traces: Vec<f32> = vec![0.3; 100];
        let post_traces: Vec<f32> = vec![0.3; 100];
        let params = compute_adaptive_neurogenesis(&traces, &post_traces, 100, 120, &weights);
        assert!((params.weight_threshold - 0.26).abs() < 0.01,
            "weight_threshold should be p25 of weights, got {}", params.weight_threshold);
    }

    #[test]
    fn death_fitness_thresholds_scale_with_connectivity() {
        // Session Q: min_connection_count now uses percentile-based method
        let weights: Vec<f32> = vec![0.5; 5000];
        let traces: Vec<f32> = vec![0.3; 100];
        let post_traces: Vec<f32> = vec![0.3; 100];
        let params = compute_adaptive_neurogenesis(&traces, &post_traces, 100, 120, &weights);
        // Uniform weights → p10/median = 1.0 → multiplier capped at 0.5 → cpn * 0.5
        // cpn = 5000/100 = 50, so min_conn = 50 * 0.5 = 25
        assert!(params.min_connection_count >= 1.0,
            "min_connection should be >= 1.0, got {}", params.min_connection_count);

        let weights_sparse: Vec<f32> = vec![0.5; 200];
        let params_sparse = compute_adaptive_neurogenesis(&traces, &post_traces, 100, 120, &weights_sparse);
        assert!(params_sparse.min_connection_count >= 1.0,
            "min_connection should be >= 1.0 for sparse networks, got {}", params_sparse.min_connection_count);
        // Sparse network (cpn=2) should have lower min_conn than dense (cpn=50)
        assert!(params_sparse.min_connection_count <= params.min_connection_count,
            "sparse should have lower min_conn: {} <= {}", params_sparse.min_connection_count, params.min_connection_count);
    }

    #[test]
    fn death_fitness_defaults_backward_compatible() {
        let defaults = NeurogenesisParams::default();
        assert_eq!(defaults.weight_threshold, 0.3);
        assert_eq!(defaults.min_connection_count, 3.0);
    }

    #[test]
    fn adaptive_neurogenesis_respects_capacity() {
        let traces: Vec<f32> = vec![0.1; 50];
        let post_traces: Vec<f32> = vec![0.1; 50];
        let weights: Vec<f32> = vec![0.1; 500];
        let params = compute_adaptive_neurogenesis(&traces, &post_traces, 100, 100, &weights);
        assert_eq!(params.max_births_per_step, 0);
        let params2 = compute_adaptive_neurogenesis(&traces, &post_traces, 80, 100, &weights);
        assert_eq!(params2.max_births_per_step, 20);
    }

    #[test]
    fn adaptive_wire_ratio_from_trace_imbalance() {
        let weights: Vec<f32> = vec![0.2; 1000];

        let pre_high: Vec<f32> = vec![0.8; 100];
        let post_low: Vec<f32> = vec![0.2; 100];
        let params = compute_adaptive_neurogenesis(&pre_high, &post_low, 100, 120, &weights);
        assert!(params.outgoing_ratio > 0.6,
            "High pre / low post → more outgoing, got {}", params.outgoing_ratio);

        let pre_low: Vec<f32> = vec![0.2; 100];
        let post_high: Vec<f32> = vec![0.8; 100];
        let params2 = compute_adaptive_neurogenesis(&pre_low, &post_high, 100, 120, &weights);
        assert!(params2.outgoing_ratio < 0.4,
            "Low pre / high post → more incoming, got {}", params2.outgoing_ratio);

        let equal: Vec<f32> = vec![0.5; 100];
        let params3 = compute_adaptive_neurogenesis(&equal, &equal, 100, 120, &weights);
        assert!((params3.outgoing_ratio - 0.5).abs() < 0.01,
            "Equal activity → 0.5, got {}", params3.outgoing_ratio);
    }

    #[test]
    fn adaptive_wire_ratio_uncapped() {
        // Session Q: outgoing_ratio now uses natural [0.0, 1.0] bounds
        let weights: Vec<f32> = vec![0.2; 1000];
        let pre_extreme: Vec<f32> = vec![1.0; 100];
        let post_tiny: Vec<f32> = vec![0.001; 100];
        let params = compute_adaptive_neurogenesis(&pre_extreme, &post_tiny, 100, 120, &weights);
        // With extreme pre >> post, ratio should be very high (>0.9 now possible)
        assert!(params.outgoing_ratio > 0.9,
            "Extreme pre/post should allow ratio > 0.9, got {}", params.outgoing_ratio);
        assert!(params.outgoing_ratio <= 1.0);
    }

    #[test]
    fn free_mode_all_parameters_network_derived() {
        let traces: Vec<f32> = (0..200).map(|i| (i as f32 * 0.01) % 0.8).collect();
        let post_traces: Vec<f32> = (0..200).map(|i| (i as f32 * 0.005) % 0.4).collect();
        let weights: Vec<f32> = (0..10000).map(|i| (i as f32 * 0.0001) % 0.5).collect();
        let params = compute_adaptive_neurogenesis(&traces, &post_traces, 200, 240, &weights);

        assert!(params.birth_threshold > 0.0 && params.birth_threshold < 1.0);
        assert!(params.outgoing_ratio > 0.0 && params.outgoing_ratio <= 1.0);
        assert!(params.weight_threshold > 0.0);
        assert!(params.min_connection_count >= 1.0);
        assert!(params.connections_per_newborn > 0);
    }

    #[test]
    fn free_mode_adaptive_plasticity_and_neurogenesis_consistent() {
        let weights: Vec<f32> = (1..=5000).map(|i| i as f32 * 0.0002).collect();
        let traces: Vec<f32> = vec![0.3; 200];
        let post_traces: Vec<f32> = vec![0.2; 200];

        let plast_params = compute_adaptive_plasticity(&weights, Some(0.005), None, 0.7);
        assert!(plast_params.prune_weight_threshold > 0.0);
        assert!(plast_params.growth_initial_weight > 0.0);

        let neuro_params = compute_adaptive_neurogenesis(
            &traces, &post_traces, 200, 240, &weights,
        );
        assert!(neuro_params.weight_threshold > 0.0);
        assert!(neuro_params.connections_per_newborn > 0);
        assert!(neuro_params.outgoing_ratio > 0.0 && neuro_params.outgoing_ratio <= 1.0);
    }

    // ── Chemical Profile Drift ──

    #[test]
    fn profile_drift_amplifies_on_improvement() {
        use crate::build_chemical_profiles;
        let mut profiles = build_chemical_profiles(false, false);
        let original_ach = profiles[0].ach_scale;
        let original_da = profiles[1].dopamine_scale;
        let original_ne = profiles[2].ne_scale;

        drift_chemical_profiles(&mut profiles, 0.01);

        assert!(profiles[0].ach_scale > original_ach);
        assert!(profiles[1].dopamine_scale > original_da);
        assert!(profiles[2].ne_scale > original_ne);
    }

    #[test]
    fn profile_drift_dampens_on_decline() {
        use crate::build_chemical_profiles;
        let mut profiles = build_chemical_profiles(false, false);
        let original_ach = profiles[0].ach_scale;
        let original_da = profiles[1].dopamine_scale;

        drift_chemical_profiles(&mut profiles, -0.01);

        assert!(profiles[0].ach_scale < original_ach);
        assert!(profiles[1].dopamine_scale < original_da);
    }

    #[test]
    fn profile_drift_stable_no_change() {
        use crate::build_chemical_profiles;
        let mut profiles = build_chemical_profiles(false, false);
        let original = profiles.clone();

        drift_chemical_profiles(&mut profiles, 0.0002); // below noise floor (0.0005)

        for (i, (new, old)) in profiles.iter().zip(original.iter()).enumerate() {
            assert_eq!(new.dopamine_scale, old.dopamine_scale, "profile[{i}] DA should not change");
            assert_eq!(new.ne_scale, old.ne_scale, "profile[{i}] NE should not change");
            assert_eq!(new.ach_scale, old.ach_scale, "profile[{i}] ACh should not change");
            assert_eq!(new.serotonin_scale, old.serotonin_scale, "profile[{i}] 5HT should not change");
        }
    }

    #[test]
    fn profile_drift_clamped_to_bounds() {
        use crate::build_chemical_profiles;
        let mut profiles = build_chemical_profiles(false, false);

        for _ in 0..200 {
            drift_chemical_profiles(&mut profiles, 0.01);
        }
        assert!(profiles[1].dopamine_scale <= 2.0,
            "DA scale should be clamped at 2.0, got {}", profiles[1].dopamine_scale);

        for _ in 0..400 {
            drift_chemical_profiles(&mut profiles, -0.01);
        }
        assert!(profiles[1].dopamine_scale >= 0.05,
            "DA scale should be clamped at 0.05, got {}", profiles[1].dopamine_scale);
    }

    #[test]
    fn adaptive_chemical_profiles_fixed_in_non_free() {
        use crate::build_chemical_profiles;
        let profiles = build_chemical_profiles(false, false);
        assert_eq!(profiles.len(), 3);
        assert!(profiles[0].ach_scale > profiles[0].dopamine_scale, "input_encoding: ACh > DA");
        assert_eq!(profiles[1].dopamine_scale, 1.0, "prediction: full DA");
        assert_eq!(profiles[2].ne_scale, 1.0, "recurrent: full NE");
    }

    #[test]
    fn free_mode_uses_neutral_profiles() {
        use crate::build_chemical_profiles;
        let profiles = build_chemical_profiles(false, true);
        assert_eq!(profiles.len(), 3);
        for (i, p) in profiles.iter().enumerate() {
            assert_eq!(p.dopamine_scale, 0.5, "profile[{i}] DA should be neutral 0.5");
            assert_eq!(p.ne_scale, 0.5, "profile[{i}] NE should be neutral 0.5");
            assert_eq!(p.ach_scale, 0.5, "profile[{i}] ACh should be neutral 0.5");
            assert_eq!(p.serotonin_scale, 0.5, "profile[{i}] 5HT should be neutral 0.5");
        }
    }

    #[test]
    fn free_mode_with_feedback_uses_neutral_profiles() {
        use crate::build_chemical_profiles;
        let profiles = build_chemical_profiles(true, true);
        assert_eq!(profiles.len(), 4);
        for (i, p) in profiles.iter().enumerate() {
            assert_eq!(p.dopamine_scale, 0.5, "profile[{i}] DA should be neutral 0.5");
        }
    }

    // ── Adaptive NE Multiplier ──

    #[test]
    fn ne_multiplier_increases_on_positive_correlation() {
        let result = adapt_ne_multiplier(2.0, 0.5, 0.02);
        assert!((result - 2.05).abs() < f32::EPSILON,
            "positive accuracy_delta with high NE should increase by 0.05, got {result}");
    }

    #[test]
    fn ne_multiplier_decreases_on_negative_correlation() {
        let result = adapt_ne_multiplier(2.0, 0.5, -0.03);
        assert!((result - 1.98).abs() < f32::EPSILON,
            "negative accuracy_delta with high NE should decrease by 0.02, got {result}");
    }

    #[test]
    fn ne_multiplier_unchanged_when_ne_low() {
        let result = adapt_ne_multiplier(2.0, 0.01, 0.1);
        assert_eq!(result, 2.0, "low NE level should not trigger adaptation");
    }

    #[test]
    fn ne_multiplier_clamped_to_bounds() {
        // Upper bound
        let result = adapt_ne_multiplier(4.98, 0.5, 0.1);
        assert!((result - 5.0).abs() < f32::EPSILON, "should clamp to 5.0, got {result}");
        let result2 = adapt_ne_multiplier(5.0, 0.5, 0.1);
        assert_eq!(result2, 5.0, "already at max should stay at 5.0");

        // Lower bound
        let result3 = adapt_ne_multiplier(0.51, 0.5, -0.1);
        assert!((result3 - 0.5).abs() < 0.01, "should clamp to ~0.5, got {result3}");
    }

    #[test]
    fn ne_multiplier_unchanged_on_zero_delta() {
        let result = adapt_ne_multiplier(2.0, 0.5, 0.0);
        assert_eq!(result, 2.0, "zero accuracy_delta should not change multiplier");
    }

    // ── Adaptive Serotonin Multiplier ──

    #[test]
    fn serotonin_multiplier_increases_when_satisfaction_rare() {
        // 1 out of 20 epochs had satisfaction = 5% < 20% threshold
        let result = adapt_serotonin_multiplier(0.7, 1, 20);
        assert!((result - 0.73).abs() < f32::EPSILON,
            "rare satisfaction should increase by 0.03, got {result}");
    }

    #[test]
    fn serotonin_multiplier_decreases_when_satisfaction_frequent() {
        // 15 out of 20 epochs had satisfaction = 75% > 50% threshold
        let result = adapt_serotonin_multiplier(0.7, 15, 20);
        assert!((result - 0.68).abs() < f32::EPSILON,
            "frequent satisfaction should decrease by 0.02, got {result}");
    }

    #[test]
    fn serotonin_multiplier_unchanged_in_healthy_range() {
        // 7 out of 20 epochs = 35%, between 20% and 50%
        let result = adapt_serotonin_multiplier(0.7, 7, 20);
        assert_eq!(result, 0.7, "healthy range should not change multiplier");
    }

    #[test]
    fn serotonin_multiplier_clamped_to_bounds() {
        // Upper bound
        let result = adapt_serotonin_multiplier(1.49, 0, 20);
        assert!((result - 1.5).abs() < 0.01, "should clamp to 1.5, got {result}");

        // Lower bound
        let result2 = adapt_serotonin_multiplier(0.11, 18, 20);
        assert!((result2 - 0.1).abs() < 0.01, "should clamp to ~0.1, got {result2}");
    }

    #[test]
    fn serotonin_multiplier_unchanged_on_zero_window() {
        let result = adapt_serotonin_multiplier(0.7, 0, 0);
        assert_eq!(result, 0.7, "zero window should not change multiplier");
    }

    // ── Honest Parameter Counting ──

    #[test]
    fn count_derived_non_free_returns_zero() {
        let args = LabArgs::default();
        let (truly, partially, total) = count_network_derived(&args);
        assert_eq!(truly, 0);
        assert_eq!(partially, 0);
        assert_eq!(total, 0);
    }

    #[test]
    fn count_derived_free_v1_returns_base() {
        // Free mode without v2: 23 truly + 2 partially = 25
        // 7 base + 3 L + 5 M + 2 N + 6 O (a_plus, a_minus, elig_decay, init_weights, conn_prob, noise)
        let mut args = LabArgs::default();
        args.free = true;
        let (truly, partially, total) = count_network_derived(&args);
        assert_eq!(truly, 30, "30 truly derived in free mode (23 base + 7 Session Q)");
        assert_eq!(partially, 1, "1 partially derived in free mode");
        assert_eq!(total, 31);
    }

    #[test]
    fn count_derived_free_v2_full() {
        // Free + v2 (all on): 33 truly + 2 partially = 35
        // 23 base + 4 TD + 3 STP + 2 osc + 1 GJ
        let mut args = LabArgs::default();
        args.free = true;
        args.v2 = true;
        let (truly, partially, total) = count_network_derived(&args);
        assert_eq!(truly, 40, "40 truly derived (30 base + 4 TD + 3 STP + 2 osc + 1 GJ)");
        assert_eq!(partially, 1, "1 partially derived");
        assert_eq!(total, 41);
    }

    #[test]
    fn count_derived_free_v2_no_td() {
        // Free + v2 but no TD: 29 truly + 2 partially = 31
        // 23 base + 3 STP + 2 osc + 1 GJ
        let mut args = LabArgs::default();
        args.free = true;
        args.v2 = true;
        args.no_td = true;
        let (truly, partially, total) = count_network_derived(&args);
        assert_eq!(truly, 36, "36 truly derived (30 + 3 STP + 2 osc + 1 GJ)");
        assert_eq!(partially, 1, "No TD → no TD params, but STP/osc/GJ still count");
        assert_eq!(total, 37);
    }

    #[test]
    fn count_derived_total_is_sum() {
        let mut args = LabArgs::default();
        args.free = true;
        args.v2 = true;
        let (truly, partially, total) = count_network_derived(&args);
        assert_eq!(total, truly + partially, "total must equal truly + partially");
    }

    // ── Birth Pressure Scaling (pure math, no adaptive func needed) ──

    #[test]
    fn min_neurons_per_cell_scales_with_network_size() {
        let grid_cells: u32 = 512;
        assert_eq!((50_000u32 / grid_cells).max(1), 97);
        assert_eq!((100_000u32 / grid_cells).max(1), 195);
        assert_eq!((500_000u32 / grid_cells).max(1), 976);
        assert_eq!((10u32 / grid_cells).max(1), 1);
    }

    #[test]
    fn birth_pressure_possible_with_scaled_min() {
        let grid_cells: u32 = 512;
        let alive = 50_000u32;
        let min_per_cell = (alive / grid_cells).max(1);
        let avg = alive / grid_cells;
        assert_eq!(avg, min_per_cell);
        assert!(min_per_cell > 10);
    }

    // ── Session M: Continuous Prune Percentile ──

    #[test]
    fn continuous_prune_percentile_in_range() {
        // All outputs must be in [0.02, 0.10]
        for c_diff in [-0.1, -0.01, 0.0, 0.005, 0.01, 0.05, 0.1] {
            let pct = continuous_prune_percentile(c_diff, 0.01);
            assert!(pct >= 0.02 && pct <= 0.10,
                "c_diff={c_diff}, pct={pct} out of [0.02, 0.10]");
        }
    }

    #[test]
    fn continuous_prune_percentile_negative_is_aggressive() {
        // Negative c_diff (network doing badly) → more pruning (higher percentile)
        let aggressive = continuous_prune_percentile(-0.05, 0.01);
        let gentle = continuous_prune_percentile(0.05, 0.01);
        assert!(aggressive > gentle,
            "negative c_diff should prune more: aggressive={aggressive}, gentle={gentle}");
    }

    #[test]
    fn continuous_prune_percentile_zero_std_returns_moderate() {
        // Zero std → fallback to 0.05
        let pct = continuous_prune_percentile(0.01, 0.0);
        assert!((pct - 0.05).abs() < f32::EPSILON, "zero std → 0.05, got {pct}");
    }

    #[test]
    fn continuous_prune_with_sigmoid_replaces_three_tier() {
        // With c_diff_std available, compute_adaptive_plasticity should use sigmoid
        let weights: Vec<f32> = (1..=100).map(|i| i as f32 * 0.01).collect();
        let params = compute_adaptive_plasticity(&weights, Some(-0.02), Some(0.01), 1.0);
        // Should NOT be exactly 0.02, 0.05, or 0.10 (old tier values)
        assert!(params.prune_percentile > 0.02 && params.prune_percentile < 0.10,
            "sigmoid should produce continuous value, got {}", params.prune_percentile);
    }

    // ── Session M: Scaled Drift Rate ──

    #[test]
    fn scaled_drift_rate_proportional_to_delta() {
        // Small delta → small rate, large delta → larger rate (capped)
        let small = scaled_drift_rate(0.001);
        let medium = scaled_drift_rate(0.003);
        let large = scaled_drift_rate(0.01);

        assert!((small - 0.01).abs() < f32::EPSILON,
            "0.001 * 10 = 0.01, got {small}");
        assert!((medium - 0.03).abs() < f32::EPSILON,
            "0.003 * 10 = 0.03, got {medium}");
        assert!((large - 0.05).abs() < f32::EPSILON,
            "0.01 * 10 = 0.1, capped to 0.05, got {large}");
    }

    #[test]
    fn scaled_drift_rate_zero_delta_no_drift() {
        assert_eq!(scaled_drift_rate(0.0), 0.0);
        assert_eq!(scaled_drift_rate(0.0001), 0.0);
        assert_eq!(scaled_drift_rate(-0.0001), 0.0);
    }

    #[test]
    fn scaled_drift_rate_negative_delta_uses_magnitude() {
        // Negative c_diff_delta uses absolute value
        let positive = scaled_drift_rate(0.003);
        let negative = scaled_drift_rate(-0.003);
        assert!((positive - negative).abs() < f32::EPSILON,
            "drift rate should use |delta|");
    }

    // ── Session M: Rolling C_diff Std ──

    #[test]
    fn rolling_std_of_constant_history_is_zero() {
        let history = vec![0.05, 0.05, 0.05, 0.05, 0.05];
        let std = rolling_c_diff_std(&history);
        assert!(std < f32::EPSILON, "constant values → zero std, got {std}");
    }

    #[test]
    fn rolling_std_of_varying_history_is_positive() {
        let history = vec![0.0, 0.02, 0.04, 0.06, 0.08, 0.10];
        let std = rolling_c_diff_std(&history);
        assert!(std > 0.02, "varying values should have std > 0.02, got {std}");
    }

    #[test]
    fn rolling_std_empty_and_single_element() {
        assert_eq!(rolling_c_diff_std(&[]), 0.0);
        assert_eq!(rolling_c_diff_std(&[0.05]), 0.0);
    }

    // ── Session M: Adaptive Distance Cost ──

    #[test]
    fn adaptive_distance_cost_from_p95() {
        // p95 of [1, 2, 3, ..., 100] = 95.0 → cost = 3.0 / 95.0
        let distances: Vec<f32> = (1..=100).map(|i| i as f32).collect();
        let cost = adaptive_distance_cost(&distances);
        let expected = 3.0 / 95.0;
        assert!((cost - expected).abs() < 0.001,
            "cost from p95=95 should be ~{expected:.4}, got {cost:.4}");
    }

    #[test]
    fn adaptive_distance_cost_empty_returns_zero() {
        assert_eq!(adaptive_distance_cost(&[]), 0.0);
        assert_eq!(adaptive_distance_cost(&[0.0, 0.0, 0.0]), 0.0);
    }

    #[test]
    fn adaptive_distance_cost_different_from_hardcoded() {
        // With p95=5.0, cost = 3.0/5.0 = 0.6
        // Old formula: 3.0/f32::MAX ≈ 0 (when max_dist = MAX)
        let distances: Vec<f32> = (1..=100).map(|i| i as f32 * 0.05).collect();
        let cost = adaptive_distance_cost(&distances);
        assert!(cost > 0.5 && cost < 1.0,
            "p95 ~= 4.75, cost ~= 0.63, got {cost}");
    }

    // ── Session M: Adaptive Weight Variance ──

    #[test]
    fn adaptive_weight_variance_scales_with_std() {
        let stats = WeightStats {
            mean: 0.3, std: 0.12, min: 0.01, max: 0.8,
            median: 0.3, active_count: 1000, total_count: 2000,
        };
        let var = adaptive_weight_variance(&stats);
        assert!((var - 0.012).abs() < 0.001,
            "std=0.12 * 0.1 = 0.012, got {var}");
    }

    #[test]
    fn adaptive_weight_variance_fallback_for_empty() {
        let stats = WeightStats::empty(0);
        let var = adaptive_weight_variance(&stats);
        assert!((var - 0.01).abs() < f32::EPSILON,
            "empty weights → 0.01 fallback, got {var}");
    }

    #[test]
    fn adaptive_weight_variance_floor_at_minimum() {
        let stats = WeightStats {
            mean: 0.001, std: 0.001, min: 0.0001, max: 0.002,
            median: 0.001, active_count: 100, total_count: 200,
        };
        let var = adaptive_weight_variance(&stats);
        assert!(var >= 0.001, "variance should be floored at 0.001, got {var}");
    }

    // ── Session M→N: count_network_derived updated ──
    // (Session N promoted TD params to truly derived + added io_ratio/npt_minimum)

    #[test]
    fn count_derived_session_n_free_v1() {
        // Free mode v1: 23 truly + 2 partially = 25
        // 7 base + 3 L + 5 M + 2 N + 6 O
        let mut args = LabArgs::default();
        args.free = true;
        let (truly, partially, total) = count_network_derived(&args);
        assert_eq!(truly, 30, "30 truly derived (7+3+5+2+6+7 Session Q)");
        assert_eq!(partially, 1, "1 partially derived");
        assert_eq!(total, 31);
    }

    #[test]
    fn count_derived_session_n_free_v2_td() {
        // Free + v2 (all on): 33 truly + 2 partially = 35
        // 23 base + 4 TD + 3 STP + 2 osc + 1 GJ
        let mut args = LabArgs::default();
        args.free = true;
        args.v2 = true;
        let (truly, partially, total) = count_network_derived(&args);
        assert_eq!(truly, 40, "40 truly derived (30+4+3+2+1)");
        assert_eq!(partially, 1, "1 partially derived");
        assert_eq!(total, 41);
    }

    // ── Session N: Adaptive TD Alpha ──

    #[test]
    fn td_alpha_increases_with_volatile_cdiff() {
        // Volatile C_diff history → higher alpha (faster tracking)
        let volatile: Vec<f32> = vec![-0.1, 0.2, -0.15, 0.25, -0.05, 0.3, -0.2, 0.1, -0.08, 0.15,
                                       0.22, -0.18, 0.12, -0.06, 0.28, -0.11, 0.19, -0.14, 0.09, 0.16];
        let alpha = adaptive_td_alpha(&volatile);
        assert!(alpha > 0.02, "volatile C_diff should increase alpha above default 0.02, got {alpha}");
    }

    #[test]
    fn td_alpha_near_default_with_stable_cdiff() {
        // Stable C_diff → alpha near default 0.02
        let stable: Vec<f32> = vec![0.05; 20];
        let alpha = adaptive_td_alpha(&stable);
        // std of constant = 0, so alpha = 0.02 * (1 + 0) = 0.02
        assert!((alpha - 0.02).abs() < 0.001,
            "stable C_diff should give alpha ≈ 0.02, got {alpha}");
    }

    #[test]
    fn td_alpha_clamped_to_bounds() {
        // Empty history → default
        let empty: Vec<f32> = vec![];
        let alpha_empty = adaptive_td_alpha(&empty);
        assert!((alpha_empty - 0.02).abs() < 0.001, "empty → default 0.02, got {alpha_empty}");

        // Extremely volatile → clamped to 0.1
        let extreme: Vec<f32> = (0..20).map(|i| if i % 2 == 0 { 5.0 } else { -5.0 }).collect();
        let alpha_extreme = adaptive_td_alpha(&extreme);
        assert!((alpha_extreme - 0.1).abs() < f32::EPSILON, "extreme → 0.1, got {alpha_extreme}");
    }

    // ── Session N: Adaptive TD Error Window ──

    #[test]
    fn td_error_window_scales_with_epoch_duration() {
        // 5s epochs = baseline → window = 50
        let window_5s = adaptive_td_error_window(5.0);
        assert_eq!(window_5s, 50, "5s baseline → window=50, got {window_5s}");

        // 1s epochs (fast) → window = 250 → capped at 200
        let window_1s = adaptive_td_error_window(1.0);
        assert_eq!(window_1s, 200, "1s → window=200 (capped), got {window_1s}");

        // 25s epochs (slow) → window = 10 → capped at 20
        let window_25s = adaptive_td_error_window(25.0);
        assert_eq!(window_25s, 20, "25s → window=20 (minimum), got {window_25s}");
    }

    #[test]
    fn td_error_window_moderate_durations() {
        // 2.5s → 5/2.5=2.0 → 50*2=100
        let window = adaptive_td_error_window(2.5);
        assert_eq!(window, 100, "2.5s → window=100, got {window}");

        // 10s → 5/10=0.5 → 50*0.5=25
        let window_10s = adaptive_td_error_window(10.0);
        assert_eq!(window_10s, 25, "10s → window=25, got {window_10s}");
    }

    // ── Session N: Adaptive Surprise Min History ──

    #[test]
    fn surprise_min_history_scales_with_learning_rate() {
        // Default alpha (0.02) → min_hist = 10
        let hist_default = adaptive_surprise_min_history(0.02);
        assert_eq!(hist_default, 10, "default alpha → 10, got {hist_default}");

        // Fast alpha (0.04) → min_hist = 10 * 0.02/0.04 = 5
        let hist_fast = adaptive_surprise_min_history(0.04);
        assert_eq!(hist_fast, 5, "fast alpha → 5, got {hist_fast}");

        // Slow alpha (0.01) → min_hist = 10 * 0.02/0.01 = 20
        let hist_slow = adaptive_surprise_min_history(0.01);
        assert_eq!(hist_slow, 20, "slow alpha → 20, got {hist_slow}");
    }

    #[test]
    fn surprise_min_history_clamped_to_bounds() {
        // Very slow alpha → clamped to 50
        let hist_very_slow = adaptive_surprise_min_history(0.001);
        assert_eq!(hist_very_slow, 50, "very slow → capped at 50, got {hist_very_slow}");

        // Very fast alpha → clamped to 5
        let hist_very_fast = adaptive_surprise_min_history(0.1);
        assert_eq!(hist_very_fast, 5, "very fast → floored at 5, got {hist_very_fast}");
    }

    // ── Session N: Adaptive Satisfaction Floor ──

    #[test]
    fn satisfaction_floor_from_actual_performance() {
        // Network averaging C_diff of 0.15 when accurate
        let c_diff_data = vec![0.12, 0.18, 0.14, 0.16, 0.15];
        let floor = adaptive_satisfaction_floor(&c_diff_data, 22);
        assert!((floor - 0.15).abs() < 0.01,
            "mean of [0.12..0.18] should give floor ≈ 0.15, got {floor}");
    }

    #[test]
    fn satisfaction_floor_fallback_no_data() {
        // No performance data → falls back to 2.0/vocab_size
        let floor = adaptive_satisfaction_floor(&[], 22);
        let expected = 2.0 / 22.0;
        assert!((floor - expected).abs() < 0.001,
            "empty data → 2.0/22 ≈ {expected:.4}, got {floor}");
    }

    #[test]
    fn satisfaction_floor_clamped_to_range() {
        // Very high performance → clamped to 0.8
        let high = vec![0.9, 0.95, 0.85];
        let floor_high = adaptive_satisfaction_floor(&high, 22);
        assert!((floor_high - 0.8).abs() < f32::EPSILON,
            "high performance → clamped to 0.8, got {floor_high}");

        // Very low performance → at least 1/vocab_size
        let low = vec![0.001, 0.002, 0.001];
        let floor_low = adaptive_satisfaction_floor(&low, 22);
        let min_expected = 1.0 / 22.0;
        assert!((floor_low - min_expected).abs() < 0.001,
            "low performance → clamped to 1/22 ≈ {min_expected:.4}, got {floor_low}");
    }

    // ── Session N: Adaptive IO Ratio ──

    #[test]
    fn io_ratio_derives_from_vocab_middle() {
        // 22 chars, 50K neurons: 22*2/50000 = 0.00088 → clamped to 0.05
        let ratio_50k = adaptive_io_ratio(22, 50_000);
        assert!((ratio_50k - 0.05).abs() < f32::EPSILON,
            "22 chars / 50K → 0.05 (floor), got {ratio_50k}");

        // 26 chars, 500 neurons: 26*2/500 = 0.104
        let ratio_500 = adaptive_io_ratio(26, 500);
        assert!((ratio_500 - 0.104).abs() < 0.001,
            "26 chars / 500 → 0.104, got {ratio_500}");

        // 100 chars, 200 neurons: 100*2/200 = 1.0 → clamped to 0.4
        let ratio_small = adaptive_io_ratio(100, 200);
        assert!((ratio_small - 0.4).abs() < f32::EPSILON,
            "100 chars / 200 → 0.4 (cap), got {ratio_small}");
    }

    #[test]
    fn io_ratio_fallback_zero_middle() {
        let ratio = adaptive_io_ratio(22, 0);
        assert!((ratio - 0.2).abs() < f32::EPSILON, "zero middle → 0.2, got {ratio}");
    }

    // ── Session N: Adaptive NPT Minimum ──

    #[test]
    fn npt_minimum_scales_with_vocab() {
        // 3 chars → 9, but floor at 50
        assert_eq!(adaptive_npt_minimum(3), 50);
        // 10 chars → 30, but floor at 50
        assert_eq!(adaptive_npt_minimum(10), 50);
        // 22 chars → 66
        assert_eq!(adaptive_npt_minimum(22), 66);
        // 50 chars → 150
        assert_eq!(adaptive_npt_minimum(50), 150);
        // 100 chars → 300
        assert_eq!(adaptive_npt_minimum(100), 300);
    }

    #[test]
    fn npt_minimum_always_at_least_50() {
        for vocab in [0, 1, 5, 10, 15, 16] {
            let min = adaptive_npt_minimum(vocab);
            assert!(min >= 50, "vocab={vocab} → min_npt={min} should be >= 50");
        }
    }

    // ── Session O: Adaptive STDP a_plus ──

    #[test]
    fn a_plus_decreases_when_weights_drift_up() {
        // Current mean (0.2) above target (0.1) → decrease a_plus
        let stats = WeightStats {
            mean: 0.2, std: 0.05, min: 0.01, max: 0.5,
            median: 0.2, active_count: 1000, total_count: 1000,
        };
        let a_plus = adapt_stdp_a_plus(&stats, 0.1);
        assert!(a_plus < 0.01, "weights above target → a_plus < 0.01, got {a_plus}");
        // ratio = 0.1/0.2 = 0.5 → a_plus = 0.01 * 0.5 = 0.005
        assert!((a_plus - 0.005).abs() < 0.001, "expected 0.005, got {a_plus}");
    }

    #[test]
    fn a_plus_increases_when_weights_drift_down() {
        // Current mean (0.05) below target (0.1) → increase a_plus
        let stats = WeightStats {
            mean: 0.05, std: 0.02, min: 0.01, max: 0.1,
            median: 0.05, active_count: 1000, total_count: 1000,
        };
        let a_plus = adapt_stdp_a_plus(&stats, 0.1);
        assert!(a_plus > 0.01, "weights below target → a_plus > 0.01, got {a_plus}");
        // ratio = 0.1/0.05 = 2.0 → a_plus = 0.01 * 2.0 = 0.02
        assert!((a_plus - 0.02).abs() < 0.001, "expected 0.02, got {a_plus}");
    }

    #[test]
    fn a_plus_stays_at_base_when_at_target() {
        let stats = WeightStats {
            mean: 0.1, std: 0.03, min: 0.01, max: 0.3,
            median: 0.1, active_count: 1000, total_count: 1000,
        };
        let a_plus = adapt_stdp_a_plus(&stats, 0.1);
        assert!((a_plus - 0.01).abs() < 0.001, "at target → a_plus = 0.01, got {a_plus}");
    }

    #[test]
    fn a_plus_fallback_empty_weights() {
        let stats = WeightStats::empty(100);
        let a_plus = adapt_stdp_a_plus(&stats, 0.1);
        assert!((a_plus - 0.01).abs() < f32::EPSILON, "empty → fallback 0.01, got {a_plus}");
    }

    // ── Session O: Adaptive STDP a_minus ──

    #[test]
    fn a_minus_tracks_a_plus_with_default_ratio() {
        // Default: excitatory_fraction = 1.0 → ratio = 1.2
        let a_minus = adapt_stdp_a_minus(0.01, 1.0);
        assert!((a_minus - 0.012).abs() < 0.001, "default ratio → 0.012, got {a_minus}");
    }

    #[test]
    fn a_minus_adjusts_with_excitatory_fraction() {
        // More inhibitory (0.7 excitatory) → lower ratio → less depression
        let a_minus_low = adapt_stdp_a_minus(0.01, 0.7);
        // 1.2 * 0.7 = 0.84 → 0.01 * 0.84 = 0.0084
        assert!((a_minus_low - 0.0084).abs() < 0.001, "70% excitatory → 0.0084, got {a_minus_low}");

        // Highly excitatory (1.0) → full ratio → more depression
        let a_minus_high = adapt_stdp_a_minus(0.01, 1.0);
        assert!(a_minus_high > a_minus_low, "more excitatory → more depression");
    }

    // ── Session O: Adaptive Eligibility Decay ──

    #[test]
    fn elig_decay_short_context() {
        // 5 chars → elig_decay = 1.0 - 0.2 = 0.80
        let decay = adapt_elig_decay(5);
        assert!((decay - 0.80).abs() < 0.001, "5 chars → 0.80, got {decay}");
    }

    #[test]
    fn elig_decay_medium_context() {
        // 20 chars → elig_decay = 1.0 - 0.05 = 0.95
        let decay = adapt_elig_decay(20);
        assert!((decay - 0.95).abs() < 0.001, "20 chars → 0.95, got {decay}");
    }

    #[test]
    fn elig_decay_long_context() {
        // 100 chars → elig_decay = 1.0 - 0.01 = 0.99
        let decay = adapt_elig_decay(100);
        assert!((decay - 0.99).abs() < 0.001, "100 chars → 0.99, got {decay}");
    }

    #[test]
    fn elig_decay_fallback_zero() {
        let decay = adapt_elig_decay(0);
        assert!((decay - 0.95).abs() < f32::EPSILON, "0 → fallback 0.95, got {decay}");
    }

    // ── Session O: Adaptive Initial Weights ──

    #[test]
    fn initial_weights_xavier_scaling() {
        // fan_in = 100 * 0.05 = 5 → w = 1/sqrt(5) ≈ 0.447
        let w = adapt_initial_weights(100, 0.05);
        assert!((w - 0.447).abs() < 0.01, "fan_in=5 → w≈0.447, got {w}");

        // fan_in = 10000 * 0.05 = 500 → w = 1/sqrt(500) ≈ 0.0447
        let w_large = adapt_initial_weights(10000, 0.05);
        assert!((w_large - 0.0447).abs() < 0.01, "fan_in=500 → w≈0.0447, got {w_large}");
    }

    #[test]
    fn initial_weights_clamped() {
        // Very small fan_in → clamped to 0.5
        let w_small = adapt_initial_weights(1, 0.01);
        // fan_in = 0.01 → 1/sqrt(1.0) = 1.0 → clamped to 0.5
        assert!((w_small - 0.5).abs() < f32::EPSILON, "tiny fan_in → clamped to 0.5, got {w_small}");

        // Huge fan_in → clamped to 0.01
        let w_huge = adapt_initial_weights(1_000_000, 1.0);
        // fan_in = 1M → 1/sqrt(1M) = 0.001 → clamped to 0.01
        assert!((w_huge - 0.01).abs() < f32::EPSILON, "huge fan_in → clamped to 0.01, got {w_huge}");
    }

    // ── Session O: Adaptive Connection Probability ──

    #[test]
    fn conn_prob_derives_from_target() {
        // target=0.1, mean_weight=0.1, pre_size=1000
        // prob = 0.1 / (0.1 * 1000) = 0.001 → clamped to 0.01
        let prob = adapt_conn_prob(0.1, 0.1, 1000);
        assert!((prob - 0.01).abs() < f32::EPSILON, "0.1/(0.1*1000)=0.001 → clamped 0.01, got {prob}");

        // target=0.1, mean_weight=0.1, pre_size=100
        // prob = 0.1 / (0.1 * 100) = 0.01
        let prob_100 = adapt_conn_prob(0.1, 0.1, 100);
        assert!((prob_100 - 0.01).abs() < f32::EPSILON, "got {prob_100}");
    }

    #[test]
    fn conn_prob_clamped_to_range() {
        // Very small pre → high prob → clamped to 0.3
        let prob_small = adapt_conn_prob(0.1, 0.01, 10);
        // 0.1 / (0.01 * 10) = 1.0 → clamped to 0.3
        assert!((prob_small - 0.3).abs() < f32::EPSILON, "high prob → clamped 0.3, got {prob_small}");

        // Fallback for zero pre_size
        let prob_zero = adapt_conn_prob(0.1, 0.1, 0);
        assert!((prob_zero - 0.05).abs() < f32::EPSILON, "zero pre → fallback 0.05, got {prob_zero}");
    }

    // ── Session O: Adaptive Middle Noise ──

    #[test]
    fn middle_noise_scales_with_weight_std() {
        // std=0.05 → noise = 0.05 * 2.0 = 0.10
        let stats = WeightStats {
            mean: 0.1, std: 0.05, min: 0.01, max: 0.3,
            median: 0.1, active_count: 1000, total_count: 1000,
        };
        let noise = adapt_middle_noise(&stats);
        assert!((noise - 0.10).abs() < 0.001, "std=0.05 → noise=0.10, got {noise}");
    }

    #[test]
    fn middle_noise_clamped() {
        // Very tight weights (std=0.001) → noise = 0.002 → clamped to 0.01
        let tight = WeightStats {
            mean: 0.1, std: 0.001, min: 0.099, max: 0.101,
            median: 0.1, active_count: 1000, total_count: 1000,
        };
        let noise_tight = adapt_middle_noise(&tight);
        assert!((noise_tight - 0.01).abs() < f32::EPSILON, "tight → 0.01, got {noise_tight}");

        // Very spread weights (std=0.3) → noise = 0.6 → clamped to 0.3
        let spread = WeightStats {
            mean: 0.5, std: 0.3, min: 0.01, max: 1.0,
            median: 0.5, active_count: 1000, total_count: 1000,
        };
        let noise_spread = adapt_middle_noise(&spread);
        assert!((noise_spread - 0.3).abs() < f32::EPSILON, "spread → 0.3, got {noise_spread}");
    }

    #[test]
    fn middle_noise_fallback_empty() {
        let stats = WeightStats::empty(100);
        let noise = adapt_middle_noise(&stats);
        assert!((noise - 0.1).abs() < f32::EPSILON, "empty → fallback 0.1, got {noise}");
    }

    // ── Session O: count_network_derived updated ──

    #[test]
    fn count_derived_session_o_free_v1() {
        // Free mode v1: 23 truly + 2 partially = 25
        // 7 base + 3 L + 5 M + 2 N + 6 O
        let mut args = LabArgs::default();
        args.free = true;
        let (truly, partially, total) = count_network_derived(&args);
        assert_eq!(truly, 30, "30 truly derived (7+3+5+2+6+7Q), got {truly}");
        assert_eq!(partially, 1, "1 partially derived");
        assert_eq!(total, 31);
    }

    #[test]
    fn count_derived_session_o_free_v2_td() {
        // Free + v2 (all on): 33 truly + 2 partially = 35
        // 23 base + 4 TD + 3 STP + 2 osc + 1 GJ
        let mut args = LabArgs::default();
        args.free = true;
        args.v2 = true;
        let (truly, partially, total) = count_network_derived(&args);
        assert_eq!(truly, 40, "40 truly derived (30+4+3+2+1), got {truly}");
        assert_eq!(partially, 1, "1 partially derived");
        assert_eq!(total, 41);
    }

    // ── Session P: Adaptive STP tau_f ──

    #[test]
    fn stp_tau_f_scales_with_firing_rate() {
        // High firing rate → short ISI → shorter tau_f
        let high_rate = adapt_stp_tau_f(0.5); // ISI=2000ms → tau_f=6000 → clamped to 5000
        let mid_rate = adapt_stp_tau_f(0.2); // ISI=5000ms → tau_f=15000 → clamped to 5000
        let moderate = adapt_stp_tau_f(1.0); // ISI=1000ms → tau_f=3000
        assert!(moderate < high_rate, "higher rate → shorter tau_f: {moderate} < {high_rate}");
        assert!(moderate >= 500.0, "tau_f floor at 500ms, got {moderate}");
        assert!((moderate - 3000.0).abs() < 0.1, "1.0 Hz → tau_f=3000, got {moderate}");
        // At firing rate 0.2 Hz, ISI=5s → tau_f = 15s → clamped to 5000
        assert_eq!(mid_rate, 5000.0, "low rate → clamped at ceiling");
    }

    #[test]
    fn stp_tau_f_default_when_no_firing() {
        // Zero firing → default 1500ms
        assert_eq!(adapt_stp_tau_f(0.0), 1500.0);
        assert_eq!(adapt_stp_tau_f(0.0001), 1500.0);
    }

    // ── Session P: Adaptive STP tau_d ──

    #[test]
    fn stp_tau_d_maintains_ratio_with_tau_f() {
        // tau_d = tau_f / 7.5 — preserves biological ratio
        let tau_f = 1500.0;
        let tau_d = adapt_stp_tau_d(tau_f);
        assert!((tau_d - 200.0).abs() < 0.1, "default ratio: tau_d=200 for tau_f=1500, got {tau_d}");

        // Different tau_f → different tau_d, same ratio
        let tau_f2 = 3000.0;
        let tau_d2 = adapt_stp_tau_d(tau_f2);
        assert!((tau_d2 - 400.0).abs() < 0.1, "scaled ratio: tau_d=400 for tau_f=3000, got {tau_d2}");
    }

    #[test]
    fn stp_tau_d_clamped_at_extremes() {
        // Very small tau_f → tau_d clamped at 50ms
        assert_eq!(adapt_stp_tau_d(100.0), 50.0);
        // Very large tau_f → tau_d clamped at 1000ms
        assert_eq!(adapt_stp_tau_d(10000.0), 1000.0);
    }

    // ── Session P: Adaptive STP u_base ──

    #[test]
    fn stp_u_base_tracks_firing_rate() {
        // At target rate → u_base = 1.0 (clamped to 0.5)
        let at_target = adapt_stp_u_base(0.1, 0.1);
        assert!((at_target - 0.5).abs() < f32::EPSILON, "at target → clamped 0.5, got {at_target}");

        // Below target → lower release probability
        let below = adapt_stp_u_base(0.01, 0.1);
        assert!((below - 0.1).abs() < f32::EPSILON, "below target → 0.1, got {below}");

        // Very low → floor at 0.05
        let very_low = adapt_stp_u_base(0.001, 0.1);
        assert!((very_low - 0.05).abs() < 0.01, "very low → 0.05, got {very_low}");
    }

    #[test]
    fn stp_u_base_default_when_zero_target() {
        assert_eq!(adapt_stp_u_base(0.1, 0.0), 0.2);
    }

    // ── Session P: Adaptive Theta Frequency ──

    #[test]
    fn theta_scales_with_context_length() {
        // Short context → higher theta (faster cycling)
        let short = adapt_theta_freq(5, 5.0, 0.001);
        let long = adapt_theta_freq(50, 5.0, 0.001);
        assert!(short > long, "shorter context → higher theta: {short} > {long}");
        assert!(short >= 3.0 && short <= 12.0, "theta in [3,12], got {short}");
        assert!(long >= 3.0 && long <= 12.0, "theta in [3,12], got {long}");
    }

    #[test]
    fn theta_default_when_no_context() {
        assert_eq!(adapt_theta_freq(0, 5.0, 0.001), 7.0);
        assert_eq!(adapt_theta_freq(10, 0.0, 0.001), 7.0);
        assert_eq!(adapt_theta_freq(10, 5.0, 0.0), 7.0);
    }

    // ── Session P: Adaptive Gamma Frequency ──

    #[test]
    fn gamma_adapts_from_correlation() {
        // Positive correlation → higher gamma
        let positive = adapt_gamma_freq(40.0, 0.8);
        assert!(positive > 40.0, "positive correlation → higher gamma, got {positive}");
        assert!(positive <= 80.0, "gamma capped at 80, got {positive}");

        // Negative correlation → lower gamma
        let negative = adapt_gamma_freq(40.0, -0.5);
        assert!(negative < 40.0, "negative correlation → lower gamma, got {negative}");
        assert!(negative >= 20.0, "gamma floored at 20, got {negative}");

        // Zero correlation → unchanged
        let neutral = adapt_gamma_freq(40.0, 0.0);
        assert!((neutral - 40.0).abs() < f32::EPSILON, "zero correlation → 40 Hz, got {neutral}");
    }

    #[test]
    fn gamma_clamped_at_bounds() {
        // Extreme positive
        let extreme_pos = adapt_gamma_freq(40.0, 10.0);
        assert_eq!(extreme_pos, 80.0, "extreme positive → capped at 80");

        // Extreme negative
        let extreme_neg = adapt_gamma_freq(40.0, -10.0);
        assert_eq!(extreme_neg, 20.0, "extreme negative → floored at 20");
    }

    // ── Session P: Adaptive Gap Junction Rates ──

    #[test]
    fn gj_rates_adapt_from_synchrony() {
        // Zero synchrony → base rates
        let (ltp0, ltd0, thresh0) = adapt_gj_rates(0.0);
        assert!((ltp0 - 0.001).abs() < 1e-6, "zero sync → base ltp 0.001, got {ltp0}");
        assert!((ltd0 - 0.005).abs() < 1e-6, "zero sync → base ltd 0.005, got {ltd0}");
        assert!((thresh0 - 0.5).abs() < f32::EPSILON, "zero sync → base threshold 0.5, got {thresh0}");

        // High synchrony → higher LTP, lower LTD, lower threshold
        let (ltp_h, ltd_h, thresh_h) = adapt_gj_rates(0.5);
        assert!(ltp_h > ltp0, "more sync → higher ltp: {ltp_h} > {ltp0}");
        assert!(ltd_h < ltd0, "more sync → lower ltd: {ltd_h} < {ltd0}");
        assert!(thresh_h < thresh0, "more sync → lower threshold: {thresh_h} < {thresh0}");
    }

    #[test]
    fn gj_rates_clamped_within_bounds() {
        let (ltp, ltd, thresh) = adapt_gj_rates(1.0);
        assert!(ltp >= 0.0001 && ltp <= 0.01, "ltp in bounds, got {ltp}");
        assert!(ltd >= 0.0001 && ltd <= 0.01, "ltd in bounds, got {ltd}");
        assert!(thresh >= 0.2 && thresh <= 0.8, "threshold in bounds, got {thresh}");
    }

    // ── Session P: count_network_derived with selective v2 features ──

    #[test]
    fn count_derived_session_p_selective_features() {
        // Free + v2 but no STP, no osc, no GJ: only TD counts
        let mut args = LabArgs::default();
        args.free = true;
        args.v2 = true;
        args.no_stp = true;
        args.no_osc = true;
        args.no_gj = true;
        let (truly, _, _) = count_network_derived(&args);
        assert_eq!(truly, 34, "30 base + 4 TD only, got {truly}");

        // Free + v2 with STP but no osc/GJ/TD
        let mut args2 = LabArgs::default();
        args2.free = true;
        args2.v2 = true;
        args2.no_td = true;
        args2.no_osc = true;
        args2.no_gj = true;
        let (truly2, _, _) = count_network_derived(&args2);
        assert_eq!(truly2, 33, "30 base + 3 STP only, got {truly2}");
    }

    // ── Session Q: Metal Kernel Liberation ──

    #[test]
    fn grid_size_scales_with_alive_count() {
        // 64 neurons → grid 4 (minimum)
        assert_eq!(adapt_grid_size(64), 4);
        // 512 neurons → grid 8 (default)
        assert_eq!(adapt_grid_size(512), 8);
        // 4096 neurons → grid 16 (maximum)
        assert_eq!(adapt_grid_size(4096), 16);
        // Very small → clamped at 4
        assert_eq!(adapt_grid_size(8), 4);
        // Very large → clamped at 16
        assert_eq!(adapt_grid_size(100_000), 16);
    }

    #[test]
    fn grid_size_monotonic_increase() {
        let g1 = adapt_grid_size(100);
        let g2 = adapt_grid_size(1000);
        let g3 = adapt_grid_size(10000);
        assert!(g1 <= g2, "grid should grow with alive count: {g1} <= {g2}");
        assert!(g2 <= g3, "grid should grow with alive count: {g2} <= {g3}");
    }

    #[test]
    fn death_pressure_mode_from_accuracy() {
        // Improving accuracy → balanced mode (2)
        assert_eq!(adapt_death_pressure_mode(0.5, 0.3), 2);
        // Declining accuracy → strict mode (1)
        assert_eq!(adapt_death_pressure_mode(0.3, 0.5), 1);
        // Stable accuracy → original max mode (0)
        assert_eq!(adapt_death_pressure_mode(0.5, 0.5), 0);
        // Small change within threshold → stable
        assert_eq!(adapt_death_pressure_mode(0.505, 0.5), 0);
    }

    #[test]
    fn death_pressure_mode_all_three_work() {
        // Verify all 3 modes are reachable
        let modes: Vec<u32> = vec![
            adapt_death_pressure_mode(0.6, 0.3), // improving
            adapt_death_pressure_mode(0.3, 0.6), // declining
            adapt_death_pressure_mode(0.5, 0.5), // stable
        ];
        assert!(modes.contains(&0), "mode 0 should be reachable");
        assert!(modes.contains(&1), "mode 1 should be reachable");
        assert!(modes.contains(&2), "mode 2 should be reachable");
    }

    #[test]
    fn growth_activity_weight_balanced() {
        // Equal activity → 0.5
        let w = adapt_growth_activity_weight(1.0, 1.0);
        assert!((w - 0.5).abs() < 0.001, "equal → 0.5, got {w}");
        // High pre → >0.5
        let w_pre = adapt_growth_activity_weight(3.0, 1.0);
        assert!(w_pre > 0.7, "high pre → >0.7, got {w_pre}");
        // High post → <0.5
        let w_post = adapt_growth_activity_weight(1.0, 3.0);
        assert!(w_post < 0.3, "high post → <0.3, got {w_post}");
    }

    #[test]
    fn growth_activity_weight_zero_fallback() {
        let w = adapt_growth_activity_weight(0.0, 0.0);
        assert!((w - 0.5).abs() < 0.001, "zero → fallback 0.5, got {w}");
    }

    #[test]
    fn birth_sigmoid_k_from_occupancy() {
        // Low occupancy → gentle sigmoid
        let k_low = adapt_birth_sigmoid_k(100, 1000);
        assert!(k_low < 4.0, "low occupancy → gentle k, got {k_low}");
        // High occupancy → steep sigmoid
        let k_high = adapt_birth_sigmoid_k(900, 1000);
        assert!(k_high > 8.0, "high occupancy → steep k, got {k_high}");
    }

    #[test]
    fn birth_sigmoid_k_bounds() {
        // Empty → minimum
        let k_min = adapt_birth_sigmoid_k(0, 1000);
        assert_eq!(k_min, 1.0);
        // Full → near maximum
        let k_max = adapt_birth_sigmoid_k(1000, 1000);
        assert_eq!(k_max, 11.0);
    }

    #[test]
    fn outgoing_ratio_uncapped_extremes() {
        // Session Q: ratio now uses natural [0.0, 1.0] bounds
        let weights: Vec<f32> = vec![0.2; 1000];
        let pre_all = vec![1.0; 100];
        let post_zero = vec![0.0; 100]; // all zero → fall through to 1.0 default
        let params = compute_adaptive_neurogenesis(&pre_all, &post_zero, 100, 120, &weights);
        assert!(params.outgoing_ratio == 0.5,
            "Zero post → both fall to default 1.0 → ratio=0.5, got {}", params.outgoing_ratio);

        // Both active → ratio reflects mean_pre / (mean_pre + mean_post)
        let pre_high = vec![0.8; 100];
        let post_low = vec![0.2; 100];
        let p2 = compute_adaptive_neurogenesis(&pre_high, &post_low, 100, 120, &weights);
        assert!(p2.outgoing_ratio > 0.7, "high pre / low post → >0.7, got {}", p2.outgoing_ratio);
    }

    #[test]
    fn min_conn_count_percentile_based() {
        // Uniform weights → p10 close to median → high multiplier
        let uniform: Vec<f32> = (1..=100).map(|i| i as f32 * 0.01).collect();
        let mc_uniform = adapt_min_connection_count(&uniform, 50);
        assert!(mc_uniform >= 1.0, "min conn count >= 1.0, got {mc_uniform}");

        // Skewed weights → p10 far from median → low multiplier
        let mut skewed: Vec<f32> = vec![0.001; 50];
        skewed.extend(vec![0.5; 50]);
        skewed.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
        let mc_skewed = adapt_min_connection_count(&skewed, 50);
        assert!(mc_skewed < mc_uniform,
            "skewed should have lower min_conn than uniform: {} < {}", mc_skewed, mc_uniform);
    }

    #[test]
    fn min_conn_count_sparse_fallback() {
        // Very few weights → fallback to 1.0
        let sparse: Vec<f32> = vec![0.1; 5];
        assert_eq!(adapt_min_connection_count(&sparse, 10), 1.0);
        // Zero cpn → fallback to 1.0
        assert_eq!(adapt_min_connection_count(&vec![0.1; 100], 0), 1.0);
    }

    #[test]
    fn count_derived_session_q_free_v1() {
        // Free mode v1: 30 truly + 1 partially = 31
        let mut args = LabArgs::default();
        args.free = true;
        let (truly, partially, total) = count_network_derived(&args);
        assert_eq!(truly, 30, "30 truly derived (23 base + 7 Session Q), got {truly}");
        assert_eq!(partially, 1, "1 partially derived (growth_weight)");
        assert_eq!(total, 31);
    }

    #[test]
    fn count_derived_session_q_free_v2_all() {
        // Free + v2 (all on): 40 truly + 1 partially = 41
        let mut args = LabArgs::default();
        args.free = true;
        args.v2 = true;
        let (truly, partially, total) = count_network_derived(&args);
        assert_eq!(truly, 40, "40 truly derived (30+4+3+2+1), got {truly}");
        assert_eq!(partially, 1, "1 partially derived");
        assert_eq!(total, 41);
    }
}
