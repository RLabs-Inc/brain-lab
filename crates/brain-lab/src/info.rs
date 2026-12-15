//! Info subcommand implementation for brain-lab.
//!
//! Provides non-experiment query displays:
//! - `--show-presets`: table of all text presets
//! - `--show-freedom`: table of freedom levels 1-5
//! - `--show-signals`: table of signal waveforms
//! - `--estimate <MIDDLE>`: memory/synapse/runtime estimates
//! - `--show-gpu`: Metal GPU device info

use crate::cli::{InfoArgs, DEFAULT_CPN, MAX_SYNAPSES};
use brain_gpu::gpu_info;
use brain_tasks::{InputSignal, TextPreset};
use brain_viz::{box_header, box_section, box_line, box_footer, format_number, format_compact};

// ────────────────────────────────────────────────────────────────
// Public entry point
// ────────────────────────────────────────────────────────────────

/// Handle the `brain-lab info` subcommand. Returns the output as a String
/// (for testability) rather than printing directly.
pub fn handle_info(args: &InfoArgs) -> String {
    let mut sections: Vec<String> = Vec::new();

    if args.show_presets {
        sections.push(render_presets());
    }
    if args.show_freedom {
        sections.push(render_freedom());
    }
    if args.show_signals {
        sections.push(render_signals());
    }
    if let Some(middle) = args.estimate {
        sections.push(render_estimate(middle));
    }
    if args.show_gpu {
        sections.push(render_gpu());
    }
    if args.show_continuous {
        sections.push(render_continuous());
    }
    if args.show_sparse {
        sections.push(render_sparse());
    }

    // If no flags given, show a helpful hint
    if sections.is_empty() {
        sections.push(
            "No info flags specified. Try:\n  \
             brain-lab info --show-presets\n  \
             brain-lab info --show-freedom\n  \
             brain-lab info --show-signals\n  \
             brain-lab info --estimate 50000\n  \
             brain-lab info --show-gpu\n  \
             brain-lab info --show-continuous\n  \
             brain-lab info --show-sparse"
                .to_string(),
        );
    }

    sections.join("\n")
}

// ────────────────────────────────────────────────────────────────
// Preset table
// ────────────────────────────────────────────────────────────────

/// All built-in preset names in display order.
const PRESET_NAMES: &[&str] = &[
    "micro", "l1", "l2", "l3", "l4", "l5", "cat", "rhyme", "rabbit", "fox", "bear", "all",
];

/// Render the text presets table with box drawing.
fn render_presets() -> String {
    let width = 78;
    let mut lines = Vec::new();

    lines.push(box_header("TEXT PRESETS", width));
    lines.push(box_line(
        &format!(
            "{:<8} {:<40} {:>6} {:>5}",
            "Name", "Base Text", "Chars", "Vocab"
        ),
        width,
    ));
    lines.push(box_section("", width));

    for &name in PRESET_NAMES {
        let preset = TextPreset::from_name(name);
        let expanded = preset.expanded_text();
        let chars: Vec<char> = expanded.chars().collect();
        let char_count = chars.len();

        let mut unique: Vec<char> = chars.clone();
        unique.sort();
        unique.dedup();
        let vocab_size = unique.len();

        // Truncate base text for display
        let base = preset.base_text();
        let display_text = if base.is_empty() {
            "(rabbit + fox + bear combined)".to_string()
        } else if base.len() > 38 {
            format!("{}...", &base[..35])
        } else {
            base.to_string()
        };

        lines.push(box_line(
            &format!(
                "{:<8} {:<40} {:>6} {:>5}",
                name,
                display_text,
                format_number(char_count),
                vocab_size
            ),
            width,
        ));
    }

    lines.push(box_footer(width));
    lines.join("\n")
}

// ────────────────────────────────────────────────────────────────
// Freedom levels table
// ────────────────────────────────────────────────────────────────

/// Render the freedom levels table.
fn render_freedom() -> String {
    let width = 78;
    let mut lines = Vec::new();

    lines.push(box_header("FREEDOM LEVELS", width));
    lines.push(box_line(
        &format!(
            "{:<5} {:<8} {:>7} {:>6} {:<10} {:>5} {:<10} {:<7} {:>3}",
            "Level", "Text", "Middle", "Epochs", "Encoding", "Noise", "Schedule", "Signal", "V2"
        ),
        width,
    ));
    lines.push(box_section("", width));

    struct FreedomLevel {
        level: u32,
        text: &'static str,
        middle: usize,
        epochs: usize,
        enc: &'static str,
        noise: f32,
        sched: &'static str,
        signal: &'static str,
        v2: bool,
    }

    let levels: &[FreedomLevel] = &[
        FreedomLevel { level: 1, text: "micro", middle: 10_000, epochs: 10, enc: "contiguous", noise: 0.0, sched: "-", signal: "-", v2: false },
        FreedomLevel { level: 2, text: "l1", middle: 30_000, epochs: 50, enc: "scrambled", noise: 0.0, sched: "-", signal: "-", v2: false },
        FreedomLevel { level: 3, text: "l3", middle: 50_000, epochs: 100, enc: "synapse", noise: 0.3, sched: "constant", signal: "-", v2: false },
        FreedomLevel { level: 4, text: "rabbit", middle: 80_000, epochs: 200, enc: "synapse", noise: 0.4, sched: "curriculum", signal: "burst3", v2: true },
        FreedomLevel { level: 5, text: "all", middle: 100_000, epochs: 300, enc: "synapse", noise: 0.5, sched: "curriculum", signal: "burst5", v2: true },
    ];

    for fl in levels {
        let FreedomLevel { level, text, middle, epochs, enc, noise, sched, signal, v2 } = fl;
        let noise_str = if *noise > 0.0 {
            format!("{:.1}", noise)
        } else {
            "-".to_string()
        };
        let v2_str = if *v2 { "yes" } else { "no" };
        lines.push(box_line(
            &format!(
                "{:<5} {:<8} {:>7} {:>6} {:<10} {:>5} {:<10} {:<7} {:>3}",
                level,
                text,
                format_compact(*middle),
                epochs,
                enc,
                noise_str,
                sched,
                signal,
                v2_str
            ),
            width,
        ));
    }

    lines.push(box_line("", width));
    lines.push(box_line(
        "Usage: brain-lab --freedom 3   (overrides text, middle, epochs, etc.)",
        width,
    ));
    lines.push(box_footer(width));
    lines.join("\n")
}

// ────────────────────────────────────────────────────────────────
// Signal waveforms table
// ────────────────────────────────────────────────────────────────

/// Render the signal waveforms table.
fn render_signals() -> String {
    let width = 78;
    let mut lines = Vec::new();

    lines.push(box_header("SIGNAL WAVEFORMS", width));
    lines.push(box_line(
        &format!(
            "{:<10} {:>5} {:<30} {}",
            "Name", "Steps", "Pattern (mA)", "Description"
        ),
        width,
    ));
    lines.push(box_section("", width));

    struct SignalInfo {
        name: &'static str,
        constructor: fn() -> InputSignal,
        desc: &'static str,
    }

    let signals: &[SignalInfo] = &[
        SignalInfo { name: "pulse", constructor: InputSignal::pulse, desc: "Single reliable injection" },
        SignalInfo { name: "burst3", constructor: InputSignal::burst3, desc: "Decreasing onset burst" },
        SignalInfo { name: "burst5", constructor: InputSignal::burst5, desc: "Strong decreasing burst" },
        SignalInfo { name: "ramp", constructor: InputSignal::ramp, desc: "Gradually increasing" },
        SignalInfo { name: "sine4", constructor: InputSignal::sine4, desc: "Oscillatory (with negative)" },
        SignalInfo { name: "plateau", constructor: InputSignal::plateau, desc: "Sustained constant" },
    ];

    for si in signals {
        let sig = (si.constructor)();
        let pattern: Vec<String> = sig.pattern.iter().map(|v| format!("{:.0}", v)).collect();
        let pattern_str = format!("[{}]", pattern.join(", "));
        lines.push(box_line(
            &format!(
                "{:<10} {:>5} {:<30} {}",
                si.name,
                sig.steps(),
                pattern_str,
                si.desc
            ),
            width,
        ));
    }

    lines.push(box_line("", width));
    lines.push(box_line(
        "Usage: brain-lab --signal burst3   (default: pulse)",
        width,
    ));
    lines.push(box_footer(width));
    lines.join("\n")
}

// ────────────────────────────────────────────────────────────────
// Memory/synapse estimation
// ────────────────────────────────────────────────────────────────

/// Bytes per synapse (weight f32 + pre u32 + post u32 + gain f32 + traces 2×f32 + elig f32).
const BYTES_PER_SYNAPSE: usize = 4 + 4 + 4 + 4 + 8 + 4; // 28 bytes

/// Bytes per neuron (v f32 + u f32 + i_ext f32 + spike u32 + traces 2×f32 + type u32).
const BYTES_PER_NEURON: usize = 4 + 4 + 4 + 4 + 8 + 4; // 28 bytes

/// Render memory and synapse estimates for a given middle neuron count.
fn render_estimate(middle: usize) -> String {
    let width = 78;
    let mut lines = Vec::new();

    lines.push(box_header("RESOURCE ESTIMATE", width));

    // Use default parameters for estimation
    let cpn = DEFAULT_CPN.min(middle); // cap CPN at middle size
    let io_size = (middle as f32 * 0.2) as usize; // default 20% ratio
    let input_prob = 0.05_f64;
    let output_prob = 0.05_f64;
    let recurrent_prob = (cpn as f64 / middle as f64).min(1.0);

    let est_input = (io_size as f64) * (middle as f64) * input_prob;
    let est_output = (middle as f64) * (io_size as f64) * output_prob;
    let est_recurrent = (middle as f64) * (middle as f64) * recurrent_prob;
    let est_total = est_input + est_output + est_recurrent;

    let total_neurons = io_size * 2 + middle; // input + output + middle
    let total_synapses = est_total as usize;

    let synapse_mem_mb = (total_synapses * BYTES_PER_SYNAPSE) as f64 / (1024.0 * 1024.0);
    let neuron_mem_mb = (total_neurons * BYTES_PER_NEURON) as f64 / (1024.0 * 1024.0);
    let total_mem_mb = synapse_mem_mb + neuron_mem_mb;

    // Runtime estimate: ~0.5s per epoch per 50K middle neurons on M1 Max
    let time_per_epoch_s = (middle as f64 / 50_000.0) * 0.5;

    lines.push(box_section("Network", width));
    lines.push(box_line(
        &format!("  Middle neurons:    {}", format_number(middle)),
        width,
    ));
    lines.push(box_line(
        &format!("  IO neurons:        {} (input + output)", format_number(io_size * 2)),
        width,
    ));
    lines.push(box_line(
        &format!("  Total neurons:     {}", format_number(total_neurons)),
        width,
    ));
    lines.push(box_line(
        &format!("  CPN (default):     {}", format_number(cpn)),
        width,
    ));

    lines.push(box_section("Synapses", width));
    lines.push(box_line(
        &format!(
            "  Input → Middle:    {} (prob {:.2})",
            format_compact(est_input as usize),
            input_prob
        ),
        width,
    ));
    lines.push(box_line(
        &format!(
            "  Middle → Output:   {} (prob {:.2})",
            format_compact(est_output as usize),
            output_prob
        ),
        width,
    ));
    lines.push(box_line(
        &format!(
            "  Middle ↺ Middle:   {} (CPN {})",
            format_compact(est_recurrent as usize),
            format_number(cpn)
        ),
        width,
    ));
    lines.push(box_line(
        &format!("  Total synapses:    {}", format_number(total_synapses)),
        width,
    ));

    let over_limit = est_total > MAX_SYNAPSES as f64;
    if over_limit {
        lines.push(box_line(
            &format!(
                "  WARNING: exceeds {:.1}B synapse limit!",
                MAX_SYNAPSES as f64 / 1_000_000_000.0
            ),
            width,
        ));
    }

    lines.push(box_section("Memory", width));
    lines.push(box_line(
        &format!("  Synapse buffers:   {:.0} MB", synapse_mem_mb),
        width,
    ));
    lines.push(box_line(
        &format!("  Neuron buffers:    {:.1} MB", neuron_mem_mb),
        width,
    ));
    lines.push(box_line(
        &format!("  Estimated total:   {:.0} MB ({:.1} GB)", total_mem_mb, total_mem_mb / 1024.0),
        width,
    ));

    lines.push(box_section("Performance (M1 Max estimate)", width));
    lines.push(box_line(
        &format!("  Per epoch:         {:.2}s", time_per_epoch_s),
        width,
    ));
    lines.push(box_line(
        &format!(
            "  100 epochs:        {}",
            format_duration_estimate(time_per_epoch_s * 100.0)
        ),
        width,
    ));
    lines.push(box_line(
        &format!(
            "  500 epochs:        {}",
            format_duration_estimate(time_per_epoch_s * 500.0)
        ),
        width,
    ));

    lines.push(box_footer(width));
    lines.join("\n")
}

/// Format a duration estimate in human-readable form.
fn format_duration_estimate(seconds: f64) -> String {
    if seconds < 60.0 {
        format!("{:.0}s", seconds)
    } else if seconds < 3600.0 {
        let mins = seconds / 60.0;
        format!("{:.1} min", mins)
    } else {
        let hours = seconds / 3600.0;
        format!("{:.1} hours", hours)
    }
}

// ────────────────────────────────────────────────────────────────
// GPU info
// ────────────────────────────────────────────────────────────────

/// Render GPU device information.
fn render_gpu() -> String {
    let width = 78;
    let mut lines = Vec::new();

    lines.push(box_header("GPU INFO", width));

    // Try to get Metal device info via brain-gpu's lightweight query
    match gpu_info() {
        Some((name, mem_bytes)) => {
            let mem_mb = mem_bytes / 1_000_000;
            let mem_gb = mem_mb as f64 / 1_000.0;

            lines.push(box_line(
                &format!("  Device:            {}", name),
                width,
            ));
            lines.push(box_line(
                &format!("  Memory:            {} MB ({:.1} GB)", format_number(mem_mb as usize), mem_gb),
                width,
            ));
            lines.push(box_line(
                &format!(
                    "  Max synapse cap:   {} ({:.1}B)",
                    format_number(MAX_SYNAPSES as usize),
                    MAX_SYNAPSES as f64 / 1_000_000_000.0
                ),
                width,
            ));

            // Estimate max middle neurons that fit
            // Dominant cost: recurrent synapses = middle × CPN (when CPN < middle)
            // Total synapses ≈ middle × CPN + 2 × io × middle × 0.05
            // Solve for middle from synapse limit (dominant constraint)
            let max_middle_by_synapses = (MAX_SYNAPSES as f64 / DEFAULT_CPN as f64) as usize;
            // Memory constraint: total_synapses × BYTES_PER_SYNAPSE < usable_mem
            let usable_bytes = mem_bytes as f64 * 0.8;
            let max_synapses_by_mem = (usable_bytes / BYTES_PER_SYNAPSE as f64) as usize;
            let max_middle_by_mem = max_synapses_by_mem / DEFAULT_CPN;
            let max_middle = max_middle_by_mem.min(max_middle_by_synapses);

            lines.push(box_line(
                &format!(
                    "  Est. max middle:   ~{} neurons",
                    format_compact(max_middle)
                ),
                width,
            ));
        }
        None => {
            lines.push(box_line("  No Metal GPU available", width));
        }
    }

    lines.push(box_footer(width));
    lines.join("\n")
}

// ────────────────────────────────────────────────────────────────
// Continuous mode info
// ────────────────────────────────────────────────────────────────

/// Render continuous mode parameters and paradigm overview.
fn render_continuous() -> String {
    let width = 78;
    let mut lines = Vec::new();

    lines.push(box_header("CONTINUOUS SIMULATION MODE", width));

    lines.push(box_section("Paradigm", width));
    lines.push(box_line("  Inject a character at the start of each window.", width));
    lines.push(box_line("  Score once at its end, before revealing the next character.", width));
    lines.push(box_line("  Silence and ties count as abstentions and misses.", width));
    lines.push(box_line("  Coverage is the fraction of windows with a unique prediction.", width));
    lines.push(box_line("  Compare accuracy with the most frequent target in the same window.", width));

    lines.push(box_section("Architecture", width));
    lines.push(box_line(
        "  Single flat neuron array:  [input zone | network zone | output zone]",
        width,
    ));
    lines.push(box_line(
        "  Single flat synapse array: any neuron → any neuron",
        width,
    ));
    lines.push(box_line(
        "  Use --input-weight to adjust the initial sensory projection.",
        width,
    ));

    lines.push(box_section("Token Modes", width));
    lines.push(box_line(
        &format!("{:<10} {}", "neuron", "Each char → fixed non-overlapping input neurons"),
        width,
    ));
    lines.push(box_line(
        &format!("{:<10} {}", "synapse", "Chars share overlapping neurons, meaning in connections"),
        width,
    ));

    lines.push(box_section("Default Intervals (ticks)", width));
    lines.push(box_line(
        &format!(
            "  {:<24} {:>8}    {}",
            "--injection-interval", "50", "Character injection rate"
        ),
        width,
    ));
    lines.push(box_line(
        &format!(
            "  {:<24} {:>8}    {}",
            "--reward-interval", "100", "Reward application rate"
        ),
        width,
    ));
    lines.push(box_line(
        &format!(
            "  {:<24} {:>8}    {}",
            "--observe-interval", "1,000", "State sampling / display"
        ),
        width,
    ));
    lines.push(box_line(
        &format!(
            "  {:<24} {:>8}    {}",
            "--cont-plasticity-interval", "off", "Structural prune/grow"
        ),
        width,
    ));
    lines.push(box_line(
        &format!(
            "  {:<24} {:>8}    {}",
            "--cont-neurogenesis-interval", "off", "Neuron birth/death"
        ),
        width,
    ));

    lines.push(box_section("Performance Estimate", width));
    lines.push(box_line("  Use a bounded run and measure ticks divided by elapsed seconds.", width));
    lines.push(box_line("  Cost depends on active connections, logging and the GPU.", width));

    lines.push(box_section("Example", width));
    lines.push(box_line("  brain-lab --continuous --text micro --middle 600 --cpn 600 \\", width));
    lines.push(box_line("    --input-weight 0.9 --injection-interval 20 --max-ticks 2000", width));

    lines.push(box_footer(width));
    lines.join("\n")
}

// ────────────────────────────────────────────────────────────────
// Sparse GPU dispatch info
// ────────────────────────────────────────────────────────────────

/// Render sparse GPU dispatch information.
fn render_sparse() -> String {
    let width = 78;
    let mut lines = Vec::new();

    lines.push(box_header("SPARSE GPU DISPATCH", width));

    lines.push(box_section("Overview", width));
    lines.push(box_line(
        "  Both paths honor all live slots including newly grown synapses.",
        width,
    ));
    lines.push(box_line(
        "  Dense dispatch checks the mask at each allocated slot.",
        width,
    ));
    lines.push(box_line(
        "  Sparse dispatch processes only ACTIVE synapses via indirection.",
        width,
    ));

    lines.push(box_section("SparseSynapseIndex", width));
    lines.push(box_line(
        "  active_indices[]: dense array of live synapse IDs",
        width,
    ));
    lines.push(box_line(
        "  Rebuilt via hierarchical GPU prefix_sum and compaction",
        width,
    ));
    lines.push(box_line(
        "  Amortized: rebuild only after structural changes (prune/grow)",
        width,
    ));
    lines.push(box_line(
        "  Neuron updates use direct indexing in both modes.",
        width,
    ));

    lines.push(box_section("Metal Kernels (selected)", width));
    lines.push(box_line(
        &format!("  {:<36} {}", "Primitives", "Sparse Variants"),
        width,
    ));
    lines.push(box_line(
        &format!("  {:<36} {}", "sparse_prefix_sum_exclusive", "synapse_transmit_sparse"),
        width,
    ));
    lines.push(box_line(
        &format!("  {:<36} {}", "sparse_compact", "synapse_transmit_v2_no_delay_sparse"),
        width,
    ));
    lines.push(box_line(
        &format!("  {:<36} {}", "sparse_scatter_add_f32", "synapse_transmit_v2_sparse"),
        width,
    ));
    lines.push(box_line(
        &format!("  {:<36} {}", "sparse_gather_f32 / _u32", "stdp_update_sparse"),
        width,
    ));
    lines.push(box_line(
        &format!("  {:<36} {}", "sparse_reduce_sum", "update_eligibility_sparse"),
        width,
    ));
    lines.push(box_line(
        &format!("  {:<36} {}", "sparse_count_nonzero", "reward_stdp_update_sparse"),
        width,
    ));
    lines.push(box_line(
        &format!("  {:<36} {}", "", "apply_reward_sparse"),
        width,
    ));
    lines.push(box_line(
        &format!("  {:<36} {}", "", "apply_multi_chemical_reward_sparse"),
        width,
    ));

    lines.push(box_section("Comparing dispatch modes", width));
    lines.push(box_line("  Compare identical runs with and without --dense.", width));
    lines.push(box_line("  Compaction costs time when few connections have been pruned.", width));

    lines.push(box_section("CLI Flags", width));
    lines.push(box_line(
        "  --dense              Force dense dispatch (disable sparse)",
        width,
    ));
    lines.push(box_line(
        "  Sparse is enabled by default in continuous mode.",
        width,
    ));

    lines.push(box_footer(width));
    lines.join("\n")
}

// ────────────────────────────────────────────────────────────────
// Tests
// ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::InfoArgs;

    fn make_info_args(
        show_presets: bool,
        show_freedom: bool,
        show_signals: bool,
        estimate: Option<usize>,
        show_gpu: bool,
    ) -> InfoArgs {
        InfoArgs {
            show_presets,
            show_freedom,
            show_signals,
            estimate,
            show_gpu,
            show_continuous: false,
            show_sparse: false,
        }
    }

    // ── Preset tests ──

    #[test]
    fn show_presets_lists_all_12() {
        let output = render_presets();
        for &name in PRESET_NAMES {
            assert!(
                output.contains(name),
                "Preset '{}' not found in output",
                name
            );
        }
        assert_eq!(PRESET_NAMES.len(), 12, "Should have exactly 12 presets");
    }

    #[test]
    fn show_presets_has_char_counts() {
        let output = render_presets();
        // micro has 480 chars (8 × 60)
        assert!(output.contains("480"), "micro should show 480 chars");
        // l1 has 540 chars (18 × 30)
        assert!(output.contains("540"), "l1 should show 540 chars");
    }

    #[test]
    fn show_presets_has_vocab_sizes() {
        let output = render_presets();
        // micro has vocab of 5 chars: x, a, b, y, c, ' '
        // Let's verify by computing
        let micro = TextPreset::from_name("micro").expanded_text();
        let mut unique: Vec<char> = micro.chars().collect();
        unique.sort();
        unique.dedup();
        let vocab = unique.len();
        assert!(
            output.contains(&format!("{}", vocab)),
            "micro vocab {} not found",
            vocab
        );
    }

    // ── Freedom tests ──

    #[test]
    fn show_freedom_lists_all_5_levels() {
        let output = render_freedom();
        for level in 1..=5 {
            assert!(
                output.contains(&format!("{}", level)),
                "Level {} not found",
                level
            );
        }
    }

    #[test]
    fn show_freedom_contains_text_names() {
        let output = render_freedom();
        assert!(output.contains("micro"), "Level 1 should show micro");
        assert!(output.contains("rabbit"), "Level 4 should show rabbit");
        assert!(output.contains("all"), "Level 5 should show all");
    }

    // ── Signal tests ──

    #[test]
    fn show_signals_lists_all_6() {
        let output = render_signals();
        let expected = ["pulse", "burst3", "burst5", "ramp", "sine4", "plateau"];
        for name in &expected {
            assert!(
                output.contains(name),
                "Signal '{}' not found in output",
                name
            );
        }
    }

    #[test]
    fn show_signals_shows_patterns() {
        let output = render_signals();
        assert!(output.contains("[250]"), "pulse pattern not found");
        assert!(
            output.contains("[300, 200, 100]"),
            "burst3 pattern not found"
        );
    }

    // ── Estimate tests ──

    #[test]
    fn estimate_50k_produces_reasonable_values() {
        let output = render_estimate(50_000);
        assert!(output.contains("50,000"), "Should show 50,000 middle neurons");
        assert!(output.contains("Synapse"), "Should have Synapse section");
        assert!(output.contains("Memory"), "Should have Memory section");
        assert!(output.contains("MB"), "Should show memory in MB");
    }

    #[test]
    fn estimate_500k_shows_large_values() {
        let output = render_estimate(500_000);
        assert!(output.contains("500,000"), "Should show 500,000 neurons");
        assert!(output.contains("GB"), "Large network should show GB");
    }

    #[test]
    fn estimate_1m_warns_about_limit() {
        // 1M neurons with CPN=1000 → ~1T synapses → way over limit
        let output = render_estimate(1_000_000);
        assert!(
            output.contains("WARNING"),
            "1M neurons should trigger synapse limit warning"
        );
    }

    // ── GPU test ──

    #[test]
    fn show_gpu_renders_without_panic() {
        // This test just verifies it doesn't crash — GPU may or may not be available
        let output = render_gpu();
        assert!(output.contains("GPU INFO"), "Should have GPU INFO header");
    }

    // ── Integration: handle_info ──

    #[test]
    fn handle_info_no_flags_shows_hint() {
        let args = make_info_args(false, false, false, None, false);
        let output = handle_info(&args);
        assert!(
            output.contains("No info flags"),
            "Should show hint when no flags given"
        );
    }

    #[test]
    fn handle_info_multiple_flags() {
        let args = make_info_args(true, true, false, None, false);
        let output = handle_info(&args);
        assert!(output.contains("TEXT PRESETS"), "Should show presets");
        assert!(output.contains("FREEDOM LEVELS"), "Should show freedom");
    }

    // ── Format duration estimate ──

    #[test]
    fn format_duration_seconds() {
        assert_eq!(format_duration_estimate(30.0), "30s");
    }

    #[test]
    fn format_duration_minutes() {
        assert_eq!(format_duration_estimate(150.0), "2.5 min");
    }

    #[test]
    fn format_duration_hours() {
        assert_eq!(format_duration_estimate(7200.0), "2.0 hours");
    }

    // ── Session L: Continuous info ──

    #[test]
    fn show_continuous_renders_all_sections() {
        let output = render_continuous();
        assert!(output.contains("CONTINUOUS SIMULATION MODE"), "Should have header");
        assert!(output.contains("Paradigm"), "Should have Paradigm section");
        assert!(output.contains("Architecture"), "Should have Architecture section");
        assert!(output.contains("Token Modes"), "Should have Token Modes section");
        assert!(output.contains("neuron"), "Should list neuron mode");
        assert!(output.contains("synapse"), "Should list synapse mode");
        assert!(output.contains("Default Intervals"), "Should have intervals section");
        assert!(output.contains("Performance Estimate"), "Should have estimate section");
        assert!(output.contains("Example"), "Should have example section");
    }

    #[test]
    fn handle_info_show_continuous() {
        let args = InfoArgs {
            show_presets: false,
            show_freedom: false,
            show_signals: false,
            estimate: None,
            show_gpu: false,
            show_continuous: true,
            show_sparse: false,
        };
        let output = handle_info(&args);
        assert!(output.contains("CONTINUOUS SIMULATION MODE"), "Should show continuous info");
    }

    // ── Session H: Sparse info ──

    #[test]
    fn show_sparse_renders_all_sections() {
        let output = render_sparse();
        assert!(output.contains("SPARSE GPU DISPATCH"), "Should have header");
        assert!(output.contains("Overview"), "Should have Overview section");
        assert!(output.contains("SparseSynapseIndex"), "Should have index section");
        assert!(output.contains("Metal Kernels"), "Should have kernels section");
        assert!(output.contains("Comparing dispatch modes"), "Should explain comparisons");
        assert!(output.contains("CLI Flags"), "Should have CLI section");
        assert!(output.contains("--dense"), "Should mention --dense flag");
    }

    #[test]
    fn handle_info_show_sparse() {
        let args = InfoArgs {
            show_presets: false,
            show_freedom: false,
            show_signals: false,
            estimate: None,
            show_gpu: false,
            show_continuous: false,
            show_sparse: true,
        };
        let output = handle_info(&args);
        assert!(output.contains("SPARSE GPU DISPATCH"), "Should show sparse info");
    }
}
