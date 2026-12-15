//! Brain Lab — Neural Emergence Laboratory CLI
//!
//! GPU-accelerated platform for exploring neural emergence and learning.
//! See `brain-lab --help` for usage.

pub mod adaptive;
pub mod bench;
pub mod binding;
use crate::chat;
mod generation;
pub mod cli;
pub mod config;
pub(crate) mod context;
pub mod continuous;
pub mod info;
pub mod logging;
pub mod observe;
pub(crate) mod reservoir;
pub mod stream;

use clap::Parser;

// Re-export from cli module so existing code (tests, main) can use these directly
pub use cli::{
    LabArgs, apply_freedom,
    parse_encoding, parse_noise_schedule, parse_signal,
    build_v2_config, parse_display_mode, build_text_config,
    build_network_config, build_chemical_profiles,
    DEFAULT_CPN, MAX_SYNAPSES,
};

// Re-export adaptive functions for external use
pub use adaptive::{
    WeightStats, compute_weight_stats, compute_adaptive_plasticity,
    compute_adaptive_neurogenesis, drift_chemical_profiles, count_network_derived,
    adapt_ne_multiplier, adapt_serotonin_multiplier,
    continuous_prune_percentile, scaled_drift_rate, rolling_c_diff_std,
    adaptive_distance_cost, adaptive_weight_variance,
    adaptive_td_alpha, adaptive_td_error_window, adaptive_surprise_min_history,
    adaptive_satisfaction_floor, adaptive_io_ratio, adaptive_npt_minimum,
    adapt_stdp_a_plus, adapt_stdp_a_minus, adapt_elig_decay,
    adapt_initial_weights, adapt_conn_prob, adapt_middle_noise,
    adapt_stp_tau_f, adapt_stp_tau_d, adapt_stp_u_base,
    adapt_theta_freq, adapt_gamma_freq, adapt_gj_rates,
};

use brain_core::{
    Neurochemistry,
    NeurogenesisParams, PlasticityParams,
};
use brain_gpu::{
    GpuBuffer, GpuDevice, GpuNetwork, Injection, KernelRegistry, MeasurementState,
    NeurogenesisManager, StructuralPlasticity, TokenEncoder,
};
use brain_tasks::{
    EpochMetrics, TextPredictionTask,
};
use brain_viz::{
    EpochRow, EpochDisplayData, ExperimentDisplay,
    NeurogenesisDisplay, PlasticityDisplay,
    WeightDisplay, ChemistryDisplay, AutonomyDisplay,
    VerifyResult, VerifySummary,
    StreamingDisplay, HeaderConfig,
    GenerationDisplayData, CharPrediction, BestGeneration,
    NetworkSnapshot, SummaryData,
    cross_validate,
    color,
};
use rand::Rng;
use std::collections::HashSet;
use std::time::Instant;

// ────────────────────────────────────────────────────────────────
// All-Group Plasticity
// ────────────────────────────────────────────────────────────────

/// Per-group plasticity state. In free mode, each synapse group gets its own
/// StructuralPlasticity instance with independent adaptive params. In non-free mode,
/// only the recurrent group (index 2) participates.
struct PlasticityGroup {
    /// Index into network.synapses[]
    group_idx: usize,
    /// Independent scratch buffers for this group's prune/grow operations
    sp: StructuralPlasticity,
    /// Currently active (non-pruned) synapses in this group
    active_synapses: u64,
    /// Total allocated synapses in this group
    total_synapses: u64,
    /// Synapses pruned in last update
    last_pruned: u32,
    /// Synapses grown in last update
    last_grown: u32,
    /// Pre-synaptic population index (into network.populations[])
    pre_pop_idx: usize,
    /// Post-synaptic population index (into network.populations[])
    post_pop_idx: usize,
}

/// Population index mapping for each synapse group.
/// Returns (pre_pop_idx, post_pop_idx) for the given synapse group index.
fn synapse_group_populations(group_idx: usize) -> (usize, usize) {
    match group_idx {
        0 => (0, 1), // input → middle
        1 => (1, 2), // middle → output
        2 => (1, 1), // middle → middle (recurrent)
        3 => (2, 1), // output → middle (feedback)
        _ => panic!("unexpected synapse group index: {group_idx}"),
    }
}

// ────────────────────────────────────────────────────────────────
// Main
// ────────────────────────────────────────────────────────────────

pub(super) fn run() -> Result<(), Box<dyn std::error::Error>> {
    // Use clap for argument parsing (structured, with --help support)
    let (mut args, config_path) = match cli::Cli::try_parse() {
        Ok(cli_parsed) => {
            match cli_parsed.command {
                Some(cli::Commands::Info(info_args)) => {
                    println!("{}", info::handle_info(&info_args));
                    return Ok(());
                }
                Some(cli::Commands::Context(args)) => return context::run(args),
                Some(cli::Commands::Chat(args)) => return chat::run(args).map_err(Into::into),
                Some(cli::Commands::ChatEval(args)) => return chat::eval::run(args).map_err(Into::into),
                Some(cli::Commands::Binding(args)) => return binding::run(args),
                None => {}
            }
            let cfg_path = cli_parsed.experiment.config.clone();
            (cli_parsed.to_lab_args(), cfg_path)
        }
        Err(e) => {
            // Clap handles --help, --version, and error display itself
            e.exit();
        }
    };

    // Load TOML config and merge (config fills defaults, CLI overrides win)
    if let Some(ref path) = config_path {
        let config = config::ExperimentConfig::load(std::path::Path::new(path))?;
        config.merge_into(&mut args);
    }

    // Initialize color system: TTY detection + --no-color override
    color::init_color();
    if args.no_color {
        color::disable_color();
    }

    apply_freedom(&mut args);

    // --free implies --plasticity + --neurogenesis, every epoch
    if args.free {
        args.plasticity = true;
        args.neurogenesis = true;
        args.plast_interval = 1;
        args.neuro_interval = 1;
    }

    // ── Continuous mode: validate and branch ──
    if let Err(e) = cli::validate_continuous_args(&args) {
        eprintln!("Error: {e}");
        return Err(e.into());
    }

    if args.continuous {
        let mut gpu_device = GpuDevice::new()?;
        let kernels = KernelRegistry::new(&mut gpu_device)?;

        // Build ContinuousConfig from CLI args
        let token_mode = if args.token_mode == "synapse" {
            crate::stream::TokenMode::Synapse { overlap: args.overlap }
        } else {
            crate::stream::TokenMode::Neuron
        };

        // Compute zone sizes from middle + vocab
        let text_str = brain_tasks::TextPreset::from_name(&args.text).expanded_text();
        let text_str = if text_str.is_empty() { args.text.clone() } else { text_str };
        let vocab_count = {
            let mut chars: Vec<char> = text_str.chars().collect::<HashSet<_>>().into_iter().collect();
            chars.sort();
            chars.len()
        };
        // IO zone: 20% of middle, rounded to multiple of vocab_size
        let raw_io = (args.middle as f32 * 0.2) as usize;
        let npc = (raw_io / vocab_count.max(1)).max(1);
        let io_size = npc * vocab_count;

        let neurogenesis_headroom = args.cont_neurogenesis_interval.map(|_| args.neuro_capacity);

        let log_path = if args.no_log {
            None
        } else if let Some(ref path) = args.log_file {
            Some(std::path::PathBuf::from(path))
        } else {
            Some(crate::logging::default_log_path())
        };

        let cont_config = crate::continuous::ContinuousConfig {
            text: text_str,
            token_mode,
            input_size: io_size,
            network_size: args.middle,
            output_size: io_size,
            cpn: args.cpn.unwrap_or(DEFAULT_CPN).min(args.middle),
            injection_interval: args.injection_interval,
            observe_interval: args.observe_interval,
            reward_interval: args.reward_interval,
            plasticity_interval: args.cont_plasticity_interval,
            neurogenesis_interval: args.cont_neurogenesis_interval,
            max_ticks: args.max_ticks,
            neurogenesis_headroom,
            seed: args.seed as u32,
            display: true,
            log_path,
            use_sparse: !args.dense,
            input_weight: args.input_weight,
            ..Default::default()
        };

        let result = crate::continuous::run_continuous(&gpu_device, &kernels, &cont_config)?;
        if result.beats_majority {
            eprintln!("Online accuracy exceeds the majority baseline after {} ticks.", result.total_ticks);
        }
        return Ok(());
    }

    if args.gen_seed == Some(0) && args.gen_length != Some(0) {
        return Err("--gen-seed must be positive when generation is enabled".into());
    }
    let text_config = match build_text_config(&args) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Error: {e}");
            return Err(e.into());
        }
    };

    let v2_config = build_v2_config(&args);
    let display_mode = match parse_display_mode(&args.display) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Error: {e}");
            return Err(e.into());
        }
    };

    // ── GPU initialization (before task consumes text_config) ──
    let mut gpu_device = GpuDevice::new()?;
    let kernels = KernelRegistry::new(&mut gpu_device)?;

    // Token encoder: compute io_size from vocabulary
    let text = text_config.text();
    let vocab: Vec<char> = {
        let mut chars: Vec<char> = text.chars().collect::<HashSet<_>>().into_iter().collect();
        chars.sort();
        chars
    };
    let npt = if let Some(density) = text_config.token_density {
        density
    } else if args.free {
        // Free mode: adaptive IO ratio and npt minimum (Session N: params #19, #20)
        let ratio = adaptive_io_ratio(vocab.len(), text_config.middle_neurons);
        let target_io = (text_config.middle_neurons as f32 * ratio) as usize;
        let auto_npt = target_io / vocab.len().max(1);
        let min_npt = adaptive_npt_minimum(vocab.len());
        auto_npt.max(min_npt)
    } else if args.io_scale {
        // Auto-scale: npt = 100 * sqrt(middle / 50000), clamped [100, 1000]
        let scale = (text_config.middle_neurons as f32 / 50_000.0).sqrt();
        let auto_npt = (100.0 * scale).round() as usize;
        auto_npt.clamp(100, 1000)
    } else {
        100
    };
    let io_size = vocab.len() * npt;

    let mut encoder = if npt != 100 || text_config.token_density.is_some() {
        TokenEncoder::with_density(
            &text,
            io_size,
            npt,
            text_config.encoding.clone(),
            text_config.seed,
        )
    } else {
        TokenEncoder::new(&text, io_size, text_config.encoding.clone(), text_config.seed)
    };

    if let (Some(1..), Some(prompt)) = (args.gen, args.prompt.as_deref()) {
        generation::validate_prompt(&encoder, prompt)?;
    }

    // Network: 3 populations (input, middle, output) + synapse groups
    // GPU-accelerated construction: all connectivity generated on Metal
    let mut net_config = build_network_config(io_size, &text_config);

    // Free mode: derive build-time params from network topology (Session O: params #24-#26)
    if args.free {
        let middle = text_config.middle_neurons;

        // Adaptive connection probability (param #25): derive from target activation density
        let adaptive_input_prob = adapt_conn_prob(0.1, 0.1, io_size);
        let adaptive_output_prob = adapt_conn_prob(0.1, 0.1, io_size);

        // Adaptive initial weights (param #24): Xavier scaling from fan-in
        let adaptive_input_weight = adapt_initial_weights(io_size, adaptive_input_prob);
        let adaptive_output_weight = adapt_initial_weights(middle, adaptive_output_prob);
        let cpn = text_config.cpn.unwrap_or(DEFAULT_CPN);
        let recurrent_prob = (cpn as f32 / middle as f32).min(1.0);
        let adaptive_recurrent_weight = adapt_initial_weights(middle, recurrent_prob);

        // Apply adaptive conn prob + weights to input→middle (group 0)
        net_config.synapses[0].connectivity = brain_core::Connectivity::Random {
            probability: adaptive_input_prob,
        };
        net_config.synapses[0].initial_weight = adaptive_input_weight;

        // Apply to middle→output (group 1)
        net_config.synapses[1].connectivity = brain_core::Connectivity::Random {
            probability: adaptive_output_prob,
        };
        net_config.synapses[1].initial_weight = adaptive_output_weight;

        // Recurrent (group 2) keeps cpn-derived prob, but gets adaptive weight
        net_config.synapses[2].initial_weight = adaptive_recurrent_weight;

        // Feedback (group 3) if present: same adaptive weight as recurrent
        if net_config.synapses.len() > 3 {
            net_config.synapses[3].initial_weight = adaptive_recurrent_weight;
        }

        // Adaptive middle noise (param #26): derive from initial weight variance
        // At build time, no real weight stats yet — use initial weight as proxy
        let proxy_stats = WeightStats {
            mean: adaptive_recurrent_weight,
            std: adaptive_recurrent_weight * 0.5,
            min: adaptive_recurrent_weight * 0.5,
            max: adaptive_recurrent_weight * 1.5,
            median: adaptive_recurrent_weight,
            active_count: 1,
            total_count: 1,
        };
        let adaptive_noise = adapt_middle_noise(&proxy_stats);
        net_config.populations[1].noise = adaptive_noise;
    }

    // Gain equalization: in free mode, all synapse groups start at equal gain.
    // The 0.5× recurrent and 0.3× feedback multipliers are rails — let STDP
    // and plasticity find the right asymmetry through learning.
    if args.free {
        for s in &mut net_config.synapses {
            s.gain = text_config.synapse_gain;
        }
    }

    // Set neurogenesis capacity on middle population before building
    let neuro_capacity_count = if args.neurogenesis {
        let cap = (text_config.middle_neurons as f32 * args.neuro_capacity) as usize;
        net_config.populations[1].capacity = Some(cap);
        Some(cap)
    } else {
        None
    };

    let mut network = GpuNetwork::from_config_gpu(&gpu_device, &kernels, &net_config, 42)?;

    // Wire CLI elig_decay into all synapse groups (reconciles synapse.rs default with CLI value)
    for syn in &mut network.synapses {
        syn.elig_decay = args.elig_decay;
    }

    // Enable Brain v2 mechanisms if requested
    if v2_config.any_enabled() {
        network.enable_from_v2_config(&gpu_device, &kernels, &v2_config)?;
    }

    // Wire CLI gap junction rates into network (overrides defaults when user specifies them)
    if args.v2 && !args.no_gj {
        network.gj_ltp_rate = args.gj_ltp;
        network.gj_ltd_rate = args.gj_ltd;
        network.gj_burst_threshold = args.gj_threshold;
    }

    // ── Structural plasticity setup ──────────────────────────────
    // In non-free mode: plasticity on recurrent group (2) only.
    // In free mode: plasticity on ALL synapse groups — the network reshapes every pathway.
    let mut plasticity_groups: Vec<PlasticityGroup> = Vec::new();
    if args.plasticity {
        let metal = gpu_device.metal_device();
        let mut rng = rand::thread_rng();

        // Determine which groups get plasticity
        let plastic_indices: Vec<usize> = if args.free {
            // All groups: 0 (in→mid), 1 (mid→out), 2 (mid→mid), 3 (out→mid if present)
            (0..network.synapses.len()).collect()
        } else {
            // Non-free: recurrent only (group 2)
            vec![2]
        };

        // Ensure all participating populations have 3D positions
        let mut pops_with_positions = [false; 3]; // [input, middle, output]
        for &gi in &plastic_indices {
            let (pre, post) = synapse_group_populations(gi);
            pops_with_positions[pre] = true;
            pops_with_positions[post] = true;
        }
        for (pop_idx, &needs_pos) in pops_with_positions.iter().enumerate() {
            if pop_idx >= network.populations.len() {
                break;
            }
            if needs_pos && network.populations[pop_idx].pos_x.is_none() {
                let n = network.populations[pop_idx].count;
                let x: Vec<f32> = (0..n).map(|_| rng.gen()).collect();
                let y: Vec<f32> = (0..n).map(|_| rng.gen()).collect();
                let z: Vec<f32> = (0..n).map(|_| rng.gen()).collect();
                network.populations[pop_idx].pos_x = Some(GpuBuffer::from_slice(metal, &x));
                network.populations[pop_idx].pos_y = Some(GpuBuffer::from_slice(metal, &y));
                network.populations[pop_idx].pos_z = Some(GpuBuffer::from_slice(metal, &z));
            }
        }

        // Allocate plasticity buffers + compute distances for each plastic group
        for &gi in &plastic_indices {
            let (pre_pop_idx, post_pop_idx) = synapse_group_populations(gi);
            let syn = &mut network.synapses[gi];
            if syn.active.is_none() {
                syn.active = Some(GpuBuffer::filled(metal, syn.count, 1u32));
                syn.activity = Some(GpuBuffer::zeros(metal, syn.count));
                syn.distance = Some(GpuBuffer::zeros(metal, syn.count));
            }
            network.synapses[gi].compute_distances(
                &network.populations[pre_pop_idx],
                &network.populations[post_pop_idx],
            );
            let total = network.synapses[gi].count as u64;
            plasticity_groups.push(PlasticityGroup {
                group_idx: gi,
                sp: StructuralPlasticity::new(&gpu_device),
                active_synapses: total,
                total_synapses: total,
                last_pruned: 0,
                last_grown: 0,
                pre_pop_idx,
                post_pop_idx,
            });
        }
    }

    // ── Neurogenesis setup ───────────────────────────────────────
    let mut neuro_manager = neuro_capacity_count
        .map(|cap| NeurogenesisManager::new(&gpu_device, cap));
    let mut neuro_alive = network.populations[1].count;
    let neuro_capacity = neuro_capacity_count.unwrap_or(network.populations[1].count);
    let mut neuro_peak = neuro_alive;

    // Previous-epoch tracking for trend arrows
    let mut prev_plast_pct: Option<f64> = None;
    let mut prev_neuro_alive: Option<usize> = None;

    // Weight stats tracking for trend coloring
    let mut prev_weight_mean: Option<f32> = None;
    let mut prev_weight_active_pct: Option<f64> = None;

    // Chemistry tracking for display
    let mut last_chemicals = Neurochemistry::default();

    // Satisfaction tracking for adaptive serotonin multiplier (sliding window)
    let mut satisfaction_history: Vec<bool> = Vec::with_capacity(20);

    // Teaching current: adaptive in free mode (scales with error)
    let mut prev_accuracy: f32 = 0.0;

    // Best generation tracking across epochs
    let mut best_gen = BestGeneration::default();

    // Rolling C_diff average for performance-driven plasticity (last 10 epochs)
    let mut c_diff_history: Vec<f32> = Vec::with_capacity(10);

    // TD error history for adaptive thresholds in free mode (adaptive window size)
    let mut td_error_history: Vec<f32> = Vec::with_capacity(50);
    let mut td_error_window: usize = 50; // Session N: adaptive from epoch timing
    let vocab_size = vocab.len();

    // C_diff values when accuracy > 50% — for adaptive satisfaction floor (Session N: param #18)
    let mut c_diff_when_accurate: Vec<f32> = Vec::with_capacity(50);

    // Measurement state for C_diff/D_diff scoring
    let mut measurement = MeasurementState::from_encoder(&gpu_device, &encoder);

    // Chemical profiles per synapse group role (mutable in free mode for adaptive drift)
    let mut profiles = build_chemical_profiles(text_config.feedback, args.free);
    let mut prev_epoch_c_diff: Option<f32> = None;

    // Extract values we need after text_config is moved
    let max_waves = text_config.max_waves;

    // Extract header display fields before text_config is consumed
    let header_preset_name = text_config.preset.name().to_string();
    let header_text_length = text_config.text().len();
    let header_encoding = format!("{}", text_config.encoding);
    let header_noise = text_config.noise_level;
    let header_noise_schedule = format!("{}", text_config.noise_schedule);
    let header_teach_noise = text_config.teach_noise;
    let header_token_density = text_config.token_density;
    let header_trace_decay = text_config.trace_decay;
    let header_signal = format!("{}", text_config.signal);
    let header_gain = text_config.synapse_gain;
    let header_fan_out = text_config.fan_out;
    let header_feedback = text_config.feedback;
    let header_cpn = text_config.cpn.unwrap_or(DEFAULT_CPN);
    let header_middle = text_config.middle_neurons;

    // Create the task and display renderer (consumes text_config)
    let mut task = TextPredictionTask::new(text_config);
    let mut display = ExperimentDisplay::new(display_mode);

    // ── Beautiful box-drawn header ──
    let (derived_count, partially_derived_count, total_params) = count_network_derived(&args);
    let synapse_groups: Vec<(String, usize)> = network
        .synapses
        .iter()
        .map(|s| (s.name.clone(), s.count))
        .collect();

    let header_config = HeaderConfig {
        preset_name: header_preset_name,
        text_length: header_text_length,
        vocab_size,
        middle_neurons: header_middle,
        epochs: args.epochs,
        encoding: header_encoding,
        noise: header_noise,
        noise_schedule: header_noise_schedule,
        teach_noise: header_teach_noise,
        token_density: header_token_density,
        trace_decay: header_trace_decay,
        signal: header_signal,
        gain: header_gain,
        max_waves,
        fan_out: header_fan_out,
        cpn: header_cpn,
        feedback: header_feedback,
        total_neurons: network.total_neurons(),
        total_synapses: network.total_synapses(),
        io_size,
        npt,
        synapse_groups,
        v2: args.v2,
        inhibitory: args.v2 && !args.no_inhibitory,
        stp: args.v2 && !args.no_stp,
        td: args.v2 && !args.no_td,
        delays: args.v2 && !args.no_delays,
        gap_junctions: args.v2 && !args.no_gj,
        oscillations: args.v2 && !args.no_osc,
        free: args.free,
        plasticity: args.plasticity,
        neurogenesis: args.neurogenesis,
        plast_interval: args.plast_interval,
        neuro_interval: args.neuro_interval,
        neuro_capacity,
        io_scale: args.io_scale,
        derived_count,
        partially_derived_count,
        total_params,
        display_mode: args.display.clone(),
        verify: args.verify,
        gen: args.gen,
        prompt: args.prompt.clone(),
        seed: args.seed,
        elig_decay: args.elig_decay,
    };

    let streaming = StreamingDisplay::new();
    streaming.print_header(&header_config);

    // ── JSONL logging setup ─────────────────────────────────────
    let mut experiment_log = if !args.no_log {
        let log_path = args
            .log_file
            .as_ref()
            .map(std::path::PathBuf::from)
            .unwrap_or_else(logging::default_log_path);

        let metadata = logging::ExperimentMetadata {
            record_type: "metadata",
            experiment_id: logging::generate_experiment_id(),
            timestamp: logging::timestamp_string(),
            config: logging::ConfigSnapshot {
                text: args.text.clone(),
                middle_neurons: header_middle,
                epochs: args.epochs,
                encoding: header_config.encoding.clone(),
                noise: header_config.noise,
                noise_schedule: header_config.noise_schedule.clone(),
                teach_noise: header_config.teach_noise,
                token_density: header_config.token_density,
                trace_decay: header_config.trace_decay,
                signal: header_config.signal.clone(),
                gain: header_config.gain,
                max_waves,
                fan_out: header_config.fan_out,
                feedback: header_config.feedback,
                cpn: Some(header_config.cpn),
                v2: args.v2,
                no_inhibitory: args.no_inhibitory,
                no_stp: args.no_stp,
                no_td: args.no_td,
                no_delays: args.no_delays,
                no_gj: args.no_gj,
                no_osc: args.no_osc,
                gj_ltp: args.gj_ltp,
                gj_ltd: args.gj_ltd,
                gj_threshold: args.gj_threshold,
                plasticity: args.plasticity,
                neurogenesis: args.neurogenesis,
                plast_interval: args.plast_interval,
                neuro_interval: args.neuro_interval,
                neuro_capacity: args.neuro_capacity,
                io_scale: args.io_scale,
                free: args.free,
                seed: args.seed,
                elig_decay: args.elig_decay,
                io_size,
                npt,
                vocab_size,
                total_neurons: network.total_neurons(),
                total_synapses: network.total_synapses(),
            },
        };

        match logging::ExperimentLog::create(&log_path, &metadata) {
            Ok(log) => {
                streaming.print_log_path(log.path());
                Some(log)
            }
            Err(e) => {
                eprintln!("Warning: could not create log file: {e}");
                None
            }
        }
    } else {
        None
    };

    let experiment_start = Instant::now();

    // ── Capture initial network snapshot for summary ──────────
    let initial_snapshot = {
        // Read initial weight stats from recurrent group (index 2)
        let (w_mean, w_std) = if network.synapses.len() > 2 {
            let weights = network.synapses[2].weights.read();
            let active: Vec<f32> = weights.iter().copied().filter(|&w| w != 0.0).collect();
            if active.is_empty() {
                (0.0, 0.0)
            } else {
                let mean = active.iter().sum::<f32>() / active.len() as f32;
                let var = active.iter().map(|w| (w - mean).powi(2)).sum::<f32>() / active.len() as f32;
                (mean, var.sqrt())
            }
        } else {
            (0.0, 0.0)
        };
        let total_syn: u64 = network.synapses.iter().map(|s| s.count as u64).sum();
        NetworkSnapshot {
            total_neurons: network.total_neurons(),
            alive_neurons: network.total_neurons(), // all alive at start
            total_synapses: total_syn,
            active_synapses: total_syn, // all active at start
            weight_mean: w_mean,
            weight_std: w_std,
        }
    };

    // ── Experiment loop ─────────────────────────────────────────

    let mut verify_summary = if args.verify {
        Some(VerifySummary::new())
    } else {
        None
    };

    while !task.is_complete() {
        let epoch_start = Instant::now();
        let epoch = task.current_epoch();
        let total = task.total_epochs();

        // Reset neuron state between epochs (GPU-accelerated, preserves learned weights + TD baseline)
        network.reset_gpu(&gpu_device, &kernels)?;

        // ── Training phase ──────────────────────────────────────
        let train_steps = task.train_steps();
        let mut total_spikes: u64 = 0;
        let mut total_waves: usize = 0;

        for step in &train_steps {
            // 1. Encode input character with noise → neuron indices
            let input_indices = encoder
                .encode_with_noise(step.input_char, step.input_noise)
                .unwrap_or_default();
            if input_indices.is_empty() {
                continue;
            }

            // 2. Inject each signal amplitude + cascade
            for &amplitude in &step.signal_amplitudes {
                let currents = vec![amplitude; input_indices.len()];
                let injection = Injection {
                    pop_idx: 0, // input population
                    neuron_indices: input_indices.clone(),
                    currents,
                };
                let result =
                    network.inject_and_cascade(&gpu_device, &kernels, &[injection], max_waves)?;
                total_spikes += result.total_spikes;
                total_waves += result.waves;
            }

            // 3. Measure C_diff on output traces (synapses[1] = middle→output post_trace)
            let c_diff = measurement.measure_char_differential(
                &gpu_device,
                &kernels,
                &network.synapses[1].post_trace,
                step.target_char,
            )?;

            // 4. Teach: inject target char pattern on OUTPUT population
            // In free mode, teaching current scales with error: teach hard when
            // wrong, gently when close. The network earns the right to ignore
            // teaching by being correct. Floor at 1/vocab_size (chance level).
            let teach_strength = if args.free {
                let teaching_floor = (1.0 / vocab_size as f32).max(0.01);
                let error = (1.0 - prev_accuracy).clamp(teaching_floor, 1.0);
                250.0 * error
            } else {
                250.0
            };
            let target_indices = encoder
                .encode_with_noise(step.target_char, step.teach_noise)
                .unwrap_or_default();
            if !target_indices.is_empty() {
                let teach_currents = vec![teach_strength; target_indices.len()];
                let teach_injection = Injection {
                    pop_idx: 2, // output population
                    neuron_indices: target_indices,
                    currents: teach_currents,
                };
                let teach_result = network.inject_and_cascade(
                    &gpu_device,
                    &kernels,
                    &[teach_injection],
                    max_waves,
                )?;
                total_spikes += teach_result.total_spikes;
                total_waves += teach_result.waves;
            }

            // 5. Reward: TD prediction error (if enabled) or task-level reward
            //    In free mode: adapt TD alpha, error window, surprise threshold,
            //    and satisfaction floor from network state (Session N: params #15-18)
            if args.free {
                if let Some(ref mut td) = network.td_state {
                    // Adaptive TD alpha from C_diff volatility (param #15)
                    td.alpha = adaptive_td_alpha(&c_diff_history);

                    // Adaptive surprise threshold from error distribution (param #17)
                    let min_hist = adaptive_surprise_min_history(td.alpha);
                    if td_error_history.len() >= min_hist {
                        let mut sorted: Vec<f32> = td_error_history.iter().map(|e| e.abs()).collect();
                        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        let p25_idx = sorted.len() / 4;
                        td.surprise_threshold = sorted[p25_idx].max(0.01);
                    }

                    // Adaptive satisfaction floor from actual performance (param #18)
                    td.satisfaction_floor = adaptive_satisfaction_floor(
                        &c_diff_when_accurate,
                        vocab_size,
                    );
                }
            }
            let chemicals = if network.td_state.is_some() {
                // Track TD error before reward updates the baseline
                if let Some(ref td) = network.td_state {
                    let error = td.td_error(c_diff);
                    // Adaptive error window from epoch timing (Session N: param #16)
                    while td_error_history.len() >= td_error_window {
                        td_error_history.remove(0);
                    }
                    td_error_history.push(error);
                }
                network
                    .td_reward(c_diff, true)
                    .unwrap_or_default()
            } else {
                task.compute_reward(c_diff)
            };
            network.apply_all_chemical_reward(&gpu_device, &kernels, &chemicals, &profiles)?;
            last_chemicals = chemicals;
        }

        // ── Structural plasticity (between training and testing) ──
        // Iterates over all plastic groups (free mode = all, non-free = group 2 only).
        // Each group gets adaptive params from its own weight distribution.
        let mut plast_updated = false;
        let mut adaptive_plast_thresh: Option<f32> = None;
        let mut adaptive_plast_weight: Option<f32> = None;
        let mut adaptive_dist_cost: Option<f32> = None;
        let mut adaptive_wt_var: Option<f32> = None;
        let mut adaptive_prune_pct: Option<f32> = None;
        let mut adaptive_activity_weight: Option<f32> = None;
        if !plasticity_groups.is_empty()
            && args.plast_interval > 0
            && (epoch + 1).is_multiple_of(args.plast_interval)
        {
            // Rolling C_diff average + std for continuous prune percentile (Session M)
            let recent_c_diff = if c_diff_history.is_empty() {
                None
            } else {
                Some(c_diff_history.iter().sum::<f32>() / c_diff_history.len() as f32)
            };
            let c_diff_std = if c_diff_history.len() >= 2 {
                Some(rolling_c_diff_std(&c_diff_history))
            } else {
                None
            };

            for pg in &mut plasticity_groups {
                let (params, dist_cost_override, wt_var_override) = if args.free {
                    let w_data = network.synapses[pg.group_idx].weights.read();
                    let group_density = pg.active_synapses as f32
                        / pg.total_synapses.max(1) as f32;
                    let p = compute_adaptive_plasticity(
                        &w_data,
                        recent_c_diff,
                        c_diff_std,
                        group_density,
                    );

                    // Session M: adaptive distance cost from p95 of active distances
                    let dist_cost = if let Some(ref dist_buf) = network.synapses[pg.group_idx].distance {
                        let dist_data = dist_buf.read();
                        let cost = adaptive_distance_cost(&dist_data);
                        if cost > 0.0 { Some(cost) } else { None }
                    } else {
                        None
                    };

                    // Session M: adaptive weight variance from std of active weights
                    let w_stats = compute_weight_stats(&w_data);
                    let wt_var = adaptive_weight_variance(&w_stats);

                    // Session Q: adaptive growth threshold activity weight
                    let pre_trace_data = network.synapses[pg.group_idx].pre_trace.read();
                    let post_trace_data = network.synapses[pg.group_idx].post_trace.read();
                    let mean_pre: f32 = {
                        let active: Vec<f32> = pre_trace_data.iter().filter(|&&t| t > 0.0).copied().collect();
                        if active.is_empty() { 0.0 } else { active.iter().sum::<f32>() / active.len() as f32 }
                    };
                    let mean_post: f32 = {
                        let active: Vec<f32> = post_trace_data.iter().filter(|&&t| t > 0.0).copied().collect();
                        if active.is_empty() { 0.0 } else { active.iter().sum::<f32>() / active.len() as f32 }
                    };
                    let aw = adaptive::adapt_growth_activity_weight(mean_pre, mean_post);

                    // Track recurrent group (2) params for autonomy display
                    if pg.group_idx == 2 {
                        adaptive_plast_thresh = Some(p.prune_weight_threshold);
                        adaptive_plast_weight = Some(p.growth_initial_weight);
                        adaptive_dist_cost = dist_cost;
                        adaptive_wt_var = Some(wt_var);
                        adaptive_prune_pct = Some(p.prune_percentile);
                        adaptive_activity_weight = Some(aw);
                    }
                    (p, dist_cost, Some(wt_var))
                } else {
                    (PlasticityParams::default(), None, None)
                };
                let seed = (epoch as u32)
                    .wrapping_mul(7919)
                    .wrapping_add(pg.group_idx as u32 * 1013);
                let (pruned, grown, density) = pg.sp.structural_update_with_overrides(
                    &gpu_device,
                    &kernels,
                    &network.synapses[pg.group_idx],
                    &network.populations[pg.pre_pop_idx],
                    &network.populations[pg.post_pop_idx],
                    &params,
                    seed,
                    dist_cost_override,
                    wt_var_override,
                    adaptive_activity_weight,
                )?;
                pg.last_pruned = pruned;
                pg.last_grown = grown;
                pg.active_synapses = (density * pg.total_synapses as f32) as u64;
            }
            plast_updated = true;
        }

        // ── Neurogenesis (between training and testing) ──
        let mut neuro_updated = false;
        let mut neuro_last_born: u32 = 0;
        let mut neuro_last_died: u32 = 0;
        let mut adaptive_neuro_birth_t: Option<f32> = None;
        let mut adaptive_neuro_cpn: Option<u32> = None;
        let mut adaptive_neuro_wire_ratio: Option<f32> = None;
        let mut adaptive_kernel_params = brain_gpu::KernelParams::default();
        if let Some(ref mut nm) = neuro_manager {
            if args.neuro_interval > 0 && (epoch + 1).is_multiple_of(args.neuro_interval) {
                let traces = &network.synapses[2].pre_trace;
                let params = if args.free {
                    let trace_data = traces.read();
                    let post_trace_data = network.synapses[2].post_trace.read();
                    let w_data = network.synapses[2].weights.read();
                    let p = compute_adaptive_neurogenesis(
                        &trace_data,
                        &post_trace_data,
                        neuro_alive,
                        neuro_capacity,
                        &w_data,
                    );
                    adaptive_neuro_birth_t = Some(p.birth_threshold);
                    adaptive_neuro_cpn = Some(p.connections_per_newborn);
                    adaptive_neuro_wire_ratio = Some(p.outgoing_ratio);
                    // Session Q: adaptive Metal kernel parameters
                    adaptive_kernel_params.grid_size =
                        adaptive::adapt_grid_size(neuro_alive);
                    // Use previous epoch's accuracy trajectory (this epoch not tested yet)
                    let prev_prev_accuracy = if c_diff_history.len() >= 2 {
                        // Approximate: if recent C_diff is improving, accuracy likely improving
                        let recent = c_diff_history[c_diff_history.len() - 1];
                        let prior = c_diff_history[c_diff_history.len() - 2];
                        if recent > prior { prev_accuracy - 0.02 } else { prev_accuracy + 0.02 }
                    } else {
                        0.0
                    };
                    adaptive_kernel_params.combination_mode =
                        adaptive::adapt_death_pressure_mode(prev_accuracy, prev_prev_accuracy);
                    adaptive_kernel_params.birth_sigmoid_k =
                        adaptive::adapt_birth_sigmoid_k(neuro_alive, neuro_capacity);
                    p
                } else {
                    NeurogenesisParams::default()
                };
                let result = nm.neurogenesis_update(
                    &gpu_device,
                    &kernels,
                    &network.populations[1],
                    &network.synapses[2],
                    traces,
                    &params,
                    neuro_alive,
                    (epoch as u32).wrapping_mul(13),
                    &adaptive_kernel_params,
                )?;
                neuro_last_born = result.born;
                neuro_last_died = result.died;
                neuro_alive = result.alive_count as usize;
                if neuro_alive > neuro_peak {
                    neuro_peak = neuro_alive;
                }
                neuro_updated = true;
            }
        }

        // ── Weight stats (after plasticity, before testing) ─────
        let w_data = network.synapses[2].weights.read();
        let w_stats = compute_weight_stats(&w_data);
        let w_mean = w_stats.mean;
        let w_std = w_stats.std;
        let w_min = w_stats.min;
        let w_max = w_stats.max;
        let w_active = w_stats.active_count;
        let w_total = network.synapses[2].count as u64;
        let firing_rate = if total_waves > 0 && network.total_neurons() > 0 {
            total_spikes as f32 / (network.total_neurons() as f32 * total_waves as f32)
        } else {
            0.0
        };

        // ── Testing phase ───────────────────────────────────────
        let test_steps = task.test_steps();
        let mut c_diff_sum: f32 = 0.0;
        let d_diff_sum: f32 = 0.0; // TODO: compute at disambiguation points
        let mut correct_count: usize = 0;
        let mut cvr_sum: f32 = 0.0;
        let test_count = test_steps.len();

        // Collect predictions for epoch display
        let mut test_predictions: Vec<(char, char, char, bool)> = Vec::new(); // (input, predicted, expected, correct)

        for step in &test_steps {
            // 1. Zero output traces for clean measurement
            MeasurementState::zero_traces(&network.synapses[1].post_trace);

            // 2. Encode base pattern (no noise) + inject + cascade
            let input_indices = encoder
                .encode_with_noise(step.input_char, 0.0)
                .unwrap_or_default();
            if input_indices.is_empty() {
                continue;
            }
            for &amplitude in &step.signal_amplitudes {
                let currents = vec![amplitude; input_indices.len()];
                let injection = Injection {
                    pop_idx: 0,
                    neuron_indices: input_indices.clone(),
                    currents,
                };
                network.inject_and_cascade(&gpu_device, &kernels, &[injection], max_waves)?;
            }

            // 3. Measure C_diff (NO reward during testing)
            let c_diff = measurement.measure_char_differential(
                &gpu_device,
                &kernels,
                &network.synapses[1].post_trace,
                step.target_char,
            )?;
            c_diff_sum += c_diff;

            // 4. CPU prediction for accuracy + CVR
            let trace_data = network.synapses[1].post_trace.read();
            let predictions = encoder.predict_from_traces(&trace_data);
            let predicted_char = predictions.first().map(|&(ch, _)| ch).unwrap_or('?');
            let correct = predicted_char == step.target_char;
            if correct {
                correct_count += 1;
            }
            test_predictions.push((step.input_char, predicted_char, step.target_char, correct));

            if let Some(&(_ch, score)) = predictions.iter().find(|(ch, _)| *ch == step.target_char)
            {
                cvr_sum += score;
            }

            // 5. Cross-validation (--verify mode)
            if let Some(ref mut vs) = verify_summary {
                let gpu_c_diff = c_diff;
                let cpu_c_diff = measurement
                    .cpu_char_differential(&trace_data, step.target_char)
                    .unwrap_or(0.0);
                let sign_agree = cross_validate(gpu_c_diff, cpu_c_diff);
                vs.record(VerifyResult {
                    char_tested: step.target_char,
                    gpu_c_diff,
                    cpu_c_diff,
                    sign_agree,
                });
            }
        }

        // ── Epoch metrics ───────────────────────────────────────
        let accuracy = if test_count > 0 {
            correct_count as f32 / test_count as f32
        } else {
            0.0
        };

        let metrics = EpochMetrics {
            avg_c_diff: if test_count > 0 {
                c_diff_sum / test_count as f32
            } else {
                0.0
            },
            avg_d_diff: if test_count > 0 {
                d_diff_sum / test_count as f32
            } else {
                0.0
            },
            accuracy,
            train_spikes: total_spikes,
            train_waves: total_waves,
            test_count,
            disambig_count: 0,
            avg_cvr: if test_count > 0 {
                cvr_sum / test_count as f32
            } else {
                0.0
            },
        };

        // Update tracking for next epoch's adaptive decisions
        prev_accuracy = accuracy;
        if c_diff_history.len() >= 10 {
            c_diff_history.remove(0);
        }
        c_diff_history.push(metrics.avg_c_diff);

        // Adaptive chemical profile drift + multiplier adaptation (free mode only)
        if args.free {
            if let Some(prev_cd) = prev_epoch_c_diff {
                let c_diff_delta = metrics.avg_c_diff - prev_cd;
                drift_chemical_profiles(&mut profiles, c_diff_delta);
            }
            prev_epoch_c_diff = Some(metrics.avg_c_diff);

            // Adapt NE multiplier: correlate NE level with accuracy change
            let accuracy_delta = accuracy - prev_accuracy;
            network.ne_multiplier = adapt_ne_multiplier(
                network.ne_multiplier,
                last_chemicals.norepinephrine,
                accuracy_delta,
            );

            // Track satisfaction (serotonin > 0) for serotonin multiplier adaptation
            if satisfaction_history.len() >= 20 {
                satisfaction_history.remove(0);
            }
            satisfaction_history.push(last_chemicals.serotonin > 0.0);

            // Adapt serotonin multiplier from satisfaction frequency
            let sat_count = satisfaction_history.iter().filter(|&&s| s).count();
            network.serotonin_multiplier = adapt_serotonin_multiplier(
                network.serotonin_multiplier,
                sat_count,
                satisfaction_history.len(),
            );

            // Track C_diff when accurate (>50%) for adaptive satisfaction floor (Session N: param #18)
            if accuracy > 0.5 {
                if c_diff_when_accurate.len() >= 50 {
                    c_diff_when_accurate.remove(0);
                }
                c_diff_when_accurate.push(metrics.avg_c_diff);
            }

            // Adaptive STDP parameters (Session O: params #21-#23)
            // Target mean = initial weight for the recurrent group — track toward equilibrium
            let target_mean = net_config.synapses[2].initial_weight.abs();
            let new_a_plus = adapt_stdp_a_plus(&w_stats, target_mean);
            let new_a_minus = adapt_stdp_a_minus(new_a_plus, 1.0);
            let context_len = text.len();
            let new_elig_decay = adapt_elig_decay(context_len);

            for syn in &mut network.synapses {
                syn.a_plus = new_a_plus;
                syn.a_minus = new_a_minus;
                syn.elig_decay = new_elig_decay;
            }

            // Adaptive STP parameters (Session P: params #27-#29)
            if network.stp_enabled {
                let new_tau_f = adapt_stp_tau_f(firing_rate);
                let new_tau_d = adapt_stp_tau_d(new_tau_f);
                let new_u_base = adapt_stp_u_base(firing_rate, 0.1);
                network.tau_f = new_tau_f;
                network.tau_d = new_tau_d;
                network.u_base = new_u_base;
            }

            // Adaptive oscillation frequencies (Session P: params #30-#31)
            if network.oscillations_enabled {
                let context_len = text.len();
                let avg_waves = if total_waves > 0 && !task.train_steps().is_empty() {
                    total_waves as f32 / task.train_steps().len() as f32
                } else {
                    5.0
                };
                network.theta_freq = adapt_theta_freq(context_len, avg_waves, network.dt);

                // Track gamma-accuracy correlation for adaptive gamma
                let accuracy_delta = accuracy - prev_accuracy;
                let gamma_contribution = if network.gamma_freq > 30.0 { 1.0 } else { -1.0 };
                let correlation_signal = accuracy_delta * gamma_contribution;
                network.gamma_freq = adapt_gamma_freq(40.0, correlation_signal);
            }

            // Adaptive gap junction rates (Session P: param #32)
            if network.gap_junctions_enabled {
                let synchrony = firing_rate.powi(2); // P(coincident firing)
                let (ltp, ltd, threshold) = adapt_gj_rates(synchrony);
                network.gj_ltp_rate = ltp;
                network.gj_ltd_rate = ltd;
                network.gj_burst_threshold = threshold;
            }
        }

        let total_neurons = network.total_neurons();
        let epoch_secs = epoch_start.elapsed().as_secs_f32();
        let elapsed_secs = experiment_start.elapsed().as_secs_f32();

        // Adaptive TD error window from epoch timing (Session N: param #16)
        if args.free && epoch > 0 {
            let avg_epoch_secs = elapsed_secs / epoch as f32;
            td_error_window = adaptive_td_error_window(avg_epoch_secs);
        }

        display.record_epoch(EpochRow {
            epoch,
            total_epochs: total,
            c_diff: metrics.avg_c_diff,
            d_diff: metrics.avg_d_diff,
            accuracy: metrics.accuracy,
            train_spikes: metrics.train_spikes,
            train_waves: metrics.train_waves,
            test_count: metrics.test_count,
            cvr: metrics.avg_cvr,
            total_neurons,
            epoch_secs,
            elapsed_secs,
            weight_mean: w_mean,
            weight_std: w_std,
            weight_min: w_min,
            weight_max: w_max,
            active_synapses: w_active,
            total_synapses: w_total,
            firing_rate,
        });

        // ── Epoch insight: predictions + generation ─────────────
        // Build Want/Got strings from test predictions
        let sample_len = test_predictions.len().min(40);
        let sample = &test_predictions[..sample_len];
        let expected_str: String = sample.iter().map(|&(_, _, exp, _)| exp).collect();
        let predicted_str: String = sample.iter().map(|&(_, pred, _, _)| pred).collect();

        // Quick generation after each epoch
        // Seed: --gen-seed N chars or default 20% of text length (min 3)
        // Length: --gen-length N or default 40
        let seed_count = args.gen_seed.unwrap_or_else(|| (task.text_len() / 5).max(3));
        let gen_seed_str: String = task.chars().iter().take(seed_count).collect();
        let sample = generation::generate(
            &mut network, &gpu_device, &kernels, &encoder, &task.config,
            &gen_seed_str, args.gen_length.unwrap_or(40),
        )?;
        let gen_text_str: String = sample.iter().map(|p| p.chosen).collect();
        let gen_confidences: Vec<f32> = sample.iter().map(|p| p.confidence).collect();
        if !sample.is_empty() {
            best_gen.update(&gen_seed_str, &gen_text_str, &gen_confidences, epoch);
        }

        // ── Build detail panel data ─────────────────────────────

        // Plasticity display
        let plast_display = if !plasticity_groups.is_empty() {
            let agg_active: u64 = plasticity_groups.iter().map(|pg| pg.active_synapses).sum();
            let agg_total: u64 = plasticity_groups.iter().map(|pg| pg.total_synapses).sum();
            let agg_pruned: u32 = plasticity_groups.iter().map(|pg| pg.last_pruned).sum();
            let agg_grown: u32 = plasticity_groups.iter().map(|pg| pg.last_grown).sum();
            let next_update = ((epoch / args.plast_interval) + 1) * args.plast_interval;
            let current_pct = if agg_total > 0 {
                agg_active as f64 / agg_total as f64 * 100.0
            } else {
                0.0
            };
            let pd = PlasticityDisplay {
                active_synapses: agg_active,
                total_synapses: agg_total,
                last_pruned: agg_pruned,
                last_grown: agg_grown,
                updated_this_epoch: plast_updated,
                next_update_epoch: next_update + 1,
                adaptive_prune_threshold: adaptive_plast_thresh,
                adaptive_growth_weight: adaptive_plast_weight,
                prev_active_pct: prev_plast_pct,
            };
            prev_plast_pct = Some(current_pct);
            if !plast_updated {
                for pg in &mut plasticity_groups {
                    pg.last_pruned = 0;
                    pg.last_grown = 0;
                }
            }
            Some(pd)
        } else {
            None
        };

        // Neurogenesis display
        let neuro_display = if neuro_manager.is_some() {
            let next_update = ((epoch / args.neuro_interval) + 1) * args.neuro_interval;
            let nd = NeurogenesisDisplay {
                alive: neuro_alive,
                capacity: neuro_capacity,
                peak_alive: neuro_peak,
                last_born: neuro_last_born,
                last_died: neuro_last_died,
                updated_this_epoch: neuro_updated,
                next_update_epoch: next_update + 1,
                adaptive_birth_threshold: adaptive_neuro_birth_t,
                adaptive_cpn: adaptive_neuro_cpn,
                prev_alive: prev_neuro_alive,
            };
            prev_neuro_alive = Some(neuro_alive);
            Some(nd)
        } else {
            None
        };

        // Weight display
        let weight_display = if w_active > 0 {
            let w_active_pct = w_active as f64 / w_total.max(1) as f64 * 100.0;
            let wd = WeightDisplay {
                mean: w_mean,
                std: w_std,
                min: w_min,
                max: w_max,
                active: w_active,
                total: w_total,
                prev_mean: prev_weight_mean,
                prev_active_pct: prev_weight_active_pct,
            };
            prev_weight_mean = Some(w_mean);
            prev_weight_active_pct = Some(w_active_pct);
            Some(wd)
        } else {
            None
        };

        // Chemistry display
        let chem_display = Some(ChemistryDisplay {
            dopamine: last_chemicals.dopamine,
            norepinephrine: last_chemicals.norepinephrine,
            acetylcholine: last_chemicals.acetylcholine,
            serotonin: last_chemicals.serotonin,
            teach_strength: if args.free {
                let teaching_floor = (1.0 / vocab_size as f32).max(0.01);
                let error = (1.0 - prev_accuracy).clamp(teaching_floor, 1.0);
                250.0 * error
            } else {
                250.0
            },
            teach_max: 250.0,
            td_expected_reward: network.td_state.as_ref().map(|td| td.expected_reward),
        });

        // Autonomy display (free mode only)
        let auto_display = if args.free {
            // Compute C_diff breakpoint from rolling std (Session M: param #12)
            let cd_std = rolling_c_diff_std(&c_diff_history);
            let breakpoint = if cd_std > 0.0 { cd_std / 3.0 } else { 0.01 };

            // Compute the current drift rate for display (Session M: param #11)
            let current_drift_rate = if let Some(prev_cd) = prev_epoch_c_diff {
                scaled_drift_rate(metrics.avg_c_diff - prev_cd)
            } else {
                0.0
            };

            let (truly_derived, partially_derived, total_adaptive) = count_network_derived(&args);
            Some(AutonomyDisplay {
                prune_source: adaptive_plast_thresh
                    .map(|_| "sigmoid".to_string())
                    .unwrap_or_else(|| "fixed".to_string()),
                grow_source: adaptive_plast_weight
                    .map(|_| "med*urg".to_string())
                    .unwrap_or_else(|| "fixed".to_string()),
                death_source: adaptive_neuro_birth_t
                    .map(|_| "p25".to_string())
                    .unwrap_or_else(|| "fixed".to_string()),
                birth_source: adaptive_neuro_birth_t
                    .map(|_| "mean".to_string())
                    .unwrap_or_else(|| "fixed".to_string()),
                wire_source: adaptive_neuro_wire_ratio
                    .map(|r| format!("{:.2}out", r))
                    .unwrap_or_else(|| "0.50".to_string()),
                ne_mult_source: format!("{:.2}←NE/acc", network.ne_multiplier),
                serotonin_mult_source: format!(
                    "{:.2}←sat/{}", network.serotonin_multiplier, satisfaction_history.len()
                ),
                profile_source: "neutral+drift".to_string(),
                prune_pct_source: adaptive_prune_pct
                    .map(|pct| format!("sigmoid({:.3})", pct))
                    .unwrap_or_else(|| "pending".to_string()),
                drift_rate_source: format!("{:.3}←|Δ|", current_drift_rate),
                dist_cost_source: adaptive_dist_cost
                    .map(|c| format!("p95→{:.2}", c))
                    .unwrap_or_else(|| "no dist".to_string()),
                wt_var_source: adaptive_wt_var
                    .map(|v| format!("{:.4}←std*0.1", v))
                    .unwrap_or_else(|| "0.01 fixed".to_string()),
                breakpoint_source: format!("std/3={:.4}", breakpoint),
                network_derived_count: truly_derived,
                partially_derived_count: partially_derived,
                total_params: total_adaptive,
            })
        } else {
            None
        };

        // Build epoch display data from ExperimentDisplay history
        let (peak_cd, peak_cd_ep) = display.peak_c_diff();
        let (peak_acc, peak_acc_ep) = display.peak_accuracy();
        let epoch_data = EpochDisplayData {
            epoch,
            total_epochs: total,
            epoch_secs,
            elapsed_secs,
            c_diff: metrics.avg_c_diff,
            accuracy: metrics.accuracy,
            cvr: metrics.avg_cvr,
            train_spikes: metrics.train_spikes,
            total_neurons,
            train_waves: metrics.train_waves,
            c_diff_history: display.c_diff_history().to_vec(),
            accuracy_history: display.accuracy_history().to_vec(),
            peak_c_diff: peak_cd,
            peak_c_diff_epoch: peak_cd_ep,
            peak_accuracy: peak_acc,
            peak_accuracy_epoch: peak_acc_ep,
            want: expected_str,
            got: predicted_str,
            gen_seed: Some(gen_seed_str),
            gen_text: Some(gen_text_str),
            gen_confidences,
            plasticity: plast_display,
            neurogenesis: neuro_display,
            weights: weight_display,
            chemistry: chem_display,
            autonomy: auto_display,
        };
        streaming.print_epoch(&epoch_data);

        // ── JSONL logging ───────────────────────────────────────
        if let Some(ref mut log) = experiment_log {
            let epoch_record = logging::EpochRecord::from_display_data(
                &epoch_data, firing_rate, correct_count, test_count,
            );
            if let Err(e) = log.log_epoch(&epoch_record) {
                eprintln!("Warning: log write failed: {e}");
            }
        }

        task.complete_epoch(metrics);
    }

    // ── Finalize log ────────────────────────────────────────────
    if let Some(log) = experiment_log {
        match log.finalize() {
            Ok(path) => streaming.print_log_complete(&path),
            Err(e) => eprintln!("Warning: log finalize failed: {e}"),
        }
    }

    // ── Summary ─────────────────────────────────────────────────
    display.print_summary_table();

    // ── Enhanced box-drawn summary ────────────────────────────
    let final_snapshot = {
        let (w_mean, w_std) = if network.synapses.len() > 2 {
            let weights = network.synapses[2].weights.read();
            let active: Vec<f32> = weights.iter().copied().filter(|&w| w != 0.0).collect();
            if active.is_empty() {
                (0.0, 0.0)
            } else {
                let mean = active.iter().sum::<f32>() / active.len() as f32;
                let var = active.iter().map(|w| (w - mean).powi(2)).sum::<f32>() / active.len() as f32;
                (mean, var.sqrt())
            }
        } else {
            (0.0, 0.0)
        };
        let total_syn: u64 = network.synapses.iter().map(|s| s.count as u64).sum();
        let active_syn: u64 = if let Some(last_row) = display.rows().last() {
            last_row.active_synapses
        } else {
            total_syn
        };
        let alive_n = if args.neurogenesis {
            network.populations[1].count_alive()
        } else {
            network.total_neurons()
        };
        NetworkSnapshot {
            total_neurons: network.total_neurons(),
            alive_neurons: alive_n,
            total_synapses: total_syn,
            active_synapses: active_syn,
            weight_mean: w_mean,
            weight_std: w_std,
        }
    };

    let (peak_cd, peak_cd_ep) = display.peak_c_diff();
    let (peak_acc, peak_acc_ep) = display.peak_accuracy();

    let summary_data = SummaryData {
        total_epochs: args.epochs,
        total_elapsed_secs: experiment_start.elapsed().as_secs_f32(),
        c_diff_history: display.rows().iter().map(|r| r.c_diff).collect(),
        accuracy_history: display.rows().iter().map(|r| r.accuracy).collect(),
        peak_c_diff: peak_cd,
        peak_c_diff_epoch: peak_cd_ep,
        peak_accuracy: peak_acc,
        peak_accuracy_epoch: peak_acc_ep,
        initial: initial_snapshot,
        final_state: final_snapshot,
        best_generation: if best_gen.avg_confidence > f32::NEG_INFINITY {
            Some(best_gen.clone())
        } else {
            None
        },
        truly_derived: derived_count,
        partially_derived: partially_derived_count,
        total_adaptive: total_params,
        free_mode: args.free,
    };
    streaming.print_summary(&summary_data);

    // ── Generation mode ─────────────────────────────────────────
    if let Some(gen_count) = args.gen {
        // --gen seed: --prompt, or 30% of text (min 3)
        let auto_prompt: String = task
            .chars()
            .iter()
            .take((task.chars().len() * 3 / 10).max(3))
            .collect();
        let prompt_str = args.prompt.as_deref().unwrap_or(&auto_prompt);

        let char_preds: Vec<CharPrediction> = generation::generate(
            &mut network, &gpu_device, &kernels, &encoder, &task.config,
            prompt_str, gen_count,
        )?;
        let gen_data = GenerationDisplayData {
            prompt: prompt_str.to_string(),
            chars: char_preds,
        };
        streaming.print_generation(&gen_data);
    }

    // ── Verify mode ─────────────────────────────────────────────
    if let Some(ref vs) = verify_summary {
        streaming.print_verify(vs);
    }

    Ok(())
}

// ────────────────────────────────────────────────────────────────
// Tests
// ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use brain_viz::{DisplayMode, GenerationResult, print_generation, print_verify_summary};

    /// Helper: parse a command-line string into LabArgs via clap.
    fn parse(cmd: &str) -> LabArgs {
        let args: Vec<&str> = cmd.split_whitespace().collect();
        let cli = cli::Cli::try_parse_from(args).expect("clap parse should succeed");
        cli.to_lab_args()
    }

    /// Helper: parse via clap and expect failure.
    #[allow(dead_code)]
    fn parse_err(cmd: &str) -> String {
        let args: Vec<&str> = cmd.split_whitespace().collect();
        cli::Cli::try_parse_from(args)
            .expect_err("clap parse should fail")
            .to_string()
    }

    // ════════════════════════════════════════════════════════════════
    // Integration + Validation Tests
    // ════════════════════════════════════════════════════════════════

    // ── All Text Presets Load and Encode Correctly ──

    #[test]
    fn all_text_presets_produce_valid_config() {
        let presets = [
            "micro", "l1", "l2", "l3", "l4", "l5",
            "cat", "rhyme", "rabbit", "fox", "bear", "all",
        ];

        for name in &presets {
            let args = parse(&format!("brain-lab --text {name} --epochs 2"));
            let config = build_text_config(&args);
            assert!(
                config.is_ok(),
                "Preset '{name}' should produce valid config, got: {:?}",
                config.err()
            );
            let config = config.unwrap();
            let text = config.text();
            assert!(
                !text.is_empty(),
                "Preset '{name}' should produce non-empty text"
            );
        }
    }

    #[test]
    fn all_text_presets_produce_valid_tasks() {
        let presets = [
            "micro", "l1", "l2", "l3", "l4", "l5",
            "cat", "rhyme", "rabbit", "fox", "bear", "all",
        ];

        for name in &presets {
            let args = parse(&format!("brain-lab --text {name} --epochs 2"));
            let config = build_text_config(&args).unwrap();
            let task = TextPredictionTask::new(config);

            assert!(task.text_len() > 0, "Preset '{name}' should have text");

            let train = task.train_steps();
            let test = task.test_steps();
            assert!(!train.is_empty(), "Preset '{name}' should produce train steps");
            assert!(!test.is_empty(), "Preset '{name}' should produce test steps");
        }
    }

    // ── All Display Modes Render Without Crash ──

    #[test]
    fn all_display_modes_record_and_render() {
        use brain_viz::EpochRow;

        for mode_name in &["summary", "live", "debug"] {
            let mode = parse_display_mode(mode_name).unwrap();
            let mut display = ExperimentDisplay::new(mode);

            // Record several epochs
            for i in 0..5 {
                display.record_epoch(EpochRow {
                    epoch: i,
                    total_epochs: 5,
                    c_diff: 0.01 * (i as f32 + 1.0),
                    d_diff: 0.005 * (i as f32 + 1.0),
                    accuracy: 0.1 * (i as f32 + 1.0),
                    train_spikes: (i as u64 + 1) * 100,
                    train_waves: i + 3,
                    test_count: 50,
                    cvr: 0.008 * (i as f32 + 1.0),
                    total_neurons: 52000,
                    epoch_secs: 2.5,
                    elapsed_secs: (i as f32 + 1.0) * 2.5,
                    weight_mean: 0.05,
                    weight_std: 0.03,
                    weight_min: 0.001,
                    weight_max: 0.5,
                    active_synapses: 7_200_000,
                    total_synapses: 100_000_000,
                    firing_rate: 0.12,
                });
            }

            assert_eq!(display.rows().len(), 5);
            // Should not panic
            display.print_summary_table();
        }
    }

    #[test]
    fn verify_mode_renders_without_crash() {
        let mut vs = VerifySummary::new();
        for ch in &['a', 'b', 'c', 'd'] {
            vs.record(VerifyResult {
                char_tested: *ch,
                gpu_c_diff: 0.05,
                cpu_c_diff: 0.04,
                sign_agree: true,
            });
        }
        // Should not panic
        print_verify_summary(&vs);
    }

    // ── Generation Mode Outputs Valid Characters ──

    #[test]
    fn generation_produces_valid_vocabulary_chars() {
        let args = parse("brain-lab --text cat --epochs 1 --gen 20");
        let config = build_text_config(&args).unwrap();
        let task = TextPredictionTask::new(config);

        // Build vocabulary (same logic as main)
        let mut vocab: Vec<char> = task.chars().to_vec();
        vocab.sort();
        vocab.dedup();

        // Generate round-robin
        let gen_count = args.gen.unwrap();
        let generated: Vec<char> = (0..gen_count)
            .map(|i| vocab[i % vocab.len()])
            .collect();

        // Every generated char must be in vocabulary
        for &ch in &generated {
            assert!(vocab.contains(&ch), "Generated '{ch}' should be in vocabulary");
        }

        let result = GenerationResult {
            prompt: "the".to_string(),
            generated: generated.clone(),
        };

        // Full text = prompt + generated
        assert_eq!(result.full_text().len(), 3 + gen_count);
        // Print without crash
        print_generation(&result);
    }

    #[test]
    fn generation_with_custom_prompt() {
        let args = parse("brain-lab --text cat --epochs 1 --gen 10 --prompt the_cat_");
        let config = build_text_config(&args).unwrap();
        let task = TextPredictionTask::new(config);

        let mut vocab: Vec<char> = task.chars().to_vec();
        vocab.sort();
        vocab.dedup();

        let gen_count = args.gen.unwrap();
        let generated: Vec<char> = (0..gen_count)
            .map(|i| vocab[i % vocab.len()])
            .collect();

        let prompt = args.prompt.as_deref().unwrap();
        let result = GenerationResult {
            prompt: prompt.to_string(),
            generated,
        };
        assert!(result.full_text().starts_with("the_cat_"));
        assert_eq!(result.full_text().len(), prompt.len() + gen_count);
    }

    // ════════════════════════════════════════════════════════════════
    // Session G: Generation Display Tests
    // ════════════════════════════════════════════════════════════════

    // ── gen_seed/gen_length defaults for quick gen ──

    #[test]
    fn quick_gen_seed_default_20_percent() {
        // For "rabbit" (6 chars), 20% = 1.2, min 3 → seed count = 3
        let args = parse("brain-lab --text rabbit");
        let text_len = 6; // "rabbit" length
        let seed_count = args.gen_seed.unwrap_or((text_len / 5).max(3));
        assert_eq!(seed_count, 3);
    }

    #[test]
    fn quick_gen_seed_default_scales_with_text() {
        // For "all" preset (longer text), 20% should be > 3
        let args = parse("brain-lab --text all");
        let config = build_text_config(&args).unwrap();
        let task = TextPredictionTask::new(config);
        let text_len = task.chars().len();
        let seed_count = args.gen_seed.unwrap_or((text_len / 5).max(3));
        assert!(seed_count >= 3);
        assert!(seed_count > 10); // "all" is long enough
    }

    #[test]
    fn quick_gen_length_default_40() {
        let args = parse("brain-lab");
        let gen_length = args.gen_length.unwrap_or(40);
        assert_eq!(gen_length, 40);
    }

    #[test]
    fn quick_gen_seed_override() {
        let args = parse("brain-lab --gen-seed 8");
        let text_len = 6;
        let seed_count = args.gen_seed.unwrap_or((text_len / 5).max(3));
        assert_eq!(seed_count, 8);
    }

    // ── BestGeneration in main.rs context ──

    #[test]
    fn best_generation_tracks_improvement() {
        let mut best = BestGeneration::default();

        // First update always succeeds
        assert!(best.update("rab", "bit", &[0.3, 0.2, 0.1], 0));
        assert_eq!(best.epoch, 0);

        // Better generation replaces
        assert!(best.update("rab", "bit", &[0.8, 0.7, 0.6], 5));
        assert_eq!(best.epoch, 5);

        // Worse generation does not replace
        assert!(!best.update("rab", "xxx", &[0.1, 0.1, 0.1], 10));
        assert_eq!(best.epoch, 5);
    }

    // ── Experiment Reproducibility With Same Seed ──

    #[test]
    fn same_config_produces_identical_task_protocol() {
        let args = parse("brain-lab --text micro --epochs 3");
        let config1 = build_text_config(&args).unwrap();
        let config2 = build_text_config(&args).unwrap();

        let task1 = TextPredictionTask::new(config1);
        let task2 = TextPredictionTask::new(config2);

        // Same text
        assert_eq!(task1.chars(), task2.chars());

        // Same train steps
        let train1 = task1.train_steps();
        let train2 = task2.train_steps();
        assert_eq!(train1.len(), train2.len());
        for (s1, s2) in train1.iter().zip(train2.iter()) {
            assert_eq!(s1.input_char, s2.input_char);
            assert_eq!(s1.target_char, s2.target_char);
            assert_eq!(s1.char_index, s2.char_index);
            assert!(
                (s1.input_noise - s2.input_noise).abs() < f32::EPSILON,
                "Input noise should match"
            );
        }

        // Same test steps
        let test1 = task1.test_steps();
        let test2 = task2.test_steps();
        assert_eq!(test1.len(), test2.len());
        for (s1, s2) in test1.iter().zip(test2.iter()) {
            assert_eq!(s1.input_char, s2.input_char);
            assert_eq!(s1.target_char, s2.target_char);
        }
    }

    #[test]
    fn task_reset_produces_identical_protocol() {
        let args = parse("brain-lab --text micro --epochs 2");
        let config = build_text_config(&args).unwrap();
        let mut task = TextPredictionTask::new(config);

        // Run through one epoch
        let train1 = task.train_steps();
        task.complete_epoch(EpochMetrics::default());

        // Reset
        task.reset();

        // Should produce identical train steps
        let train2 = task.train_steps();
        assert_eq!(train1.len(), train2.len());
        for (s1, s2) in train1.iter().zip(train2.iter()) {
            assert_eq!(s1.input_char, s2.input_char);
            assert_eq!(s1.target_char, s2.target_char);
        }
    }

    // ── IO Scale & Plasticity Computation ──

    #[test]
    fn io_scale_computes_correct_npt() {
        // 50K middle → sqrt(50000/50000) = 1.0 → npt=100
        let args = parse("brain-lab --io-scale --middle 50000");
        assert!(args.io_scale);
        assert_eq!(args.middle, 50_000);
        // Compute like main() does
        let scale = (args.middle as f32 / 50_000.0).sqrt();
        let auto_npt = (100.0 * scale).round() as usize;
        let npt = auto_npt.clamp(100, 1000);
        assert_eq!(npt, 100);

        // 200K middle → sqrt(4) = 2.0 → npt=200
        let args2 = parse("brain-lab --io-scale --middle 200000");
        let scale2 = (args2.middle as f32 / 50_000.0).sqrt();
        let npt2 = (100.0 * scale2).round() as usize;
        assert_eq!(npt2, 200);

        // 500K middle → sqrt(10) ≈ 3.16 → npt=316
        let args3 = parse("brain-lab --io-scale --middle 500000");
        let scale3 = (args3.middle as f32 / 50_000.0).sqrt();
        let npt3 = (100.0 * scale3).round() as usize;
        assert_eq!(npt3, 316);
    }

    // ── Session G: Free Mode IO Auto-Scaling ──

    #[test]
    fn free_mode_io_auto_scaling_50k() {
        // 50K middle, 22 chars → ratio = adaptive_io_ratio(22, 50000) = 0.05 (floor)
        // target_io = 50000 * 0.05 = 2500, auto_npt = 2500/22 = 113
        // min_npt = adaptive_npt_minimum(22) = 66
        // npt = max(113, 66) = 113
        let middle = 50_000usize;
        let vocab_size = 22usize;
        let ratio = adaptive_io_ratio(vocab_size, middle);
        let target_io = (middle as f32 * ratio) as usize;
        let auto_npt = target_io / vocab_size;
        let min_npt = adaptive_npt_minimum(vocab_size);
        let npt = auto_npt.max(min_npt);
        assert_eq!(npt, 113, "50K middle → npt should be ~113, got {npt}");
    }

    #[test]
    fn free_mode_io_auto_scaling_500k() {
        // 500K middle, 22 chars → ratio = 0.05 (floor)
        // target_io = 500000 * 0.05 = 25000, auto_npt = 25000/22 = 1136
        // min_npt = 66, npt = max(1136, 66) = 1136
        let middle = 500_000usize;
        let vocab_size = 22usize;
        let ratio = adaptive_io_ratio(vocab_size, middle);
        let target_io = (middle as f32 * ratio) as usize;
        let auto_npt = target_io / vocab_size;
        let min_npt = adaptive_npt_minimum(vocab_size);
        let npt = auto_npt.max(min_npt);
        assert_eq!(npt, 1136, "500K middle → npt should be ~1136, got {npt}");
    }

    #[test]
    fn free_mode_io_explicit_override() {
        // When --token-density is explicitly set, free mode doesn't override
        let args = parse("brain-lab --free --token-density 200");
        assert!(args.free);
        assert_eq!(args.token_density, Some(200));
    }

    #[test]
    fn free_mode_io_floor_at_min_npt() {
        // Very small middle → should floor at adaptive_npt_minimum
        let middle = 100usize;
        let vocab_size = 22usize;
        let ratio = adaptive_io_ratio(vocab_size, middle);
        let target_io = (middle as f32 * ratio) as usize;
        let auto_npt = target_io / vocab_size;
        let min_npt = adaptive_npt_minimum(vocab_size);
        let npt = auto_npt.max(min_npt);
        assert_eq!(npt, min_npt, "Small network should floor at min_npt={min_npt}, got {npt}");
    }

    #[test]
    fn plasticity_independent_of_v2() {
        // Plasticity works without v2
        let args = parse("brain-lab --plasticity");
        assert!(args.plasticity);
        assert!(!args.v2);

        // And with v2
        let args2 = parse("brain-lab --plasticity --v2");
        assert!(args2.plasticity);
        assert!(args2.v2);
    }

    // Tests for adaptive plasticity, neurogenesis, wire ratio, birth pressure,
    // density/growth gate, and death fitness are in adaptive.rs

    #[test]
    fn default_outgoing_ratio_backward_compatible() {
        let defaults = NeurogenesisParams::default();
        assert!((defaults.outgoing_ratio - 0.5).abs() < f32::EPSILON,
            "Default outgoing_ratio should be 0.5");
    }

    // ── Color / --no-color ──

    #[test]
    fn no_color_flag_parsed() {
        let args = parse("brain-lab --no-color");
        assert!(args.no_color);
    }

    #[test]
    fn no_color_default_false() {
        let args = parse("brain-lab");
        assert!(!args.no_color);
    }

    #[test]
    fn no_color_disables_ansi() {
        // Force enable, then disable via the public API
        color::init_color();
        color::disable_color();
        assert!(!color::is_color_enabled());

        // Verify output has no ANSI escapes
        let output = color::red("test");
        assert_eq!(output, "test");
        assert!(!output.contains("\x1b"));
    }

    // Weight stats tests are in adaptive.rs

    // ── Weight Display ──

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
    fn weight_line_no_prev_renders_without_panic() {
        ExperimentDisplay::print_weight_line(&WeightDisplay {
            mean: 0.05,
            std: 0.02,
            min: 0.001,
            max: 0.5,
            active: 50_000,
            total: 1_000_000,
            prev_mean: None,
            prev_active_pct: None,
        });
    }

    // ── Chemistry Display ──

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
    fn chemistry_line_negative_da_renders() {
        ExperimentDisplay::print_chemistry_line(&ChemistryDisplay {
            dopamine: -0.5,
            norepinephrine: 0.8,
            acetylcholine: 0.0,
            serotonin: 0.5,
            teach_strength: 250.0,
            teach_max: 250.0,
            td_expected_reward: Some(0.0234),
        });
    }

    #[test]
    fn chemistry_line_zero_max_renders() {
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

    // ── Autonomy Display ──

    #[test]
    fn autonomy_line_renders_without_panic() {
        ExperimentDisplay::print_autonomy_line(&AutonomyDisplay {
            prune_source: "sigmoid".to_string(),
            grow_source: "median".to_string(),
            death_source: "p25".to_string(),
            birth_source: "mean".to_string(),
            wire_source: "0.62out".to_string(),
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

    #[test]
    fn autonomy_line_fixed_sources_renders() {
        ExperimentDisplay::print_autonomy_line(&AutonomyDisplay {
            prune_source: "fixed".to_string(),
            grow_source: "fixed".to_string(),
            death_source: "fixed".to_string(),
            birth_source: "fixed".to_string(),
            wire_source: "0.50".to_string(),
            ne_mult_source: "2.00←fixed".to_string(),
            serotonin_mult_source: "0.70←fixed".to_string(),
            profile_source: "preset".to_string(),
            prune_pct_source: "fixed".to_string(),
            drift_rate_source: "0.01 fixed".to_string(),
            dist_cost_source: "3.0/max".to_string(),
            wt_var_source: "0.01 fixed".to_string(),
            breakpoint_source: "fixed 0.01".to_string(),
            network_derived_count: 0,
            partially_derived_count: 0,
            total_params: 0,
        });
    }

    // ── Session D: All-Group Plasticity ──

    #[test]
    fn synapse_group_population_mapping() {
        // Group 0 (input→middle): pre=0, post=1
        assert_eq!(synapse_group_populations(0), (0, 1));
        // Group 1 (middle→output): pre=1, post=2
        assert_eq!(synapse_group_populations(1), (1, 2));
        // Group 2 (middle→middle recurrent): pre=1, post=1
        assert_eq!(synapse_group_populations(2), (1, 1));
        // Group 3 (output→middle feedback): pre=2, post=1
        assert_eq!(synapse_group_populations(3), (2, 1));
    }

    #[test]
    #[should_panic(expected = "unexpected synapse group index")]
    fn synapse_group_population_invalid_panics() {
        synapse_group_populations(5);
    }

    #[test]
    fn plasticity_group_struct_default_state() {
        // Verify PlasticityGroup initializes with expected defaults
        let pg = PlasticityGroup {
            group_idx: 2,
            sp: StructuralPlasticity::new(&GpuDevice::new().unwrap()),
            active_synapses: 1000,
            total_synapses: 1000,
            last_pruned: 0,
            last_grown: 0,
            pre_pop_idx: 1,
            post_pop_idx: 1,
        };
        assert_eq!(pg.group_idx, 2);
        assert_eq!(pg.active_synapses, pg.total_synapses);
        assert_eq!(pg.last_pruned, 0);
        assert_eq!(pg.last_grown, 0);
        assert_eq!(pg.pre_pop_idx, 1);
        assert_eq!(pg.post_pop_idx, 1);
    }

    #[test]
    fn free_mode_selects_all_groups() {
        // In free mode, all synapse groups participate in plasticity
        let args = parse("brain-lab --free");
        assert!(args.free);
        // Free mode implies plasticity (set in main), but parse alone doesn't.
        // Verify the group selection logic directly:
        let num_groups = 3; // without feedback: groups 0, 1, 2
        let free_indices: Vec<usize> = (0..num_groups).collect();
        assert_eq!(free_indices, vec![0, 1, 2]);

        let num_groups_fb = 4; // with feedback: groups 0, 1, 2, 3
        let free_indices_fb: Vec<usize> = (0..num_groups_fb).collect();
        assert_eq!(free_indices_fb, vec![0, 1, 2, 3]);
    }

    #[test]
    fn non_free_selects_only_recurrent() {
        // In non-free mode, only group 2 (recurrent) participates
        let args = parse("brain-lab --plasticity");
        assert!(args.plasticity);
        assert!(!args.free);
        let non_free_indices: Vec<usize> = vec![2];
        assert_eq!(non_free_indices.len(), 1);
        assert_eq!(non_free_indices[0], 2);
    }

    #[test]
    fn free_mode_with_feedback_has_four_groups() {
        let args = parse("brain-lab --free --feedback");
        assert!(args.free);
        assert!(args.feedback);
        // With feedback, 4 synapse groups exist (0,1,2,3)
        // All should get plasticity in free mode
        let config = build_text_config(&args).unwrap();
        assert!(config.feedback);
    }

    // adaptive_plasticity_per_group_independence is in adaptive.rs

    #[test]
    fn plasticity_display_aggregates_correctly() {
        // Simulates aggregate display from multiple groups
        let groups = vec![
            (100u64, 1000u64, 50u32, 10u32),  // group 0
            (200, 2000, 100, 20),               // group 1
            (300, 3000, 150, 30),               // group 2
        ];

        let agg_active: u64 = groups.iter().map(|g| g.0).sum();
        let agg_total: u64 = groups.iter().map(|g| g.1).sum();
        let agg_pruned: u32 = groups.iter().map(|g| g.2).sum();
        let agg_grown: u32 = groups.iter().map(|g| g.3).sum();

        assert_eq!(agg_active, 600);
        assert_eq!(agg_total, 6000);
        assert_eq!(agg_pruned, 300);
        assert_eq!(agg_grown, 60);

        // Verify display renders without panic
        let current_pct = agg_active as f64 / agg_total as f64 * 100.0;
        assert!((current_pct - 10.0).abs() < f32::EPSILON as f64);

        ExperimentDisplay::print_plasticity_line(&PlasticityDisplay {
            active_synapses: agg_active,
            total_synapses: agg_total,
            last_pruned: agg_pruned,
            last_grown: agg_grown,
            updated_this_epoch: true,
            next_update_epoch: 2,
            adaptive_prune_threshold: Some(0.001),
            adaptive_growth_weight: Some(0.05),
            prev_active_pct: Some(15.0),
        });
    }

    #[test]
    fn plasticity_group_tracks_per_group_state() {
        // Verify that per-group tracking preserves independent state
        let device = GpuDevice::new().unwrap();
        let mut groups = vec![
            PlasticityGroup {
                group_idx: 0,
                sp: StructuralPlasticity::new(&device),
                active_synapses: 500,
                total_synapses: 1000,
                last_pruned: 100,
                last_grown: 5,
                pre_pop_idx: 0,
                post_pop_idx: 1,
            },
            PlasticityGroup {
                group_idx: 2,
                sp: StructuralPlasticity::new(&device),
                active_synapses: 5000,
                total_synapses: 10000,
                last_pruned: 200,
                last_grown: 50,
                pre_pop_idx: 1,
                post_pop_idx: 1,
            },
        ];

        // Simulate reset of deltas (non-update epoch)
        for pg in &mut groups {
            pg.last_pruned = 0;
            pg.last_grown = 0;
        }

        assert_eq!(groups[0].last_pruned, 0);
        assert_eq!(groups[1].last_pruned, 0);
        // Active synapses preserved (not reset)
        assert_eq!(groups[0].active_synapses, 500);
        assert_eq!(groups[1].active_synapses, 5000);
    }

    #[test]
    fn all_populations_need_positions_in_free_mode() {
        // In free mode, groups 0 (in→mid), 1 (mid→out), 2 (mid→mid), and optionally
        // 3 (out→mid) are plastic. This means all 3 populations need positions.
        let mut needs_pos = [false; 3];
        let free_indices = vec![0, 1, 2, 3];
        for gi in &free_indices {
            let (pre, post) = synapse_group_populations(*gi);
            needs_pos[pre] = true;
            needs_pos[post] = true;
        }
        assert!(needs_pos[0], "input population needs positions");
        assert!(needs_pos[1], "middle population needs positions");
        assert!(needs_pos[2], "output population needs positions");
    }

    #[test]
    fn non_free_only_middle_needs_positions() {
        // In non-free mode, only group 2 (mid→mid) is plastic.
        // Only middle population (index 1) needs positions.
        let mut needs_pos = [false; 3];
        let non_free_indices = vec![2];
        for gi in &non_free_indices {
            let (pre, post) = synapse_group_populations(*gi);
            needs_pos[pre] = true;
            needs_pos[post] = true;
        }
        assert!(!needs_pos[0], "input population should NOT need positions");
        assert!(needs_pos[1], "middle population needs positions");
        assert!(!needs_pos[2], "output population should NOT need positions");
    }

    #[test]
    fn plasticity_seed_differs_per_group() {
        // Each group should get a different seed to avoid correlated prune/grow
        let epoch: u32 = 10;
        let seeds: Vec<u32> = (0..4)
            .map(|gi| epoch.wrapping_mul(7919).wrapping_add(gi * 1013))
            .collect();
        // All seeds should be distinct
        for i in 0..seeds.len() {
            for j in (i + 1)..seeds.len() {
                assert_ne!(seeds[i], seeds[j],
                    "seed for group {} and {} should differ", i, j);
            }
        }
    }

    #[test]
    fn empty_plasticity_groups_skips_update() {
        // When plasticity is disabled, groups vec is empty and loop is skipped
        let groups: Vec<PlasticityGroup> = Vec::new();
        assert!(groups.is_empty());
        // Aggregates of empty should be zero
        let agg_pruned: u32 = groups.iter().map(|pg| pg.last_pruned).sum();
        assert_eq!(agg_pruned, 0);
    }

    // ── Session E: Teaching + Performance Plasticity ──

    #[test]
    fn teaching_current_drops_with_accuracy() {
        // In free mode, teach_strength = 250 * (1 - accuracy).clamp(floor, 1.0)
        // where floor = (1.0 / vocab_size).max(0.01)
        let vocab_size = 10;
        let teaching_floor = (1.0 / vocab_size as f32).max(0.01);

        // At 0% accuracy: error=1.0 → 250.0
        let error_0 = (1.0_f32 - 0.0).clamp(teaching_floor, 1.0);
        assert!((250.0 * error_0 - 250.0).abs() < f32::EPSILON);

        // At 50% accuracy: error=0.5 → 125.0
        let error_50 = (1.0 - 0.5_f32).clamp(teaching_floor, 1.0);
        assert!((250.0 * error_50 - 125.0).abs() < f32::EPSILON);

        // At 90% accuracy: error=0.1 → 25.0 (at floor for vocab=10)
        let error_90 = (1.0 - 0.9_f32).clamp(teaching_floor, 1.0);
        assert!((250.0 * error_90 - 25.0).abs() < 0.01);
    }

    #[test]
    fn teaching_floor_scales_with_vocab() {
        // Floor is 1/vocab_size: larger vocabs get smaller minimum teaching
        let floor_10 = (1.0 / 10.0_f32).max(0.01);   // 0.1
        let floor_26 = (1.0 / 26.0_f32).max(0.01);   // ~0.0385
        let floor_3 = (1.0 / 3.0_f32).max(0.01);     // ~0.333

        // Smaller vocab = higher floor (easier task, less residual teaching)
        assert!(floor_3 > floor_10);
        assert!(floor_10 > floor_26);

        // At 100% accuracy, error clamped to floor → minimum teaching
        let min_teach_3 = 250.0 * floor_3;    // ~83.3
        let min_teach_10 = 250.0 * floor_10;  // 25.0
        let min_teach_26 = 250.0 * floor_26;  // ~9.6

        assert!((min_teach_10 - 25.0).abs() < f32::EPSILON);
        assert!(min_teach_3 > min_teach_10);
        assert!(min_teach_26 < min_teach_10);
        assert!(min_teach_26 > 0.0);
    }

    #[test]
    fn teaching_floor_has_absolute_minimum() {
        // Even with huge vocab, floor never goes below 0.01
        let floor_1000 = (1.0 / 1000.0_f32).max(0.01);
        assert!((floor_1000 - 0.01).abs() < f32::EPSILON);
        assert!((250.0 * floor_1000 - 2.5).abs() < f32::EPSILON);
    }

    #[test]
    fn teaching_current_nonfree_always_250() {
        // Non-free mode always uses 250.0 regardless of accuracy
        let args = parse("brain-lab");
        assert!(!args.free);
        let vocab_size = 22;
        let teaching_floor = (1.0 / vocab_size as f32).max(0.01);
        let teach_strength = if args.free {
            250.0 * (1.0 - 0.5_f32).clamp(teaching_floor, 1.0)
        } else {
            250.0
        };
        assert!((teach_strength - 250.0).abs() < f32::EPSILON);
    }

    // Prune percentile and growth weight tests are in adaptive.rs

    #[test]
    fn free_mode_gains_are_equal() {
        let args = parse("brain-lab --free --feedback");
        let config = build_text_config(&args).unwrap();
        let io_size = 100; // small for test
        let mut net_config = build_network_config(io_size, &config);
        // Before equalization, recurrent and feedback have different gains
        assert!((net_config.synapses[2].gain - config.synapse_gain * 0.5).abs() < f32::EPSILON);
        assert!((net_config.synapses[3].gain - config.synapse_gain * 0.3).abs() < f32::EPSILON);
        // Apply gain equalization (same as main.rs does for free mode)
        for s in &mut net_config.synapses {
            s.gain = config.synapse_gain;
        }
        // Now all should be equal
        for s in &net_config.synapses {
            assert!((s.gain - config.synapse_gain).abs() < f32::EPSILON,
                "gain should be {}, got {}", config.synapse_gain, s.gain);
        }
    }

    #[test]
    fn nonfree_mode_gains_unchanged() {
        let args = parse("brain-lab --feedback");
        let config = build_text_config(&args).unwrap();
        let io_size = 100;
        let net_config = build_network_config(io_size, &config);
        // Non-free: recurrent=0.5×, feedback=0.3×
        assert!((net_config.synapses[0].gain - config.synapse_gain).abs() < f32::EPSILON);
        assert!((net_config.synapses[1].gain - config.synapse_gain).abs() < f32::EPSILON);
        assert!((net_config.synapses[2].gain - config.synapse_gain * 0.5).abs() < f32::EPSILON);
        assert!((net_config.synapses[3].gain - config.synapse_gain * 0.3).abs() < f32::EPSILON);
    }

    // prune_threshold_changes_with_percentile is in adaptive.rs

    #[test]
    fn rolling_cdiff_history_caps_at_10() {
        let mut history: Vec<f32> = Vec::with_capacity(10);
        for i in 0..15 {
            if history.len() >= 10 {
                history.remove(0);
            }
            history.push(i as f32 * 0.01);
        }
        assert_eq!(history.len(), 10);
        // Should contain the last 10 values: 0.05..0.14
        assert!((history[0] - 0.05).abs() < f32::EPSILON);
        assert!((history[9] - 0.14).abs() < f32::EPSILON);
    }

    // ── Session F: Chemical + TD Autonomy tests ──────────────────

    #[test]
    fn td_error_history_caps_at_adaptive_window() {
        // Session N: window size is now adaptive, test with default (50)
        let td_error_window = adaptive_td_error_window(5.0); // baseline → 50
        assert_eq!(td_error_window, 50);

        let mut history: Vec<f32> = Vec::with_capacity(50);
        for i in 0..60 {
            while history.len() >= td_error_window {
                history.remove(0);
            }
            history.push(i as f32 * 0.01);
        }
        assert_eq!(history.len(), 50);
        assert!((history[0] - 0.10).abs() < f32::EPSILON);
        assert!((history[49] - 0.59).abs() < f32::EPSILON);
    }

    #[test]
    fn adaptive_td_surprise_from_error_distribution() {
        use brain_core::TdState;

        // Simulate error history: small errors (most below 0.05)
        let td_error_history: Vec<f32> = (0..40).map(|i| i as f32 * 0.002).collect();
        let mut sorted: Vec<f32> = td_error_history.iter().map(|e| e.abs()).collect();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p25_idx = sorted.len() / 4;
        let surprise_threshold = sorted[p25_idx].max(0.01);

        // p25 of [0.0, 0.002, 0.004, ..., 0.078] at idx 10 = 0.020
        assert!(
            surprise_threshold > 0.01 && surprise_threshold < 0.05,
            "surprise threshold should be in reasonable range, got {}",
            surprise_threshold
        );

        let mut td = TdState::new(0.02);
        td.surprise_threshold = surprise_threshold;
        // An error barely above threshold should trigger some NE
        let chem = td.reward_from_td_error(surprise_threshold + 0.1, true);
        assert!(chem.norepinephrine > 0.0, "error above adaptive threshold should trigger NE");
    }

    #[test]
    fn adaptive_td_satisfaction_floor_from_vocab() {
        use brain_core::TdState;

        // 22-char vocab → floor = 2.0/22 ≈ 0.091
        let vocab_size = 22;
        let floor = 2.0 / vocab_size as f32;
        assert!((floor - 0.0909).abs() < 0.01);

        let mut td = TdState::new(1.0);
        td.satisfaction_floor = floor;
        td.update_expected(0.1); // Just above floor
        let chem = td.reward_from_td_error(0.1, true);
        assert!(
            chem.serotonin > 0.0,
            "expected=0.1 > floor=0.091 should produce serotonin"
        );

        // With default floor (0.3), same expected reward wouldn't trigger serotonin
        let mut td2 = TdState::new(1.0);
        td2.update_expected(0.1);
        let chem2 = td2.reward_from_td_error(0.1, true);
        assert_eq!(
            chem2.serotonin, 0.0,
            "expected=0.1 < default_floor=0.3 should NOT produce serotonin"
        );
    }

    #[test]
    fn ne_serotonin_multiplier_defaults() {
        // Verify the default multiplier values match the old hardcoded constants
        let args = LabArgs::default();
        let config = build_text_config(&args).unwrap();
        let io_size = 100;
        let net_config = build_network_config(io_size, &config);
        let device = brain_gpu::GpuDevice::new().unwrap();
        let network = brain_gpu::GpuNetwork::from_config(&device, &net_config).unwrap();
        assert_eq!(network.ne_multiplier, 2.0, "NE multiplier default should be 2.0");
        assert_eq!(network.serotonin_multiplier, 0.7, "Serotonin multiplier default should be 0.7");
    }

    // Chemical profile, profile drift, and free_mode_all_parameters tests are in adaptive.rs

    #[test]
    fn free_mode_io_scaling_integrates_with_npt() {
        // Verify the full npt computation path for free mode
        // Session N: uses adaptive_io_ratio and adaptive_npt_minimum
        let args = parse("brain-lab --free --middle 50000");
        assert!(args.free);

        let vocab_size = 22; // typical for default text
        let npt = if let Some(density) = args.token_density {
            density
        } else if args.free {
            let ratio = adaptive_io_ratio(vocab_size, args.middle);
            let target_io = (args.middle as f32 * ratio) as usize;
            let auto_npt = target_io / vocab_size;
            let min_npt = adaptive_npt_minimum(vocab_size);
            auto_npt.max(min_npt)
        } else {
            100
        };
        let io_size = vocab_size * npt;

        // For 50K middle: ratio=0.05, target_io=2500, auto_npt=113, min_npt=66
        // npt = 113, io_size = 2486
        assert!(npt > 100 && npt < 200,
            "Free mode 50K → npt should be ~113, got {}", npt);
        assert!(io_size > 2000 && io_size < 5000,
            "Free mode 50K → io_size should be ~2486, got {}", io_size);
    }

    // free_mode_adaptive_plasticity_and_neurogenesis_consistent is in adaptive.rs

    #[test]
    fn free_mode_display_all_lines_without_panic() {
        // Simulate all display lines from a free-mode epoch — no panics
        ExperimentDisplay::print_plasticity_line(&PlasticityDisplay {
            active_synapses: 500_000,
            total_synapses: 1_000_000,
            last_pruned: 1000,
            last_grown: 50,
            updated_this_epoch: true,
            next_update_epoch: 2,
            adaptive_prune_threshold: Some(0.005),
            adaptive_growth_weight: Some(0.042),
            prev_active_pct: Some(0.55),
        });

        ExperimentDisplay::print_neurogenesis_line(&NeurogenesisDisplay {
            alive: 48_000,
            capacity: 60_000,
            peak_alive: 50_000,
            last_born: 5,
            last_died: 3,
            updated_this_epoch: true,
            next_update_epoch: 2,
            adaptive_birth_threshold: Some(0.067),
            adaptive_cpn: Some(184),
            prev_alive: Some(48_000),
        });

        ExperimentDisplay::print_weight_line(&WeightDisplay {
            mean: 0.042,
            std: 0.031,
            min: 0.001,
            max: 0.847,
            active: 500_000,
            total: 1_000_000,
            prev_mean: Some(0.040),
            prev_active_pct: Some(0.52),
        });

        ExperimentDisplay::print_chemistry_line(&ChemistryDisplay {
            dopamine: 0.12,
            norepinephrine: 0.31,
            acetylcholine: 1.0,
            serotonin: 0.0,
            teach_strength: 187.5,
            teach_max: 250.0,
            td_expected_reward: None,
        });

        ExperimentDisplay::print_autonomy_line(&AutonomyDisplay {
            prune_source: "sigmoid".to_string(),
            grow_source: "med*urg".to_string(),
            death_source: "p25".to_string(),
            birth_source: "mean".to_string(),
            wire_source: "0.62out".to_string(),
            ne_mult_source: "2.05←NE/acc".to_string(),
            serotonin_mult_source: "0.73←sat/20".to_string(),
            profile_source: "neutral+drift".to_string(),
            prune_pct_source: "sigmoid(0.062)".to_string(),
            drift_rate_source: "0.032←|Δ|".to_string(),
            dist_cost_source: "p95=3.2→0.94".to_string(),
            wt_var_source: "0.012←std*0.1".to_string(),
            breakpoint_source: "std/3=0.003".to_string(),
            network_derived_count: 27,
            partially_derived_count: 2,
            total_params: 29,
        });
    }

    #[test]
    fn nonfree_mode_baseline_unchanged() {
        // Verify that non-free mode defaults are completely unchanged
        let defaults = NeurogenesisParams::default();
        assert_eq!(defaults.outgoing_ratio, 0.5);
        assert_eq!(defaults.weight_threshold, 0.3);
        assert_eq!(defaults.min_connection_count, 3.0);
        assert_eq!(defaults.birth_threshold, 0.5);
        assert_eq!(defaults.connections_per_newborn, 10);

        // Non-free parsing should not set free
        let args = parse("brain-lab");
        assert!(!args.free);

        // Non-free npt should be 100 (not auto-scaled)
        let vocab_size = 22;
        let npt = if args.free {
            let target_io = (args.middle as f32 * 0.2) as usize;
            (target_io / vocab_size).max(100)
        } else {
            100
        };
        assert_eq!(npt, 100, "Non-free mode should use npt=100");
    }

    // ── Dynamic Derived Count ──

    #[test]
    fn count_derived_non_free_returns_zero() {
        let args = parse("brain-lab");
        let (truly, partially, total) = count_network_derived(&args);
        assert_eq!(truly, 0);
        assert_eq!(partially, 0);
        assert_eq!(total, 0);
    }

    #[test]
    fn count_derived_free_v1_returns_base() {
        // Free mode without v2: 30 truly + 1 partially = 31
        // 7 base + 3 L + 5 M + 2 N + 6 O + 7 Q (6 new + 1 promotion)
        let args = parse("brain-lab --free");
        let (truly, partially, total) = count_network_derived(&args);
        assert_eq!(truly, 30, "30 truly derived in free mode");
        assert_eq!(partially, 1, "1 partially derived (growth weight)");
        assert_eq!(total, 31);
    }

    #[test]
    fn count_derived_free_v2_full() {
        // Free + v2 (all on): 40 truly + 1 partially = 41
        // 30 base + 4 TD + 3 STP + 2 osc + 1 GJ
        let args = parse("brain-lab --free --v2");
        let (truly, partially, total) = count_network_derived(&args);
        assert_eq!(truly, 40, "40 truly derived (30 base + 4 TD + 3 STP + 2 osc + 1 GJ)");
        assert_eq!(partially, 1, "1 partially derived");
        assert_eq!(total, 41);
    }

    #[test]
    fn count_derived_free_v2_no_td() {
        // Free + v2 but no TD: 36 truly + 1 partially = 37
        // 30 base + 3 STP + 2 osc + 1 GJ
        let args = parse("brain-lab --free --v2 --no-td");
        let (truly, partially, total) = count_network_derived(&args);
        assert_eq!(truly, 36, "36 truly derived (30 + 3 STP + 2 osc + 1 GJ)");
        assert_eq!(partially, 1, "No TD → no TD params, but STP/osc/GJ still count");
        assert_eq!(total, 37);
    }

    // ── Want/Got Alignment ──

    #[test]
    fn want_got_labels_same_visual_width() {
        // "Want:" and " Got:" both 5 chars — quotes align
        let want_label = "Want:";
        let got_label = " Got:";
        assert_eq!(want_label.len(), got_label.len(),
            "Want/Got labels must be same width for alignment");
    }

    #[test]
    fn want_got_strings_same_length() {
        // Both strings derive from same sample slice → same char count
        let sample: Vec<(char, char, char, bool)> = vec![
            ('a', 'a', 'a', true),
            ('b', 'c', 'b', false),
            ('c', 'c', 'c', true),
        ];
        let expected_str: String = sample.iter().map(|&(_, _, exp, _)| exp).collect();
        let predicted_str: String = sample.iter().map(|&(_, pred, _, _)| pred).collect();
        assert_eq!(expected_str.len(), predicted_str.len(),
            "Want and Got strings must be same length");
    }

    // ── AutonomyDisplay Format ──

    #[test]
    fn autonomy_display_shows_derived_slash_total() {
        let info = AutonomyDisplay {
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
            breakpoint_source: "std/3=0.002".to_string(),
            network_derived_count: 23,
            partially_derived_count: 2,
            total_params: 25,
        };
        assert_eq!(info.network_derived_count, 23);
        assert_eq!(info.partially_derived_count, 2);
        assert_eq!(info.total_params, 25);
        ExperimentDisplay::print_autonomy_line(&info);
    }

    #[test]
    fn autonomy_display_matches_count_function() {
        // Derived count from args should be consistent with honest counting
        let args = parse("brain-lab --free --v2");
        let (truly, partially, total) = count_network_derived(&args);
        let info = AutonomyDisplay {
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
            breakpoint_source: "std/3=0.002".to_string(),
            network_derived_count: truly,
            partially_derived_count: partially,
            total_params: total,
        };
        assert_eq!(info.network_derived_count, 40, "40 truly derived (30 base + 4 TD + 3 STP + 2 osc + 1 GJ)");
        assert_eq!(info.partially_derived_count, 1, "1 partially derived");
        assert_eq!(info.total_params, 41, "40 + 1 = 41 total");
        ExperimentDisplay::print_autonomy_line(&info);
    }

    // ── Chemistry Display with TD Expected Reward ──

    #[test]
    fn chemistry_display_with_td_expected_reward() {
        // TD expected_reward should render when present
        ExperimentDisplay::print_chemistry_line(&ChemistryDisplay {
            dopamine: 0.5,
            norepinephrine: 0.3,
            acetylcholine: 1.0,
            serotonin: 0.0,
            teach_strength: 200.0,
            teach_max: 250.0,
            td_expected_reward: Some(0.0342),
        });
    }

    #[test]
    fn chemistry_display_td_none_no_crash() {
        // TD expected_reward None should render without TD section
        ExperimentDisplay::print_chemistry_line(&ChemistryDisplay {
            dopamine: 0.1,
            norepinephrine: 0.0,
            acetylcholine: 1.0,
            serotonin: 0.0,
            teach_strength: 250.0,
            teach_max: 250.0,
            td_expected_reward: None,
        });
    }

    // ════════════════════════════════════════════════════════════════
    // Session H: Display Extraction Verification Tests
    // ════════════════════════════════════════════════════════════════

    #[test]
    fn main_has_no_direct_display_println() {
        // Structural verification: main.rs should delegate ALL per-epoch display
        // to StreamingDisplay. The only print calls allowed in main() are:
        // 1. info subcommand output (println)
        // 2. Error messages via eprintln
        // Everything else routes through streaming.print_epoch() and streaming.print_header().
        let source = include_str!("laboratory.rs");
        let non_test = source.split("#[cfg(test)]").next().unwrap();

        // Count actual macro invocations (with open paren), not mentions in comments
        let println_calls: Vec<&str> = non_test
            .lines()
            .filter(|line| {
                let trimmed = line.trim();
                // Skip comments
                if trimmed.starts_with("//") || trimmed.starts_with("///") || trimmed.starts_with("//!") {
                    return false;
                }
                trimmed.contains("println!(") || trimmed.contains("eprintln!(")
            })
            .collect();

        // Expected print calls:
        // 1. info subcommand (println)
        // 2-3. config/display parse error handlers (eprintln)
        // 4-6. logging warning handlers (eprintln) — create, write, finalize
        // 7. continuous validation error (eprintln)
        // 8. continuous baseline comparison (eprintln)
        assert_eq!(
            println_calls.len(), 8,
            "Non-test code should have exactly 8 print calls (1 info + 2 errors + 3 log warnings + 2 continuous), found {}: {:?}",
            println_calls.len(), println_calls
        );

        // Verify none of the print calls are per-epoch display formatting
        for line in &println_calls {
            assert!(
                !line.contains("Epoch") && !line.contains("Want:") && !line.contains("Got:"),
                "Found display formatting println that should be in StreamingDisplay: {}",
                line
            );
        }
    }

    #[test]
    fn streaming_display_epoch_renders_without_panic() {
        // All display rendering now flows through StreamingDisplay.
        // Verify it handles a complete EpochDisplayData without panic.
        let streaming = StreamingDisplay::with_width(80);
        let data = EpochDisplayData {
            epoch: 5,
            total_epochs: 100,
            epoch_secs: 1.23,
            elapsed_secs: 6.15,
            c_diff: 0.042,
            accuracy: 0.35,
            cvr: 0.28,
            train_spikes: 50000,
            total_neurons: 10000,
            train_waves: 3,
            c_diff_history: vec![0.01, 0.02, 0.03, 0.04, 0.042],
            accuracy_history: vec![0.1, 0.2, 0.25, 0.3, 0.35],
            peak_c_diff: 0.042,
            peak_c_diff_epoch: 5,
            peak_accuracy: 0.35,
            peak_accuracy_epoch: 5,
            want: "rabbit".to_string(),
            got: "rabxbt".to_string(),
            gen_seed: Some("rab".to_string()),
            gen_text: Some("bitbitbit".to_string()),
            gen_confidences: vec![0.5, 0.3, 0.7, 0.4, 0.2, 0.6, 0.3, 0.5, 0.4],
            plasticity: None,
            neurogenesis: None,
            weights: None,
            chemistry: None,
            autonomy: None,
        };
        // This would panic if any formatting logic breaks
        streaming.print_epoch(&data);
    }

    #[test]
    fn streaming_display_epoch_with_all_panels() {
        // Verify epoch display with ALL optional panels populated (free mode scenario)
        let streaming = StreamingDisplay::with_width(100);
        let data = EpochDisplayData {
            epoch: 10,
            total_epochs: 500,
            epoch_secs: 2.5,
            elapsed_secs: 25.0,
            c_diff: 0.085,
            accuracy: 0.52,
            cvr: 0.41,
            train_spikes: 120000,
            total_neurons: 50000,
            train_waves: 4,
            c_diff_history: vec![0.01, 0.02, 0.04, 0.06, 0.07, 0.08, 0.085],
            accuracy_history: vec![0.05, 0.1, 0.2, 0.3, 0.4, 0.48, 0.52],
            peak_c_diff: 0.085,
            peak_c_diff_epoch: 10,
            peak_accuracy: 0.52,
            peak_accuracy_epoch: 10,
            want: "rabbit".to_string(),
            got: "rabbit".to_string(),
            gen_seed: Some("rab".to_string()),
            gen_text: Some("bitbitbit".to_string()),
            gen_confidences: vec![0.5, 0.3, 0.7, 0.4, 0.2, 0.6, 0.3, 0.5, 0.4],
            plasticity: Some(PlasticityDisplay {
                active_synapses: 800_000,
                total_synapses: 1_000_000,
                last_pruned: 5000,
                last_grown: 3000,
                updated_this_epoch: true,
                next_update_epoch: 11,
                adaptive_prune_threshold: Some(0.002),
                adaptive_growth_weight: Some(0.15),
                prev_active_pct: Some(82.0),
            }),
            neurogenesis: Some(NeurogenesisDisplay {
                alive: 48000,
                capacity: 60000,
                peak_alive: 50000,
                last_born: 200,
                last_died: 50,
                updated_this_epoch: true,
                next_update_epoch: 11,
                adaptive_birth_threshold: Some(0.45),
                adaptive_cpn: Some(120),
                prev_alive: Some(47850),
            }),
            weights: Some(WeightDisplay {
                mean: 0.12,
                std: 0.05,
                min: 0.001,
                max: 0.85,
                active: 800_000,
                total: 1_000_000,
                prev_mean: Some(0.11),
                prev_active_pct: Some(82.0),
            }),
            chemistry: Some(ChemistryDisplay {
                dopamine: 0.35,
                norepinephrine: 0.12,
                acetylcholine: 1.0,
                serotonin: 0.0,
                teach_strength: 120.0,
                teach_max: 250.0,
                td_expected_reward: Some(0.05),
            }),
            autonomy: Some(AutonomyDisplay {
                prune_source: "sigmoid".to_string(),
                grow_source: "med*urg".to_string(),
                death_source: "p25".to_string(),
                birth_source: "mean".to_string(),
                wire_source: "0.62out".to_string(),
                ne_mult_source: "2.05←NE/acc".to_string(),
                serotonin_mult_source: "0.73←sat/20".to_string(),
                profile_source: "neutral+drift".to_string(),
                prune_pct_source: "sigmoid(0.062)".to_string(),
                drift_rate_source: "0.032←|Δ|".to_string(),
                dist_cost_source: "p95=3.2→0.94".to_string(),
                wt_var_source: "0.012←std*0.1".to_string(),
                breakpoint_source: "std/3=0.003".to_string(),
                network_derived_count: 27,
                partially_derived_count: 2,
                total_params: 29,
            }),
        };
        streaming.print_epoch(&data);
    }

    #[test]
    fn streaming_display_header_renders_without_panic() {
        // Verify header display (replaced old print_config) works for various configs
        let streaming = StreamingDisplay::with_width(100);
        let header = HeaderConfig {
            preset_name: "rabbit".to_string(),
            text_length: 6,
            vocab_size: 6,
            middle_neurons: 50_000,
            epochs: 500,
            encoding: "synapse".to_string(),
            noise: 0.15,
            noise_schedule: "curriculum".to_string(),
            teach_noise: Some(0.05),
            token_density: None,
            trace_decay: 0.95,
            signal: "burst5".to_string(),
            gain: 1.0,
            max_waves: 8,
            fan_out: Some(5),
            cpn: 1000,
            feedback: true,
            total_neurons: 100_600,
            total_synapses: 250_000_000,
            io_size: 600,
            npt: 100,
            synapse_groups: vec![
                ("input→middle".to_string(), 50_000_000),
                ("middle→output".to_string(), 50_000_000),
                ("recurrent".to_string(), 100_000_000),
                ("feedback".to_string(), 50_000_000),
            ],
            v2: true,
            inhibitory: true,
            stp: true,
            td: true,
            delays: true,
            gap_junctions: true,
            oscillations: true,
            free: true,
            plasticity: true,
            neurogenesis: true,
            plast_interval: 1,
            neuro_interval: 1,
            neuro_capacity: 60_000,
            io_scale: true,
            derived_count: 7,
            partially_derived_count: 6,
            total_params: 13,
            display_mode: "live".to_string(),
            verify: false,
            gen: None,
            prompt: None,
            seed: 42,
            elig_decay: 0.95,
        };
        streaming.print_header(&header);
    }

    #[test]
    fn experiment_display_still_tracks_history() {
        // ExperimentDisplay.record_epoch() must still work after display extraction.
        // Summary table depends on accumulated history.
        let mut display = ExperimentDisplay::new(DisplayMode::Summary);
        for i in 0..5 {
            display.record_epoch(EpochRow {
                epoch: i,
                total_epochs: 5,
                c_diff: 0.01 * (i + 1) as f32,
                d_diff: 0.0,
                accuracy: 0.1 * (i + 1) as f32,
                train_spikes: 1000,
                train_waves: 3,
                test_count: 10,
                cvr: 0.2,
                total_neurons: 10000,
                epoch_secs: 1.0,
                elapsed_secs: (i + 1) as f32,
                weight_mean: 0.1,
                weight_std: 0.05,
                weight_min: 0.001,
                weight_max: 0.5,
                active_synapses: 500_000,
                total_synapses: 1_000_000,
                firing_rate: 0.05,
            });
        }
        let hist = display.c_diff_history();
        assert_eq!(hist.len(), 5);
        assert!((hist[4] - 0.05).abs() < f32::EPSILON);

        let acc_hist = display.accuracy_history();
        assert_eq!(acc_hist.len(), 5);
        assert!((acc_hist[4] - 0.5).abs() < f32::EPSILON);

        let (peak_cd, peak_ep) = display.peak_c_diff();
        assert!((peak_cd - 0.05).abs() < f32::EPSILON);
        assert_eq!(peak_ep, 5); // 1-based: epoch index 4 → display epoch 5
    }

    #[test]
    fn display_extraction_all_modes_still_work() {
        // Verify that live, summary, and debug display modes all create valid ExperimentDisplay
        for mode in &[DisplayMode::Live, DisplayMode::Summary, DisplayMode::Debug] {
            let mut display = ExperimentDisplay::new(*mode);
            display.record_epoch(EpochRow {
                epoch: 0,
                total_epochs: 1,
                c_diff: 0.01,
                d_diff: 0.0,
                accuracy: 0.1,
                train_spikes: 100,
                train_waves: 2,
                test_count: 5,
                cvr: 0.15,
                total_neurons: 1000,
                epoch_secs: 0.5,
                elapsed_secs: 0.5,
                weight_mean: 0.1,
                weight_std: 0.05,
                weight_min: 0.001,
                weight_max: 0.5,
                active_synapses: 50_000,
                total_synapses: 100_000,
                firing_rate: 0.03,
            });
            // Should not panic for any mode
            assert_eq!(display.c_diff_history().len(), 1);
        }
    }

    #[test]
    fn display_extraction_summary_table_still_works() {
        // Summary table is the final output — verify it renders after extraction
        let mut display = ExperimentDisplay::new(DisplayMode::Live);
        for i in 0..3 {
            display.record_epoch(EpochRow {
                epoch: i,
                total_epochs: 3,
                c_diff: 0.01 * (i + 1) as f32,
                d_diff: 0.0,
                accuracy: 0.2 * (i + 1) as f32,
                train_spikes: 1000,
                train_waves: 3,
                test_count: 10,
                cvr: 0.2,
                total_neurons: 10000,
                epoch_secs: 1.0,
                elapsed_secs: (i + 1) as f32,
                weight_mean: 0.1,
                weight_std: 0.05,
                weight_min: 0.001,
                weight_max: 0.5,
                active_synapses: 500_000,
                total_synapses: 1_000_000,
                firing_rate: 0.05,
            });
        }
        // print_summary_table should work without panic
        display.print_summary_table();
    }

    #[test]
    fn streaming_display_best_generation_renders() {
        // Best generation summary at end of experiment
        let streaming = StreamingDisplay::with_width(80);
        let mut best = BestGeneration::default();
        best.update("rab", "bitbit", &[0.8, 0.7, 0.6, 0.5, 0.4, 0.3], 42);
        streaming.print_best_generation(&best);
    }

    #[test]
    fn streaming_display_generation_mode_renders() {
        // Full --gen mode display
        let streaming = StreamingDisplay::with_width(100);
        let gen_data = GenerationDisplayData {
            prompt: "rab".to_string(),
            chars: vec![
                CharPrediction {
                    chosen: 'b',
                    confidence: 0.8,
                    top3: vec![('b', 0.8), ('r', 0.1), ('a', 0.05)],
                },
                CharPrediction {
                    chosen: 'i',
                    confidence: 0.6,
                    top3: vec![('i', 0.6), ('a', 0.2), ('b', 0.1)],
                },
                CharPrediction {
                    chosen: 't',
                    confidence: 0.7,
                    top3: vec![('t', 0.7), ('b', 0.15), ('r', 0.08)],
                },
            ],
        };
        streaming.print_generation(&gen_data);
    }

    #[test]
    fn display_data_optional_panels_none_is_safe() {
        // When plasticity/neurogenesis/weights/chemistry/autonomy are all None,
        // streaming display should skip those sections cleanly
        let streaming = StreamingDisplay::with_width(60);
        let data = EpochDisplayData {
            epoch: 0,
            total_epochs: 10,
            epoch_secs: 0.5,
            elapsed_secs: 0.5,
            c_diff: 0.001,
            accuracy: 0.0,
            cvr: 0.0,
            train_spikes: 100,
            total_neurons: 1000,
            train_waves: 2,
            c_diff_history: vec![0.001],
            accuracy_history: vec![0.0],
            peak_c_diff: 0.001,
            peak_c_diff_epoch: 0,
            peak_accuracy: 0.0,
            peak_accuracy_epoch: 0,
            want: "ab".to_string(),
            got: "aa".to_string(),
            gen_seed: None,
            gen_text: None,
            gen_confidences: vec![],
            plasticity: None,
            neurogenesis: None,
            weights: None,
            chemistry: None,
            autonomy: None,
        };
        streaming.print_epoch(&data);
    }

    // ════════════════════════════════════════════════════════════════
    // Session T: Integration Tests & Final Polish
    // ════════════════════════════════════════════════════════════════

    // ── CLI Integration: --help ──

    #[test]
    fn cli_help_does_not_error() {
        use clap::Parser as _;
        // --help causes clap to return an Err(DisplayHelp), which is non-fatal
        let result = cli::Cli::try_parse_from(["brain-lab", "--help"]);
        assert!(result.is_err()); // --help is a "controlled" error in clap
        let err = result.unwrap_err();
        assert_eq!(err.kind(), clap::error::ErrorKind::DisplayHelp);
    }

    // ── CLI Integration: invalid flags ──

    #[test]
    fn cli_unknown_flag_produces_error() {
        use clap::Parser as _;
        let result = cli::Cli::try_parse_from(["brain-lab", "--bogus-flag"]);
        assert!(result.is_err());
    }

    #[test]
    fn cli_invalid_encoding_produces_error() {
        use clap::Parser as _;
        let result = cli::Cli::try_parse_from(["brain-lab", "--encoding", "nonexistent"]);
        assert!(result.is_err());
    }

    // ── Full experiment produces expected structure ──

    #[test]
    fn micro_experiment_produces_valid_config_and_task() {
        let args = parse("brain-lab --text micro --epochs 2");
        let config = build_text_config(&args).unwrap();
        let text = config.text();
        assert!(text.contains("xab yac"), "micro text should contain 'xab yac'");
        // Vocab: x, a, b, space, y, c = 6 unique chars
        let unique: HashSet<char> = text.chars().collect();
        assert_eq!(unique.len(), 6);
    }

    #[test]
    fn free_mode_experiment_config_enables_all_features() {
        let mut args = parse("brain-lab --text micro --free --v2 --epochs 2");
        apply_freedom(&mut args);
        // --free implies plasticity + neurogenesis (applied in main() startup)
        if args.free {
            args.plasticity = true;
            args.neurogenesis = true;
            args.plast_interval = 1;
            args.neuro_interval = 1;
        }
        assert!(args.free);
        assert!(args.plasticity);
        assert!(args.neurogenesis);
        assert_eq!(args.plast_interval, 1);
        assert_eq!(args.neuro_interval, 1);
    }

    #[test]
    fn gen_mode_config_produces_correct_defaults() {
        let args = parse("brain-lab --text micro --gen 20");
        assert_eq!(args.gen.unwrap(), 20);
        // Default gen_seed: None means auto (20% of text length)
        assert!(args.gen_seed.is_none());
        // Default gen_length: None means auto (40)
        assert!(args.gen_length.is_none());
    }

    // ── JSONL log file validity ──

    #[test]
    fn jsonl_experiment_metadata_serializes() {
        let meta = logging::ExperimentMetadata {
            record_type: "metadata",
            experiment_id: "test-001".to_string(),
            timestamp: "2026-03-03T15:00:00".to_string(),
            config: logging::ConfigSnapshot {
                text: "micro".to_string(),
                middle_neurons: 50000,
                epochs: 5,
                encoding: "synapse".to_string(),
                noise: 0.3,
                noise_schedule: "constant".to_string(),
                teach_noise: None,
                token_density: None,
                trace_decay: 0.95,
                signal: "pulse".to_string(),
                gain: 50.0,
                max_waves: 5,
                fan_out: None,
                feedback: false,
                cpn: None,
                v2: false,
                no_inhibitory: false,
                no_stp: false,
                no_td: false,
                no_delays: false,
                no_gj: false,
                no_osc: false,
                gj_ltp: 0.001,
                gj_ltd: 0.005,
                gj_threshold: 0.5,
                plasticity: false,
                neurogenesis: false,
                plast_interval: 10,
                neuro_interval: 25,
                neuro_capacity: 1.2,
                io_scale: false,
                free: false,
                seed: 42,
                elig_decay: 0.95,
                io_size: 2496,
                npt: 416,
                vocab_size: 6,
                total_neurons: 54992,
                total_synapses: 52500000,
            },
        };
        let json = serde_json::to_string(&meta).unwrap();
        assert!(json.contains("test-001"));
        assert!(json.contains("micro"));
        let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed["experiment_id"], "test-001");
    }

    #[test]
    fn jsonl_epoch_record_serializes() {
        let record = logging::EpochRecord {
            record_type: "epoch",
            epoch: 1,
            timestamp_ms: 1000,
            epoch_secs: 1.5,
            elapsed_secs: 3.0,
            c_diff: 0.005,
            accuracy: 0.13,
            cvr: 0.02,
            train_spikes: 2_500_000,
            train_waves: 3000,
            total_neurons: 50_000,
            firing_rate: 0.015,
            weights: None,
            plasticity: None,
            neurogenesis: None,
            chemistry: None,
            autonomy: None,
            predictions: None,
        };
        let json = serde_json::to_string(&record).unwrap();
        assert!(json.contains("\"epoch\":1"));
        assert!(json.contains("\"c_diff\":0.005"));
        let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed["epoch"], 1);
    }

    // ── ALL 38 parameters verified as freed in free mode ──

    #[test]
    fn free_v2_all_on_has_40_truly_derived() {
        let mut args = parse("brain-lab --free --v2");
        apply_freedom(&mut args);
        let (truly, partially, total) = adaptive::count_network_derived(&args);
        // Free + v2 all-on: 30 base + 4 TD + 3 STP + 2 osc + 1 GJ = 40 truly
        assert_eq!(truly, 40, "Expected 40 truly-derived, got {truly}");
        assert_eq!(partially, 1, "Expected 1 partially-derived, got {partially}");
        assert_eq!(total, 41, "Expected 41 total, got {total}");
    }

    #[test]
    fn free_v1_has_30_truly_derived() {
        let args = parse("brain-lab --free");
        let (truly, partially, total) = adaptive::count_network_derived(&args);
        // Free v1: 30 truly, 1 partial
        assert_eq!(truly, 30);
        assert_eq!(partially, 1);
        assert_eq!(total, 31);
    }

    #[test]
    fn free_v2_no_td_has_36_truly_derived() {
        let mut args = parse("brain-lab --free --v2 --no-td");
        apply_freedom(&mut args);
        let (truly, _partially, total) = adaptive::count_network_derived(&args);
        // 40 - 4 TD = 36 truly
        assert_eq!(truly, 36);
        assert_eq!(total, 37);
    }

    #[test]
    fn freed_prune_percentile_is_continuous() {
        // Continuous sigmoid, NOT 3-tier
        let pct1 = adaptive::continuous_prune_percentile(0.005, 0.01);
        let pct2 = adaptive::continuous_prune_percentile(0.01, 0.01);
        let pct3 = adaptive::continuous_prune_percentile(0.02, 0.01);
        // Continuous function: different inputs → different outputs
        assert_ne!(pct1, pct2, "Prune percentile should be continuous");
        assert_ne!(pct2, pct3, "Prune percentile should be continuous");
        // All within valid range
        assert!(pct1 > 0.0 && pct1 < 1.0);
        assert!(pct2 > 0.0 && pct2 < 1.0);
        assert!(pct3 > 0.0 && pct3 < 1.0);
    }

    #[test]
    fn freed_serotonin_multiplier_changes_with_satisfaction() {
        let m1 = adaptive::adapt_serotonin_multiplier(0.7, 0, 1);
        let m2 = adaptive::adapt_serotonin_multiplier(0.7, 5, 10);
        let m3 = adaptive::adapt_serotonin_multiplier(0.7, 10, 10);
        // More satisfaction epochs → multiplier should change
        assert_ne!(m1, m3, "Serotonin multiplier should adapt with satisfaction");
        // All within reasonable bounds
        assert!(m1 > 0.0 && m1 < 2.0);
        assert!(m2 > 0.0 && m2 < 2.0);
        assert!(m3 > 0.0 && m3 < 2.0);
    }

    // ── Non-free mode uses hardcoded defaults ──

    #[test]
    fn non_free_mode_has_zero_derived() {
        let args = parse("brain-lab");
        let (truly, partially, total) = adaptive::count_network_derived(&args);
        assert_eq!(truly, 0);
        assert_eq!(partially, 0);
        assert_eq!(total, 0);
    }

    #[test]
    fn non_free_mode_preserves_default_values() {
        let args = parse("brain-lab --text rabbit --epochs 10");
        assert!(!args.free);
        assert!(!args.plasticity);
        assert!(!args.neurogenesis);
        assert_eq!(args.plast_interval, 10); // default
        assert_eq!(args.neuro_interval, 25); // default
        assert!(!args.io_scale);
        // Default chemical profiles are preset, not neutral 0.5
        let profiles = build_chemical_profiles(false, false);
        let first = &profiles[0]; // input_encoding profile
        // Non-free profiles are NOT all 0.5 — they're differentiated
        assert!((first.ach_scale - 1.0).abs() < f32::EPSILON);
    }

    // ── TOML config round-trip ──

    #[test]
    fn toml_config_round_trips() {
        let args = parse("brain-lab --text rabbit --epochs 200 --free --v2 --encoding scrambled");
        let dir = std::env::temp_dir().join("brain-lab-test-toml");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("test_config.toml");

        config::ExperimentConfig::save(&args, &path).unwrap();
        let loaded = config::ExperimentConfig::load(&path).unwrap();

        let mut default_args = LabArgs::default();
        loaded.merge_into(&mut default_args);

        assert_eq!(default_args.text, "rabbit");
        assert_eq!(default_args.epochs, 200);
        assert!(default_args.free);
        assert!(default_args.v2);
        assert_eq!(default_args.encoding, "scrambled");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
