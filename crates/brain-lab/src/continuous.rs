//! Continuous brain simulation loop.
//!
//! Wires ContinuousBrain + TextStream + ObservationWindow + StreamingDisplay
//! into a single tick-based simulation with configurable intervals for
//! injection, observation, reward, plasticity, and neurogenesis.

use std::collections::HashMap;
use std::time::Instant;

use brain_gpu::{
    ContinuousBrain, EligibilityConfig, FlatSynapseConfig, GpuDevice, GrowthParams,
    KernelRegistry, NeuroParams, StdpConfig, ZoneConfig,
};
use brain_viz::{
    ChemistryDisplay, ContinuousDisplayData, ContinuousHeaderConfig, ContinuousSummaryData,
    StreamingDisplay, WeightDisplay,
};

use crate::logging::{
    ChemistryRecord, ContinuousConfigSnapshot, ContinuousMetadata, ContinuousObservationRecord,
    ContinuousSummaryRecord, ExperimentLog, WeightStatsRecord,
};
use crate::observe::{ObservationSnapshot, ObservationWindow};
use crate::stream::{TextStream, TokenMode};

// ─── Configuration ──────────────────────────────────────────────────────────

/// All parameters needed to run a continuous simulation.
#[derive(Debug, Clone)]
pub struct ContinuousConfig {
    // ── Text ──
    pub text: String,
    pub token_mode: TokenMode,

    // ── Network scale ──
    pub input_size: usize,
    pub network_size: usize,
    pub output_size: usize,
    pub cpn: usize,

    // ── Intervals (in ticks) ──
    pub injection_interval: u64,
    pub observe_interval: u64,
    pub reward_interval: u64,
    pub plasticity_interval: Option<u64>,
    pub neurogenesis_interval: Option<u64>,
    pub max_ticks: Option<u64>,

    // ── Learning ──
    pub stdp: StdpConfig,
    pub eligibility: EligibilityConfig,
    pub growth: GrowthParams,
    pub neuro: NeuroParams,

    // ── Input current ──
    pub injection_current: f32,
    pub input_weight: Option<f32>,

    // ── Reward ──
    pub reward_correct: f32,
    pub reward_wrong: f32,

    // ── Neurogenesis headroom ──
    pub neurogenesis_headroom: Option<f32>,

    // ── Experiment ──
    pub seed: u32,
    pub display: bool,
    pub log_path: Option<std::path::PathBuf>,

    // ── Sparse dispatch ──
    pub use_sparse: bool,
}

impl Default for ContinuousConfig {
    fn default() -> Self {
        Self {
            text: "hello".into(),
            token_mode: TokenMode::Neuron,
            input_size: 500,
            network_size: 10_000,
            output_size: 500,
            cpn: 100,
            injection_interval: 50,
            observe_interval: 1000,
            reward_interval: 100,
            plasticity_interval: None,
            neurogenesis_interval: None,
            max_ticks: None,
            stdp: StdpConfig::default(),
            eligibility: EligibilityConfig::default(),
            growth: GrowthParams::default(),
            neuro: NeuroParams::default(),
            injection_current: 250.0,
            input_weight: None,
            reward_correct: 1.0,
            reward_wrong: -0.5,
            neurogenesis_headroom: None,
            seed: 42,
            display: false,
            log_path: None,
            use_sparse: true,
        }
    }
}

// ─── Simulation Result ──────────────────────────────────────────────────────

/// Result of a continuous simulation run.
#[derive(Debug, Clone)]
pub struct ContinuousResult {
    pub total_ticks: u64,
    pub total_observations: usize,
    pub final_accuracy: f32,
    pub final_separation: f32,
    pub final_stability: f32,
    pub peak_accuracy: f32,
    pub peak_accuracy_tick: u64,
    pub peak_separation: f32,
    pub peak_separation_tick: u64,
    pub final_active_synapses: usize,
    pub final_alive_neurons: usize,
    pub accuracy_history: Vec<f32>,
    pub separation_history: Vec<f32>,
    pub reward_applications: u64,
    pub plasticity_cycles: u64,
    pub neurogenesis_cycles: u64,
    pub total_predictions: u64,
    pub total_abstentions: u64,
    pub total_correct: u64,
    pub total_zone_spikes: [u64; 3],
    pub coverage: f32,
    pub majority_accuracy: f32,
    pub beats_majority: bool,
}

// ─── Main Loop ──────────────────────────────────────────────────────────────

const SCORING_WINDOW: usize = 100;

/// Scoring, reward and the display have independent clocks. Keep the completed
/// input and its prediction together so a sample never borrows the next input.
struct CompletedWindow {
    tick: u64,
    injected: char,
    expected: char,
    spikes: [u64; 3],
    neuron_ticks: [u64; 3],
    snapshot: ObservationSnapshot,
}

/// Run a continuous brain simulation.
///
/// This is the core loop: construct brain, stream text, tick with learning,
/// observe predictions, apply rewards, and optionally restructure.
pub fn run_continuous(
    device: &GpuDevice,
    kernels: &KernelRegistry,
    config: &ContinuousConfig,
) -> Result<ContinuousResult, Box<dyn std::error::Error>> {
    run_with_probe(device, kernels, config, &mut ())
}

// The diagnostic changes one mechanism at a time while sharing the actual
// tick order, scoring and reward schedule. Normal runs use the no-op hooks.
trait RunProbe {
    fn prepare(&mut self, _brain: &mut ContinuousBrain) {}
    fn direct_stdp(&self) -> bool {
        true
    }
    fn prediction(&mut self, _input: char, _expected: char, _choice: Option<char>) {}
    fn finish(&mut self, _brain: &ContinuousBrain) {}
}

impl RunProbe for () {}

fn run_with_probe(
    device: &GpuDevice,
    kernels: &KernelRegistry,
    config: &ContinuousConfig,
    probe: &mut impl RunProbe,
) -> Result<ContinuousResult, Box<dyn std::error::Error>> {
    if config.injection_interval == 0
        || config.observe_interval == 0
        || config.reward_interval == 0
        || config.plasticity_interval == Some(0)
        || config.neurogenesis_interval == Some(0)
    {
        return Err("continuous intervals must be positive".into());
    }
    if config.text.is_empty() {
        return Err("continuous input must contain at least one character".into());
    }

    // ── Build zones ──
    let zone_config = ZoneConfig::new(
        config.input_size,
        config.network_size,
        config.output_size,
    );
    let synapse_config = FlatSynapseConfig {
        connections_per_neuron: config.cpn,
        ..Default::default()
    };

    // ── Build brain ──
    let mut brain = ContinuousBrain::new(
        device,
        kernels,
        &zone_config,
        &synapse_config,
        config.stdp,
        config.eligibility,
        config.seed,
        config.neurogenesis_headroom,
    )?;

    if let Some(weight) = config.input_weight {
        brain.set_input_weight(device, kernels, weight)?;
    }
    probe.prepare(&mut brain);
    let direct_stdp = probe.direct_stdp();

    // ── Build text stream ──
    let mut stream = TextStream::new(
        &config.text,
        config.input_size,
        config.token_mode.clone(),
        config.seed as u64,
    );

    // ── Build observation window ──
    // Output char patterns: map vocab chars to output zone neuron indices.
    // Use same approach as input: non-overlapping contiguous blocks in output zone.
    let output_zone = zone_config.output_range();
    let vocab = stream.vocab().to_vec();
    if config.output_size < vocab.len() {
        return Err("output zone must allocate at least one neuron per character".into());
    }
    let output_npc = config.output_size / vocab.len();
    let output_patterns: HashMap<char, Vec<u32>> = vocab
        .iter()
        .enumerate()
        .map(|(i, &ch)| {
            let start = output_zone.start + i * output_npc;
            let end = start + output_npc;
            let indices: Vec<u32> = (start as u32..end as u32).collect();
            (ch, indices)
        })
        .collect();
    let mut observer = ObservationWindow::new(
        output_zone.clone(),
        output_patterns,
        vocab.clone(),
        SCORING_WINDOW,
    );

    // ── Display setup ──
    let streaming = if config.display {
        let s = StreamingDisplay::new();
        let overlap = match &config.token_mode {
            TokenMode::Synapse { overlap } => Some(*overlap),
            TokenMode::Neuron => None,
        };
        let header = ContinuousHeaderConfig {
            text_length: stream.text_len(),
            vocab_size: vocab.len(),
            total_neurons: brain.neuron_capacity,
            total_synapses: brain.synapse_count,
            input_zone_size: config.input_size,
            network_zone_size: config.network_size,
            output_zone_size: config.output_size,
            cpn: config.cpn,
            synapse_capacity: brain.synapse_capacity,
            use_sparse: config.use_sparse,
            input_weight: config
                .input_weight
                .unwrap_or(synapse_config.initial_weight_mean),
            scoring_window: SCORING_WINDOW,
            token_mode: if config.token_mode.is_neuron() {
                "neuron".into()
            } else {
                "synapse".into()
            },
            overlap,
            injection_interval: config.injection_interval,
            observe_interval: config.observe_interval,
            reward_interval: config.reward_interval,
            plasticity_interval: config.plasticity_interval,
            neurogenesis_interval: config.neurogenesis_interval,
            max_ticks: config.max_ticks,
            stdp_a_plus: config.stdp.a_plus,
            stdp_a_minus: config.stdp.a_minus,
            trace_decay: config.stdp.trace_decay,
            elig_decay: config.eligibility.elig_decay,
            seed: config.seed as u64,
        };
        s.print_continuous_header(&header);
        Some(s)
    } else {
        None
    };

    // ── Logger setup ──
    let mut logger = if let Some(ref log_path) = config.log_path {
        let meta = ContinuousMetadata {
            record_type: "continuous_metadata",
            schema_version: 2,
            experiment_id: crate::logging::generate_experiment_id(),
            timestamp: crate::logging::timestamp_string(),
            config: ContinuousConfigSnapshot {
                use_sparse: config.use_sparse,
                input_weight: config.input_weight,
                scoring_window: SCORING_WINDOW,
                overlap: match config.token_mode {
                    TokenMode::Neuron => None,
                    TokenMode::Synapse { overlap } => Some(overlap),
                },
                text: config.text.clone(),
                token_mode: if config.token_mode.is_neuron() {
                    "neuron".into()
                } else {
                    "synapse".into()
                },
                input_size: config.input_size,
                network_size: config.network_size,
                output_size: config.output_size,
                cpn: config.cpn,
                injection_interval: config.injection_interval,
                observe_interval: config.observe_interval,
                reward_interval: config.reward_interval,
                plasticity_interval: config.plasticity_interval,
                neurogenesis_interval: config.neurogenesis_interval,
                max_ticks: config.max_ticks,
                seed: config.seed,
                total_neurons: brain.neuron_capacity,
                total_synapses: brain.synapse_count,
            },
        };
        Some(ExperimentLog::create_continuous(log_path, &meta)?)
    } else {
        None
    };

    // ── Tracking state ──
    let start_time = Instant::now();
    let mut peak_accuracy: f32 = 0.0;
    let mut peak_accuracy_tick: u64 = 0;
    let mut peak_separation: f32 = 0.0;
    let mut peak_separation_tick: u64 = 0;
    let mut total_observations: usize = 0;
    let mut reward_applications: u64 = 0;
    let mut plasticity_cycles: u64 = 0;
    let mut neurogenesis_cycles: u64 = 0;
    let mut total_predictions = 0u64;
    let mut total_abstentions = 0u64;
    let mut total_correct = 0u64;
    let mut total_zone_spikes = [0u64; 3];
    let mut window_spikes = [0u64; 3];
    let mut neuron_ticks = [0u64; 3];
    let mut zone_sizes = brain.zone_sizes();
    let mut last: Option<CompletedWindow> = None;
    let mut accuracy_history: Vec<f32> = Vec::new();
    let mut separation_history: Vec<f32> = Vec::new();
    let initial_active_synapses = brain.synapse_count;

    // ── Main tick loop ──
    // Decomposed tick cycle: reset → inject → transmit → tick → traces → STDP → eligibility → chemistry
    // We inject AFTER reset_currents so the current isn't zeroed.
    // brain.tick is incremented manually (not via tick() which bundles reset+transmit+tick+traces).
    let use_sparse = config.use_sparse;
    loop {
        // Check max ticks before doing work
        if let Some(max) = config.max_ticks {
            if brain.tick >= max {
                break;
            }
        }

        brain.tick += 1;
        let tick = brain.tick;

        // 0. Ensure sparse index is valid (no-op if not invalidated or dense mode)
        if use_sparse {
            brain.ensure_sparse_valid(device, kernels)?;
        }

        // The first character owns ticks 1..=injection_interval. Input is
        // applied once, after the reset, then the network has time to respond.
        brain.reset_currents(device, kernels)?;
        if (tick - 1) % config.injection_interval == 0 {
            brain.inject_input(stream.inject_indices(), config.injection_current);
        }

        // 2b. Transmit spikes through synapses (sparse or dense)
        brain.transmit_dispatch(device, kernels, use_sparse)?;

        // 2c. Izhikevich neuron integration
        brain.tick_neurons(device, kernels)?;

        // 2d. Update activity traces (always neuron-parallel, N-sized)
        brain.update_traces(device, kernels, brain.stdp.trace_decay)?;

        // 3. LEARN: local rules every tick (sparse or dense)
        if direct_stdp {
            brain.stdp_dispatch(device, kernels, use_sparse)?;
        }
        brain.eligibility_dispatch(device, kernels, use_sparse)?;
        brain.update_chemistry();

        // Tick sampling alone can miss every pulse. Metal has completed the
        // dispatches above, so the shared spike buffer needs no readback copy.
        for (count, spikes) in window_spikes.iter_mut().zip(brain.zone_spikes()) {
            *count += u64::from(spikes);
        }
        for (count, size) in neuron_ticks.iter_mut().zip(zone_sizes) {
            *count += size as u64;
        }

        if tick % config.injection_interval == 0 {
            let injected = stream.current_char();
            let expected = stream.next_char();
            // Old traces decay slowly. A window without output spikes abstains
            // even if a previous character left a nonzero trace.
            let mut traces = brain.read_output_traces();
            if window_spikes[2] == 0 {
                traces.fill(0.0);
            }
            let snapshot = observer.snapshot(&traces, expected);
            probe.prediction(injected, expected, snapshot.prediction.predicted_char);
            total_predictions += 1;
            total_abstentions += u64::from(snapshot.prediction.predicted_char.is_none());
            total_correct += u64::from(snapshot.prediction.correct);
            for (sum, count) in total_zone_spikes.iter_mut().zip(window_spikes) {
                *sum += count;
            }

            if snapshot.metrics.accuracy > peak_accuracy || total_predictions == 1 {
                peak_accuracy = snapshot.metrics.accuracy;
                peak_accuracy_tick = tick;
            }
            if snapshot.separation > peak_separation || total_predictions == 1 {
                peak_separation = snapshot.separation;
                peak_separation_tick = tick;
            }

            // Coalesce reward deadlines within a single character. Never
            // reward a partial input or score the same response twice.
            let previous_tick = tick - config.injection_interval;
            if tick / config.reward_interval > previous_tick / config.reward_interval {
                let reward = if snapshot.prediction.correct {
                    config.reward_correct
                } else {
                    config.reward_wrong
                };
                brain.apply_reward_dispatch(device, kernels, reward, use_sparse)?;
                reward_applications += 1;
                if snapshot.prediction.correct {
                    brain.release_dopamine(0.5);
                }
            }

            last = Some(CompletedWindow {
                tick,
                injected,
                expected,
                spikes: window_spikes,
                neuron_ticks,
                snapshot,
            });
            neuron_ticks = [0; 3];
            window_spikes = [0; 3];
            stream.advance();
        }

        // A sample can fall between characters. The scored tick and counters
        // explicitly refer to the last completed window. Skip startup samples.
        if let Some(scored) = last
            .as_ref()
            .filter(|_| tick % config.observe_interval == 0)
        {
            let snapshot = &scored.snapshot;
            let metrics = snapshot.metrics;
            let accuracy = metrics.accuracy;
            let separation = snapshot.separation;
            let stability = snapshot.stability;
            accuracy_history.push(accuracy);
            separation_history.push(separation);
            total_observations += 1;

            let zone_firing = std::array::from_fn(|i| {
                scored.spikes[i] as f32 / scored.neuron_ticks[i].max(1) as f32
            });
            let firing_rate = scored.spikes.iter().sum::<u64>() as f32
                / scored.neuron_ticks.iter().sum::<u64>().max(1) as f32;
            // Reading the whole synapse array is expensive. Share one snapshot
            // between consumers and skip the read if neither is enabled.
            let brain_snapshot = std::cell::LazyCell::new(|| brain.sample_state());

            // JSONL logging
            if let Some(ref mut log) = logger {
                let weight_stats = brain_snapshot.weight_stats;
                let record = ContinuousObservationRecord {
                    record_type: "observation",
                    tick,
                    timestamp_ms: crate::logging::now_ms(),
                    elapsed_secs: start_time.elapsed().as_secs_f32(),
                    scored_tick: scored.tick,
                    injected_char: scored.injected,
                    predicted_char: snapshot.prediction.predicted_char,
                    expected_char: scored.expected,
                    zone_spikes: scored.spikes,
                    correct: snapshot.prediction.correct,
                    confidence: snapshot.prediction.confidence,
                    accuracy,
                    separation,
                    stability,
                    firing_rate,
                    alive_neurons: brain_snapshot.alive_neurons,
                    active_synapses: brain_snapshot.active_synapses,
                    window_count: metrics.count,
                    abstentions: metrics.abstentions,
                    coverage: metrics.coverage,
                    majority_accuracy: metrics.majority_accuracy,
                    trend_slope: metrics.trend_slope,
                    beats_majority: metrics.beats_majority,
                    weights: Some(WeightStatsRecord {
                        mean: weight_stats.mean,
                        std: weight_stats.std,
                        min: weight_stats.min,
                        max: weight_stats.max,
                        active: brain_snapshot.active_synapses as u64,
                        total: brain.synapse_capacity as u64,
                    }),
                    chemistry: Some(ChemistryRecord {
                        dopamine: brain.chemistry.dopamine,
                        norepinephrine: brain.chemistry.norepinephrine,
                        acetylcholine: brain.chemistry.acetylcholine,
                        serotonin: brain.chemistry.serotonin,
                        teach_strength: 0.0,
                        td_expected_reward: None,
                    }),
                };
                log.log_observation(&record)?;
            }

            // Display
            if let Some(ref s) = streaming {
                let weight_stats = brain_snapshot.weight_stats;
                let display_data = ContinuousDisplayData {
                    tick,
                    elapsed_secs: start_time.elapsed().as_secs_f32(),
                    firing_rate,
                    zone_firing,
                    zone_spikes: scored.spikes,
                    alive_neurons: brain_snapshot.alive_neurons,
                    total_neurons: brain.neuron_capacity,
                    active_synapses: brain_snapshot.active_synapses,
                    total_synapses: brain.synapse_capacity,
                    scored_tick: scored.tick,
                    injected_char: scored.injected,
                    expected_char: scored.expected,
                    predicted_char: snapshot.prediction.predicted_char,
                    confidence: snapshot.prediction.confidence,
                    correct: snapshot.prediction.correct,
                    top_scores: snapshot
                        .prediction
                        .scores
                        .iter()
                        .take(5)
                        .cloned()
                        .collect(),
                    accuracy,
                    separation,
                    stability,
                    accuracy_history: observer
                        .prediction_history()
                        .map(|b| if b { 1.0 } else { 0.0 })
                        .collect(),
                    separation_history: observer.separation_history().iter().copied().collect(),
                    stability_history: observer.stability_history().iter().copied().collect(),
                    weights: Some(WeightDisplay {
                        mean: weight_stats.mean,
                        std: weight_stats.std,
                        min: weight_stats.min,
                        max: weight_stats.max,
                        active: brain_snapshot.active_synapses as u64,
                        total: brain.synapse_capacity as u64,
                        prev_mean: None,
                        prev_active_pct: None,
                    }),
                    chemistry: Some(ChemistryDisplay {
                        dopamine: brain.chemistry.dopamine,
                        norepinephrine: brain.chemistry.norepinephrine,
                        acetylcholine: brain.chemistry.acetylcholine,
                        serotonin: brain.chemistry.serotonin,
                        teach_strength: 0.0,
                        teach_max: 250.0,
                        td_expected_reward: None,
                    }),
                    text_position: ((total_predictions - 1) % stream.text_len() as u64) as usize
                        + 1,
                    text_length: stream.text_len(),
                    passes: ((total_predictions - 1) / stream.text_len() as u64) as usize,
                    window_count: metrics.count,
                    coverage: metrics.coverage,
                    majority_accuracy: metrics.majority_accuracy,
                    beats_majority: metrics.beats_majority,
                };
                s.print_observation(&display_data);
            }
        }

        // 5. RESTRUCTURE: structural plasticity
        if let Some(interval) = config.plasticity_interval {
            if tick % interval == 0 {
                let threshold = brain.weight_stats().mean * 0.5;
                let _ = brain.prune_synapses(device, kernels, threshold, 0.0, 10000)?;
                let grow_seed = (tick as u32).wrapping_mul(7919);
                let _ = brain.grow_synapses(device, kernels, &config.growth, grow_seed)?;
                plasticity_cycles += 1;
            }
        }

        // 6. RESTRUCTURE: neurogenesis
        if let Some(interval) = config.neurogenesis_interval {
            if brain.neurogenesis.is_some() && tick % interval == 0 {
                let ng_seed = (tick as u32).wrapping_mul(9973);
                let _ = brain.neurogenesis_cycle(device, kernels, &config.neuro, ng_seed)?;
                neurogenesis_cycles += 1;
                zone_sizes = brain.zone_sizes();
            }
        }
    }

    // ── Final state ──
    probe.finish(&brain);
    let final_snapshot = brain.sample_state();
    let metrics = observer.online_metrics();
    let last_separation = last.as_ref().map_or(0.0, |w| w.snapshot.separation);
    let last_stability = last.as_ref().map_or(0.0, |w| w.snapshot.stability);

    if let Some(mut log) = logger {
        log.log_continuous_summary(&ContinuousSummaryRecord {
            record_type: "continuous_summary",
            total_ticks: brain.tick,
            total_predictions,
            total_abstentions,
            total_correct,
            total_zone_spikes,
            window_count: metrics.count,
            final_accuracy: metrics.accuracy,
            majority_accuracy: metrics.majority_accuracy,
            coverage: metrics.coverage,
            beats_majority: metrics.beats_majority,
        })?;
        log.finalize()?;
    }

    // ── Summary display ──
    if let Some(ref s) = streaming {
        let summary = ContinuousSummaryData {
            total_ticks: brain.tick,
            total_elapsed_secs: start_time.elapsed().as_secs_f32(),
            total_observations,
            total_predictions,
            total_abstentions,
            total_correct,
            total_zone_spikes,
            window_count: metrics.count,
            majority_accuracy: metrics.majority_accuracy,
            coverage: metrics.coverage,
            peak_accuracy,
            peak_accuracy_tick,
            peak_separation,
            peak_separation_tick,
            final_accuracy: metrics.accuracy,
            final_separation: last_separation,
            final_stability: last_stability,
            accuracy_history: accuracy_history.clone(),
            separation_history: separation_history.clone(),
            initial_synapses: initial_active_synapses,
            final_active_synapses: final_snapshot.active_synapses,
            final_alive_neurons: final_snapshot.alive_neurons,
            total_neurons: brain.neuron_capacity,
        };
        s.print_continuous_summary(&summary);
    }

    Ok(ContinuousResult {
        total_ticks: brain.tick,
        total_observations,
        final_accuracy: metrics.accuracy,
        final_separation: last_separation,
        final_stability: last_stability,
        peak_accuracy,
        peak_accuracy_tick,
        peak_separation,
        peak_separation_tick,
        final_active_synapses: final_snapshot.active_synapses,
        final_alive_neurons: final_snapshot.alive_neurons,
        accuracy_history,
        separation_history,
        reward_applications,
        plasticity_cycles,
        neurogenesis_cycles,
        total_predictions,
        total_abstentions,
        total_correct,
        total_zone_spikes,
        coverage: metrics.coverage,
        majority_accuracy: metrics.majority_accuracy,
        beats_majority: metrics.beats_majority,
    })
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod probe;

#[cfg(test)]
mod tests {
    use super::*;

    fn make_gpu() -> (GpuDevice, KernelRegistry) {
        let mut device = GpuDevice::new().expect("GPU device");
        let kernels = KernelRegistry::new(&mut device).expect("kernel registry");
        (device, kernels)
    }

    #[test]
    fn partial_first_character_cannot_earn_reward_or_enter_history() {
        let (device, kernels) = make_gpu();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("partial.jsonl");
        let config = ContinuousConfig {
            text: "ab".into(),
            input_size: 20,
            network_size: 50,
            output_size: 20,
            cpn: 4,
            injection_interval: 10,
            observe_interval: 1,
            reward_interval: 1,
            max_ticks: Some(9),
            log_path: Some(path.clone()),
            ..Default::default()
        };
        let result = run_continuous(&device, &kernels, &config).unwrap();
        assert_eq!(result.total_predictions, 0);
        assert_eq!(result.total_observations, 0);
        assert_eq!(result.reward_applications, 0);
        let log = std::fs::read_to_string(path).unwrap();
        assert_eq!(log.lines().count(), 2);
        let summary: serde_json::Value = serde_json::from_str(log.lines().last().unwrap()).unwrap();
        assert_eq!(summary["record_type"], "continuous_summary");
        assert_eq!(summary["window_count"], 0);
        assert_eq!(summary["beats_majority"], false);
    }

    // ── Continuous loop runs 1000 ticks without crash ────────────────────

    #[test]
    fn test_continuous_loop_neuron_mode_1000_ticks() {
        let (device, kernels) = make_gpu();
        let config = ContinuousConfig {
            text: "hello".into(),
            token_mode: TokenMode::Neuron,
            input_size: 100,
            network_size: 500,
            output_size: 100,
            cpn: 10,
            injection_interval: 10,
            observe_interval: 100,
            reward_interval: 50,
            max_ticks: Some(1000),
            display: false,
            ..Default::default()
        };
        let result = run_continuous(&device, &kernels, &config).unwrap();
        assert_eq!(result.total_ticks, 1000);
        assert!(result.total_observations >= 10, "should have ~10 observations, got {}", result.total_observations);
        assert!(result.reward_applications >= 20, "should have ~20 reward events, got {}", result.reward_applications);
    }

    #[test]
    fn test_continuous_loop_synapse_mode_1000_ticks() {
        let (device, kernels) = make_gpu();
        let config = ContinuousConfig {
            text: "hello".into(),
            token_mode: TokenMode::Synapse { overlap: 0.5 },
            input_size: 100,
            network_size: 500,
            output_size: 100,
            cpn: 10,
            injection_interval: 10,
            observe_interval: 100,
            reward_interval: 50,
            max_ticks: Some(1000),
            display: false,
            ..Default::default()
        };
        let result = run_continuous(&device, &kernels, &config).unwrap();
        assert_eq!(result.total_ticks, 1000);
        assert!(result.total_observations >= 10);
    }

    fn assert_distinct_responses(mode: TokenMode) {
        let (device, kernels) = make_gpu();
        let zone = ZoneConfig::new(120, 600, 120);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 600,
            ..Default::default()
        };
        let mut brain = ContinuousBrain::new(
            &device, &kernels, &zone, &syn,
            StdpConfig::default(), EligibilityConfig::default(), 42, None,
        ).unwrap();
        let stream = TextStream::new("xab yac ", 120, mode, 42);

        let mut response = |ch| {
            brain.reset(&device, &kernels, 0.05).unwrap();
            brain.set_input_weight(&device, &kernels, 0.90).unwrap();
            for t in 0..20 {
                brain.reset_currents(&device, &kernels).unwrap();
                if t == 0 {
                    brain.inject_input(stream.pattern_for(ch).unwrap(), 250.0);
                }
                brain.transmit(&device, &kernels).unwrap();
                brain.tick_neurons(&device, &kernels).unwrap();
                brain
                    .update_traces(&device, &kernels, brain.stdp.trace_decay)
                    .unwrap();
            }
            let traces = brain.read_output_traces();
            assert!(traces.iter().any(|&x| x > 0.0), "silent response to {ch:?}");
            traces
        };
        let a = response('a');
        let b = response('b');
        assert!(a.iter().zip(b).any(|(a, b)| (a - b).abs() > 1e-4));
    }

    #[test]
    fn test_neuron_mode_different_chars_different_traces() {
        assert_distinct_responses(TokenMode::Neuron);
    }

    #[test]
    fn test_synapse_mode_overlapping_inputs_downstream_activity() {
        assert_distinct_responses(TokenMode::Synapse { overlap: 1.0 / 6.0 });
    }

    #[test]
    fn silent_stream_counts_all_characters_and_all_input_spikes() {
        let (device, kernels) = make_gpu();
        let config = ContinuousConfig {
            text: "ab".into(),
            input_size: 100,
            network_size: 1000,
            output_size: 100,
            cpn: 20,
            injection_interval: 10,
            observe_interval: 200,
            reward_interval: 25,
            max_ticks: Some(2000),
            ..Default::default()
        };
        let result = run_continuous(&device, &kernels, &config).unwrap();
        assert_eq!(result.total_predictions, 200);
        assert_eq!(result.total_observations, 10);
        assert_eq!(result.total_zone_spikes, [10000, 0, 0]);
        assert_eq!(result.total_abstentions, 200);
        assert_eq!(result.total_correct, 0);
        assert_eq!(result.coverage, 0.0);
        assert_eq!(result.final_accuracy, 0.0);
        assert_eq!(result.majority_accuracy, 0.5);
        assert!(!result.beats_majority);
    }

    #[test]
    fn mid_window_logs_and_rewards_use_only_complete_characters() {
        let (device, kernels) = make_gpu();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("observations.jsonl");
        let config = ContinuousConfig {
            text: "éx ".into(),
            input_size: 60,
            network_size: 100,
            output_size: 60,
            cpn: 5,
            injection_interval: 10,
            observe_interval: 4,
            reward_interval: 3,
            neurogenesis_headroom: Some(1.5),
            max_ticks: Some(43),
            log_path: Some(path.clone()),
            ..Default::default()
        };
        let result = run_continuous(&device, &kernels, &config).unwrap();
        assert_eq!(result.total_predictions, 4);
        assert_eq!(result.reward_applications, 4);
        assert_eq!(result.total_observations, 8);
        assert_eq!(result.total_zone_spikes, [80, 0, 0]);
        let log = std::fs::read_to_string(path).unwrap();
        let rows: Vec<serde_json::Value> = log
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(rows.len(), 10);
        assert_eq!(rows[0]["schema_version"], 2);
        assert_eq!(rows[0]["config"]["use_sparse"], true);
        assert_eq!(rows[0]["config"]["total_neurons"], 330);
        for (index, row) in rows[1..9].iter().enumerate() {
            let tick = (index + 3) * 4;
            let n = tick / 10;
            assert_eq!(row["tick"], tick);
            assert_eq!(row["scored_tick"], n * 10);
            assert_eq!(row["window_count"], n);
            assert_eq!(row["abstentions"], n);
            assert_eq!(row["injected_char"], ["é", "x", " "][(n - 1) % 3]);
            assert_eq!(row["expected_char"], ["é", "x", " "][n % 3]);
            assert_eq!(row["zone_spikes"], serde_json::json!([20, 0, 0]));
            // Unoccupied headroom must not dilute the rate per live neuron.
            assert_eq!(row["alive_neurons"], 220);
            assert!((row["firing_rate"].as_f64().unwrap() - 20.0 / 2200.0).abs() < 1e-7);
            assert!(row.get("predicted_char").unwrap().is_null());
            assert_eq!(row["correct"], false);
            assert_eq!(row["chemistry"]["dopamine"], 0.0);
        }
        assert_eq!(rows[9]["record_type"], "continuous_summary");
        assert_eq!(rows[9]["total_predictions"], 4);
        assert_eq!(rows[9]["total_abstentions"], 4);
    }

    #[test]
    fn observations_do_not_change_scores_or_reward_timing() {
        let (device, kernels) = make_gpu();
        let mut config = ContinuousConfig {
            text: "xab yac ".into(),
            input_size: 120,
            network_size: 600,
            output_size: 120,
            cpn: 512,
            input_weight: Some(0.90),
            injection_interval: 25,
            observe_interval: 50,
            reward_interval: 50,
            max_ticks: Some(200),
            ..Default::default()
        };
        let result = run_continuous(&device, &kernels, &config).unwrap();
        config.observe_interval = 1000;
        let no_samples = run_continuous(&device, &kernels, &config).unwrap();
        assert_eq!(result.total_predictions, 8);
        assert_eq!(result.reward_applications, 4);
        assert_eq!(result.total_observations, 4);
        assert_eq!(no_samples.total_observations, 0);
        assert!(result.total_zone_spikes.iter().all(|&v| v > 0));
        assert!(result.coverage > 0.0);
        assert_eq!(result.total_correct, no_samples.total_correct);
        assert_eq!(result.coverage, no_samples.coverage);
        assert_eq!(result.total_predictions, no_samples.total_predictions);
        assert_eq!(result.reward_applications, no_samples.reward_applications);
    }

    #[test]
    fn test_synapse_mode_full_loop_runs() {
        let (device, kernels) = make_gpu();
        let config = ContinuousConfig {
            text: "hello".into(),
            token_mode: TokenMode::Synapse { overlap: 0.5 },
            input_size: 100,
            network_size: 500,
            output_size: 100,
            cpn: 10,
            injection_interval: 10,
            observe_interval: 200,
            reward_interval: 50,
            max_ticks: Some(1000),
            display: false,
            ..Default::default()
        };
        let result = run_continuous(&device, &kernels, &config).unwrap();
        assert_eq!(result.total_ticks, 1000);
    }

    // ── Reward applied correctly based on prediction ────────────────────

    #[test]
    fn test_reward_applied_at_correct_intervals() {
        let (device, kernels) = make_gpu();
        let config = ContinuousConfig {
            text: "ab".into(),
            token_mode: TokenMode::Neuron,
            input_size: 50,
            network_size: 200,
            output_size: 50,
            cpn: 5,
            injection_interval: 10,
            observe_interval: 100,
            reward_interval: 25,
            max_ticks: Some(500),
            display: false,
            ..Default::default()
        };
        let result = run_continuous(&device, &kernels, &config).unwrap();
        // reward_interval=25, max_ticks=500 → 500/25 = 20 reward events
        assert_eq!(result.reward_applications, 20, "should have exactly 20 reward applications");
    }

    #[test]
    fn test_reward_changes_weights() {
        let (device, kernels) = make_gpu();
        let zone = ZoneConfig::new(50, 200, 50);
        let syn = FlatSynapseConfig { connections_per_neuron: 5, ..Default::default() };
        let brain = ContinuousBrain::new(
            &device, &kernels, &zone, &syn,
            StdpConfig::default(), EligibilityConfig::default(), 42, None,
        ).unwrap();

        // Isolate the reward term from STDP. Every active synapse is eligible.
        brain.eligibility.as_mut_slice().fill(0.5);
        let before = brain.weight_stats().mean;
        brain.apply_reward(&device, &kernels, 1.0).unwrap();
        let after = brain.weight_stats().mean;
        let expected = before + 0.5 * brain.eligibility_config.learning_rate;
        assert!((after - expected).abs() < 1e-6);
        assert!(after > before);
    }

    // ── Plasticity triggers at correct intervals ────────────────────────

    #[test]
    fn test_plasticity_triggers_at_intervals() {
        let (device, kernels) = make_gpu();
        let config = ContinuousConfig {
            text: "ab".into(),
            token_mode: TokenMode::Neuron,
            input_size: 50,
            network_size: 200,
            output_size: 50,
            cpn: 5,
            injection_interval: 10,
            observe_interval: 500,
            reward_interval: 50,
            plasticity_interval: Some(100),
            max_ticks: Some(500),
            display: false,
            ..Default::default()
        };
        let result = run_continuous(&device, &kernels, &config).unwrap();
        // plasticity_interval=100, max_ticks=500 → 5 plasticity cycles
        assert_eq!(result.plasticity_cycles, 5, "should have 5 plasticity cycles");
    }

    #[test]
    fn test_neurogenesis_triggers_at_intervals() {
        let (device, kernels) = make_gpu();
        let config = ContinuousConfig {
            text: "ab".into(),
            token_mode: TokenMode::Neuron,
            input_size: 50,
            network_size: 200,
            output_size: 50,
            cpn: 5,
            injection_interval: 10,
            observe_interval: 500,
            reward_interval: 50,
            neurogenesis_interval: Some(250),
            neurogenesis_headroom: Some(1.2),
            max_ticks: Some(500),
            display: false,
            ..Default::default()
        };
        let result = run_continuous(&device, &kernels, &config).unwrap();
        // neurogenesis_interval=250, max_ticks=500 → 2 neurogenesis cycles
        assert_eq!(result.neurogenesis_cycles, 2, "should have 2 neurogenesis cycles");
    }

    // ── Full pipeline: inject → tick → learn → observe cycle ────────────

    #[test]
    fn test_full_pipeline_inject_tick_learn_observe() {
        let (device, kernels) = make_gpu();
        let config = ContinuousConfig {
            text: "abc".into(),
            token_mode: TokenMode::Neuron,
            input_size: 90,
            network_size: 500,
            output_size: 90,
            cpn: 10,
            injection_interval: 5,
            observe_interval: 50,
            reward_interval: 25,
            max_ticks: Some(500),
            display: false,
            ..Default::default()
        };
        let result = run_continuous(&device, &kernels, &config).unwrap();

        // Full pipeline should produce:
        assert_eq!(result.total_ticks, 500);
        assert!(result.total_observations >= 10, "should have observations");
        assert!(result.reward_applications >= 20, "should have reward events");
        // Accuracy should be recorded
        assert!(!result.accuracy_history.is_empty(), "should have accuracy history");
        // Separation should be recorded
        assert!(!result.separation_history.is_empty(), "should have separation history");
    }

    #[test]
    fn test_full_pipeline_with_plasticity_and_neurogenesis() {
        let (device, kernels) = make_gpu();
        let config = ContinuousConfig {
            text: "ab".into(),
            token_mode: TokenMode::Neuron,
            input_size: 50,
            network_size: 200,
            output_size: 50,
            cpn: 5,
            injection_interval: 10,
            observe_interval: 200,
            reward_interval: 50,
            plasticity_interval: Some(200),
            neurogenesis_interval: Some(200),
            neurogenesis_headroom: Some(1.2),
            max_ticks: Some(600),
            display: false,
            ..Default::default()
        };
        let result = run_continuous(&device, &kernels, &config).unwrap();
        assert_eq!(result.total_ticks, 600);
        assert!(result.plasticity_cycles >= 3);
        assert!(result.neurogenesis_cycles >= 3);
        assert!(result.total_observations >= 3);
    }

    #[test]
    fn test_full_pipeline_all_intervals_active() {
        let (device, kernels) = make_gpu();
        let config = ContinuousConfig {
            text: "hello world".into(),
            token_mode: TokenMode::Neuron,
            input_size: 200,
            network_size: 500,
            output_size: 200,
            cpn: 10,
            injection_interval: 5,
            observe_interval: 100,
            reward_interval: 20,
            plasticity_interval: Some(500),
            max_ticks: Some(1000),
            display: false,
            ..Default::default()
        };
        let result = run_continuous(&device, &kernels, &config).unwrap();
        assert_eq!(result.total_ticks, 1000);
        assert!(result.total_observations >= 10);
        assert!(result.reward_applications >= 50);
        assert!(result.plasticity_cycles >= 2);
    }

    // ── Session F: Sparse integration in runner ─────────────────────────

    #[test]
    fn test_continuous_sparse_mode_1000_ticks() {
        let (device, kernels) = make_gpu();
        let config = ContinuousConfig {
            text: "hello".into(),
            token_mode: TokenMode::Neuron,
            input_size: 100,
            network_size: 500,
            output_size: 100,
            cpn: 10,
            injection_interval: 10,
            observe_interval: 100,
            reward_interval: 50,
            max_ticks: Some(1000),
            display: false,
            use_sparse: true,
            ..Default::default()
        };
        let result = run_continuous(&device, &kernels, &config).unwrap();
        assert_eq!(result.total_ticks, 1000);
        assert!(result.total_observations >= 10);
        assert!(result.reward_applications >= 20);
    }

    #[test]
    fn test_continuous_dense_mode_matches_default() {
        let (device, kernels) = make_gpu();
        let config = ContinuousConfig {
            text: "ab".into(),
            token_mode: TokenMode::Neuron,
            input_size: 50,
            network_size: 200,
            output_size: 50,
            cpn: 5,
            injection_interval: 10,
            observe_interval: 100,
            reward_interval: 50,
            max_ticks: Some(500),
            display: false,
            use_sparse: false,
            ..Default::default()
        };
        let result = run_continuous(&device, &kernels, &config).unwrap();
        assert_eq!(result.total_ticks, 500);
        assert!(result.total_observations >= 5);
    }

    #[test]
    fn test_continuous_sparse_with_plasticity() {
        let (device, kernels) = make_gpu();
        let config = ContinuousConfig {
            text: "ab".into(),
            token_mode: TokenMode::Neuron,
            input_size: 50,
            network_size: 200,
            output_size: 50,
            cpn: 5,
            injection_interval: 10,
            observe_interval: 200,
            reward_interval: 50,
            plasticity_interval: Some(200),
            max_ticks: Some(600),
            display: false,
            use_sparse: true,
            ..Default::default()
        };
        let result = run_continuous(&device, &kernels, &config).unwrap();
        assert_eq!(result.total_ticks, 600);
        assert!(result.plasticity_cycles >= 3,
            "should have at least 3 plasticity cycles, got {}", result.plasticity_cycles);
    }
}
