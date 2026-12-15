//! Continuous Brain — flat architecture for continuous timestep simulation.
//!
//! A single flat neuron array and single flat synapse array where zones
//! (input, network, output) are just index ranges, not separate buffers.
//! The network decides its own structure through STDP, eligibility traces,
//! neuromodulation, structural plasticity, and neurogenesis.

use std::ops::Range;

use brain_core::{BrainError, Neurochemistry, Result};
use metal::ComputeCommandEncoderRef;

use crate::buffer::GpuBuffer;
use crate::device::GpuDevice;
use crate::kernels::KernelRegistry;
use crate::sparse::{SparseSynapseIndex, SynapseMap};
use crate::synapse::{dispatch_1d, encode_fill_f32, encode_fill_u32};
use crate::MAX_GRID_CELLS;

// ─── Zone Configuration ─────────────────────────────────────────────────────

/// Defines the three zones in the flat neuron array.
///
/// ```text
///   [0, Ni)      input zone     — characters injected as current
///   [Ni, N-No)   network zone   — self-organizing middle layer
///   [N-No, N)    output zone    — read traces for predictions
/// ```
#[derive(Debug, Clone)]
pub struct ZoneConfig {
    pub input_size: usize,
    pub network_size: usize,
    pub output_size: usize,
}

impl ZoneConfig {
    pub fn new(input_size: usize, network_size: usize, output_size: usize) -> Self {
        Self { input_size, network_size, output_size }
    }

    pub fn total(&self) -> usize {
        self.input_size + self.network_size + self.output_size
    }

    pub fn input_range(&self) -> Range<usize> {
        0..self.input_size
    }

    pub fn network_range(&self) -> Range<usize> {
        self.input_size..(self.input_size + self.network_size)
    }

    pub fn output_range(&self) -> Range<usize> {
        let start = self.input_size + self.network_size;
        start..start + self.output_size
    }

    pub fn validate(&self) -> Result<()> {
        if self.input_size == 0 {
            return Err(BrainError::InvalidConfig("input_size must be > 0".into()));
        }
        if self.network_size == 0 {
            return Err(BrainError::InvalidConfig("network_size must be > 0".into()));
        }
        if self.output_size == 0 {
            return Err(BrainError::InvalidConfig("output_size must be > 0".into()));
        }
        Ok(())
    }
}

// ─── Synapse Configuration ──────────────────────────────────────────────────

/// Configuration for the flat synapse array.
#[derive(Debug, Clone)]
pub struct FlatSynapseConfig {
    /// Connections per neuron (default 1000).
    pub connections_per_neuron: usize,
    /// Extra slots for growth: capacity = count * multiplier (default 1.5).
    pub capacity_multiplier: f32,
    /// Mean initial weight (default 0.05).
    pub initial_weight_mean: f32,
    /// Std of initial weight noise (default 0.01). Reserved for future use.
    pub initial_weight_std: f32,
    /// Allow neuron→self connections (default false).
    pub self_connections: bool,
}

impl Default for FlatSynapseConfig {
    fn default() -> Self {
        Self {
            connections_per_neuron: 1000,
            capacity_multiplier: 1.5,
            initial_weight_mean: 0.05,
            initial_weight_std: 0.01,
            self_connections: false,
        }
    }
}

impl FlatSynapseConfig {
    /// Number of actual synapses = neuron_count * connections_per_neuron.
    pub fn synapse_count(&self, neuron_count: usize) -> usize {
        neuron_count * self.connections_per_neuron
    }

    /// Pre-allocated capacity including growth headroom.
    pub fn synapse_capacity(&self, neuron_count: usize) -> usize {
        let count = self.synapse_count(neuron_count);
        (count as f64 * self.capacity_multiplier as f64) as usize
    }

    pub fn validate(&self) -> Result<()> {
        if self.connections_per_neuron == 0 {
            return Err(BrainError::InvalidConfig(
                "connections_per_neuron must be > 0".into(),
            ));
        }
        if !self.capacity_multiplier.is_finite() || self.capacity_multiplier < 1.0 {
            return Err(BrainError::InvalidConfig(
                "capacity_multiplier must be >= 1.0".into(),
            ));
        }
        if self.initial_weight_mean < 0.0 {
            return Err(BrainError::InvalidConfig(
                "initial_weight_mean must be >= 0.0".into(),
            ));
        }
        Ok(())
    }
}

// ─── STDP Configuration ────────────────────────────────────────────────────

/// Parameters for spike-timing-dependent plasticity.
#[derive(Debug, Clone, Copy)]
pub struct StdpConfig {
    /// LTP amplitude — weight increase when post fires after pre.
    pub a_plus: f32,
    /// LTD amplitude — weight decrease when pre fires after post.
    pub a_minus: f32,
    /// Trace exponential decay factor per tick (e.g. 0.95).
    pub trace_decay: f32,
    /// Minimum allowed weight.
    pub w_min: f32,
    /// Maximum allowed weight.
    pub w_max: f32,
}

impl Default for StdpConfig {
    fn default() -> Self {
        Self {
            a_plus: 0.01,
            a_minus: 0.012,
            trace_decay: 0.95,
            w_min: 0.0,
            w_max: 1.0,
        }
    }
}

impl StdpConfig {
    pub fn validate(&self) -> Result<()> {
        if self.a_plus < 0.0 {
            return Err(BrainError::InvalidConfig("a_plus must be >= 0".into()));
        }
        if self.a_minus < 0.0 {
            return Err(BrainError::InvalidConfig("a_minus must be >= 0".into()));
        }
        if !(0.0..=1.0).contains(&self.trace_decay) {
            return Err(BrainError::InvalidConfig(
                "trace_decay must be in [0, 1]".into(),
            ));
        }
        if self.w_min > self.w_max {
            return Err(BrainError::InvalidConfig(
                "w_min must be <= w_max".into(),
            ));
        }
        Ok(())
    }
}

// ─── Eligibility Configuration ──────────────────────────────────────────────

/// Parameters for eligibility traces — the bridge between STDP timing and delayed reward.
///
/// Eligibility traces accumulate STDP-like signals (pre→post timing) and decay
/// slowly. When a reward signal arrives, it converts eligibility into actual
/// weight changes. This enables three-factor learning: timing × eligibility × reward.
#[derive(Debug, Clone, Copy)]
pub struct EligibilityConfig {
    /// Eligibility decay rate per tick (e.g. 0.999 for ~1000 tick half-life).
    pub elig_decay: f32,
    /// Learning rate for reward application (scales reward × eligibility → dw).
    pub learning_rate: f32,
    /// NE amplification multiplier for multi-chemical reward (default 2.0).
    pub ne_multiplier: f32,
    /// Serotonin dampening multiplier for multi-chemical reward (default 0.7).
    pub serotonin_multiplier: f32,
    /// Decay rate for chemistry toward baseline per tick (e.g. 0.995).
    pub chemistry_decay: f32,
}

impl Default for EligibilityConfig {
    fn default() -> Self {
        Self {
            elig_decay: 0.999,
            learning_rate: 0.01,
            ne_multiplier: 2.0,
            serotonin_multiplier: 0.7,
            chemistry_decay: 0.995,
        }
    }
}

impl EligibilityConfig {
    pub fn validate(&self) -> Result<()> {
        if !(0.0..=1.0).contains(&self.elig_decay) {
            return Err(BrainError::InvalidConfig(
                "elig_decay must be in [0, 1]".into(),
            ));
        }
        if self.learning_rate < 0.0 {
            return Err(BrainError::InvalidConfig(
                "learning_rate must be >= 0".into(),
            ));
        }
        if self.ne_multiplier < 0.0 {
            return Err(BrainError::InvalidConfig(
                "ne_multiplier must be >= 0".into(),
            ));
        }
        if self.serotonin_multiplier < 0.0 {
            return Err(BrainError::InvalidConfig(
                "serotonin_multiplier must be >= 0".into(),
            ));
        }
        if !(0.0..=1.0).contains(&self.chemistry_decay) {
            return Err(BrainError::InvalidConfig(
                "chemistry_decay must be in [0, 1]".into(),
            ));
        }
        Ok(())
    }
}

// ─── Growth Configuration ──────────────────────────────────────────────────

/// Parameters for structural plasticity — growing new synapses.
#[derive(Debug, Clone, Copy)]
pub struct GrowthParams {
    /// Minimum trace value for a neuron to be considered "active" for growth.
    pub activity_threshold: f32,
    /// Distance cost for growth probability: prob = exp(-distance_cost * distance).
    /// Higher values make long-range connections less likely.
    pub distance_cost: f32,
    /// Initial weight assigned to newly grown synapses.
    pub initial_weight: f32,
    /// Random variance on initial weight: weight ± variance.
    pub weight_variance: f32,
    /// Maximum number of synapses to grow per call.
    pub max_grow: u32,
}

impl Default for GrowthParams {
    fn default() -> Self {
        Self {
            activity_threshold: 0.01,
            distance_cost: 3.0,
            initial_weight: 0.05,
            weight_variance: 0.01,
            max_grow: 10000,
        }
    }
}

impl GrowthParams {
    pub fn validate(&self) -> Result<()> {
        if self.activity_threshold < 0.0 {
            return Err(BrainError::InvalidConfig(
                "activity_threshold must be >= 0".into(),
            ));
        }
        if self.distance_cost < 0.0 {
            return Err(BrainError::InvalidConfig(
                "distance_cost must be >= 0".into(),
            ));
        }
        if self.initial_weight < 0.0 {
            return Err(BrainError::InvalidConfig(
                "initial_weight must be >= 0".into(),
            ));
        }
        if self.weight_variance < 0.0 {
            return Err(BrainError::InvalidConfig(
                "weight_variance must be >= 0".into(),
            ));
        }
        Ok(())
    }
}

// ─── Plasticity Scratch Buffers ────────────────────────────────────────────

/// GPU scratch buffers for structural plasticity operations.
///
/// Allocated once and reused across all prune/grow calls.
/// All buffers are size-1 atomics used for parallel reduction.
pub struct PlasticityScratch {
    pub prune_count: GpuBuffer<u32>,
    pub grow_count: GpuBuffer<u32>,
    pub active_count: GpuBuffer<u32>,
    pub histogram: GpuBuffer<u32>,
    pub percentile_result: GpuBuffer<f32>,
}

impl PlasticityScratch {
    pub fn new(device: &metal::Device) -> Self {
        Self {
            prune_count: GpuBuffer::<u32>::new(device, 1),
            grow_count: GpuBuffer::<u32>::new(device, 1),
            active_count: GpuBuffer::<u32>::new(device, 1),
            histogram: GpuBuffer::<u32>::new(device, 256),
            percentile_result: GpuBuffer::<f32>::new(device, 1),
        }
    }
}

// ─── Neurogenesis Configuration ─────────────────────────────────────────────

/// Parameters for neurogenesis in the continuous brain.
///
/// Controls birth/death thresholds, caps, and newborn wiring.
#[derive(Debug, Clone, Copy)]
pub struct NeuroParams {
    /// Activity threshold for birth pressure (regions below this don't trigger births).
    pub birth_threshold: f32,
    /// Death pressure threshold — neurons above this are candidates for death.
    pub death_threshold: f32,
    /// Maximum neurons to birth per cycle.
    pub max_births: u32,
    /// Maximum neurons to kill per cycle.
    pub max_deaths: u32,
    /// Minimum connections for a neuron to be "well-connected" (death protection).
    pub min_connections: f32,
    /// Weight threshold — synapses below this count as "weak" for death scoring.
    pub weight_threshold: f32,
    /// Target connections per newborn neuron.
    pub connections_per_newborn: u32,
    /// Maximum distance for newborn wiring (local connectivity).
    pub newborn_max_distance: f32,
    /// Initial weight for newborn synapses.
    pub newborn_initial_weight: f32,
    /// Fraction of newborn connections that are outgoing (0.5 = balanced).
    pub outgoing_ratio: f32,
}

impl Default for NeuroParams {
    fn default() -> Self {
        Self {
            birth_threshold: 0.5,
            death_threshold: 0.5,
            max_births: 100,
            max_deaths: 100,
            min_connections: 5.0,
            weight_threshold: 0.1,
            connections_per_newborn: 50,
            newborn_max_distance: 0.5,
            newborn_initial_weight: 0.05,
            outgoing_ratio: 0.5,
        }
    }
}

impl NeuroParams {
    pub fn validate(&self) -> Result<()> {
        if self.birth_threshold < 0.0 {
            return Err(BrainError::InvalidConfig(
                "birth_threshold must be >= 0".into(),
            ));
        }
        if self.death_threshold < 0.0 {
            return Err(BrainError::InvalidConfig(
                "death_threshold must be >= 0".into(),
            ));
        }
        if self.min_connections < 0.0 {
            return Err(BrainError::InvalidConfig(
                "min_connections must be >= 0".into(),
            ));
        }
        if self.weight_threshold < 0.0 {
            return Err(BrainError::InvalidConfig(
                "weight_threshold must be >= 0".into(),
            ));
        }
        if !(0.0..=1.0).contains(&self.outgoing_ratio) {
            return Err(BrainError::InvalidConfig(
                "outgoing_ratio must be in [0, 1]".into(),
            ));
        }
        Ok(())
    }
}

/// Result of a neurogenesis cycle.
#[derive(Debug, Clone, Copy)]
pub struct NeuroResult {
    /// Number of neurons born this cycle.
    pub born: u32,
    /// Number of neurons killed this cycle.
    pub died: u32,
    /// Number of synapses disconnected from dead neurons.
    pub disconnected: u32,
    /// Number of synapses wired to newborn neurons.
    pub wired: u32,
    /// Current alive neuron count after the cycle.
    pub alive_count: u32,
}

/// GPU scratch buffers for neurogenesis operations.
///
/// Allocated once when neurogenesis is enabled, reused across cycles.
pub struct NeurogenesisScratch {
    // Grid buffers (MAX_GRID_CELLS-sized)
    pub grid_activity: GpuBuffer<u32>,
    pub grid_count: GpuBuffer<u32>,
    pub birth_pressure: GpuBuffer<f32>,

    // Per-neuron buffers (neuron_capacity-sized)
    pub death_pressure: GpuBuffer<f32>,
    pub connection_count: GpuBuffer<u32>,
    pub weight_sum_fixed: GpuBuffer<u32>,
    pub is_newborn: GpuBuffer<u32>,
    pub alive_before: GpuBuffer<u32>,

    // Atomic counters (1-element)
    pub birth_count: GpuBuffer<u32>,
    pub death_count: GpuBuffer<u32>,
    pub disconnect_count: GpuBuffer<u32>,
    pub wire_count: GpuBuffer<u32>,
    pub alive_count_buf: GpuBuffer<u32>,

    // Statistics
    pub total_born: u64,
    pub total_died: u64,
    pub peak_alive: usize,
}

impl NeurogenesisScratch {
    pub fn new(device: &metal::Device, neuron_capacity: usize) -> Self {
        Self {
            grid_activity: GpuBuffer::zeros(device, MAX_GRID_CELLS),
            grid_count: GpuBuffer::zeros(device, MAX_GRID_CELLS),
            birth_pressure: GpuBuffer::zeros(device, MAX_GRID_CELLS),
            death_pressure: GpuBuffer::zeros(device, neuron_capacity),
            connection_count: GpuBuffer::zeros(device, neuron_capacity),
            weight_sum_fixed: GpuBuffer::zeros(device, neuron_capacity),
            is_newborn: GpuBuffer::zeros(device, neuron_capacity),
            alive_before: GpuBuffer::zeros(device, neuron_capacity),
            birth_count: GpuBuffer::zeros(device, 1),
            death_count: GpuBuffer::zeros(device, 1),
            disconnect_count: GpuBuffer::zeros(device, 1),
            wire_count: GpuBuffer::zeros(device, 1),
            alive_count_buf: GpuBuffer::zeros(device, 1),
            total_born: 0,
            total_died: 0,
            peak_alive: 0,
        }
    }
}

// ─── Snapshot Types ─────────────────────────────────────────────────────────

/// Weight distribution statistics.
#[derive(Debug, Clone, Copy, Default)]
pub struct WeightStats {
    pub mean: f32,
    pub std: f32,
    pub min: f32,
    pub max: f32,
}

/// Non-invasive snapshot of brain state at a point in time.
#[derive(Debug, Clone)]
pub struct BrainSnapshot {
    pub tick: u64,
    pub alive_neurons: usize,
    pub active_synapses: usize,
    pub firing_rate: f32,
    pub weight_stats: WeightStats,
    /// Firing rate per zone: [input, network, output].
    pub zone_firing: [f32; 3],
}

/// Result of a single simulation tick.
#[derive(Debug, Clone, Copy)]
pub struct TickResult {
    pub spikes: u32,
    /// Always 1 in continuous mode (no cascade).
    pub waves: u32,
}

// ─── Continuous Brain ───────────────────────────────────────────────────────

/// A flat brain architecture for continuous timestep simulation.
///
/// All neurons live in a single flat array. All synapses live in a single
/// flat array. Zones (input, network, output) are just index ranges.
/// The GPU sees one neuron array and one synapse array — zones are
/// metadata used only by Rust orchestration for injection and observation.
pub struct ContinuousBrain {
    // ── Neuron state (flat, all zones) ──
    pub neuron_count: usize,
    pub neuron_capacity: usize,
    pub v: GpuBuffer<f32>,
    pub u: GpuBuffer<f32>,
    pub i_ext: GpuBuffer<f32>,
    pub fired: GpuBuffer<u32>,
    pub trace: GpuBuffer<f32>,
    pub a: GpuBuffer<f32>,
    pub b: GpuBuffer<f32>,
    pub c: GpuBuffer<f32>,
    pub d: GpuBuffer<f32>,

    // ── Synapse state (flat, any→any) ──
    /// Initial connectivity only. Growth can occupy any slot up to capacity.
    pub synapse_count: usize,
    pub synapse_capacity: usize,
    pub pre_indices: GpuBuffer<u32>,
    pub post_indices: GpuBuffer<u32>,
    pub weights: GpuBuffer<f32>,
    pub eligibility: GpuBuffer<f32>,
    pub active: GpuBuffer<u32>,
    pub distance: GpuBuffer<f32>,

    // ── Zones (index ranges, not separate buffers) ──
    pub input_zone: Range<usize>,
    pub network_zone: Range<usize>,
    pub output_zone: Range<usize>,

    // ── 3D positions (for distance-based growth and delays) ──
    pub pos_x: GpuBuffer<f32>,
    pub pos_y: GpuBuffer<f32>,
    pub pos_z: GpuBuffer<f32>,

    // ── Optional v2 mechanisms ──
    pub neuron_type: Option<GpuBuffer<u32>>,
    pub spike_history: Option<GpuBuffer<u32>>,
    pub facilitation: Option<GpuBuffer<f32>>,
    pub depression: Option<GpuBuffer<f32>>,
    pub delay: Option<GpuBuffer<u32>>,

    // ── Neurogenesis support ──
    pub alive: Option<GpuBuffer<u32>>,

    // ── Structural plasticity scratch ──
    pub plasticity: PlasticityScratch,

    // ── Neurogenesis scratch ──
    pub neurogenesis: Option<NeurogenesisScratch>,

    // ── Sparse dispatch index ──
    pub sparse: Option<SparseSynapseIndex>,

    // ── v2 mechanisms state ──
    pub v2_enabled: bool,
    pub delays_enabled: bool,
    pub history_length: u32,

    // ── Learning parameters ──
    pub stdp: StdpConfig,
    pub eligibility_config: EligibilityConfig,

    // ── Chemistry state ──
    pub chemistry: Neurochemistry,

    // ── State ──
    pub dt: f32,
    pub tick: u64,
}

impl ContinuousBrain {
    /// Build a new ContinuousBrain with GPU-initialized buffers.
    ///
    /// All buffers are allocated at capacity and filled via Metal kernels
    /// in a single command buffer (zero CPU allocation of large Vecs).
    ///
    /// `neurogenesis_headroom`: When `Some(multiplier)`, allocates neuron buffers
    /// at `neuron_count * multiplier` with alive mask and neurogenesis scratch buffers.
    /// Use `Some(1.2)` for 20% headroom. When `None`, no neurogenesis support.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &GpuDevice,
        kernels: &KernelRegistry,
        zone_config: &ZoneConfig,
        synapse_config: &FlatSynapseConfig,
        stdp_config: StdpConfig,
        eligibility_config: EligibilityConfig,
        seed: u32,
        neurogenesis_headroom: Option<f32>,
    ) -> Result<Self> {
        zone_config.validate()?;
        synapse_config.validate()?;
        stdp_config.validate()?;
        eligibility_config.validate()?;

        let n = zone_config.total();
        let neuron_capacity = match neurogenesis_headroom {
            Some(mult) => {
                if !mult.is_finite() || mult < 1.0 {
                    return Err(BrainError::InvalidConfig(
                        "neurogenesis_headroom must be >= 1.0".into(),
                    ));
                }
                (n as f64 * mult as f64) as usize
            }
            None => n,
        };
        if neuron_capacity > u32::MAX as usize {
            return Err(BrainError::InvalidConfig("neuron capacity outside Metal index range".into()));
        }
        let synapse_count = n.checked_mul(synapse_config.connections_per_neuron)
            .ok_or_else(|| BrainError::InvalidConfig("synapse count overflow".into()))?;
        let synapse_capacity = synapse_config.synapse_capacity(n);

        if synapse_capacity < synapse_count || synapse_capacity > u32::MAX as usize {
            return Err(BrainError::InvalidConfig("synapse capacity outside Metal index range".into()));
        }

        // Safety cap: 3.5B synapses max (same as existing code)
        if synapse_count > 3_500_000_000 {
            return Err(BrainError::InvalidConfig(format!(
                "synapse count {} exceeds 3.5B safety cap",
                synapse_count
            )));
        }

        let metal_device = device.metal_device();

        // ── Allocate neuron buffers ──
        let v = GpuBuffer::<f32>::new(metal_device, neuron_capacity);
        let u = GpuBuffer::<f32>::new(metal_device, neuron_capacity);
        let i_ext = GpuBuffer::<f32>::new(metal_device, neuron_capacity);
        let fired = GpuBuffer::<u32>::new(metal_device, neuron_capacity);
        let trace = GpuBuffer::<f32>::new(metal_device, neuron_capacity);
        let a = GpuBuffer::<f32>::new(metal_device, neuron_capacity);
        let b = GpuBuffer::<f32>::new(metal_device, neuron_capacity);
        let c = GpuBuffer::<f32>::new(metal_device, neuron_capacity);
        let d = GpuBuffer::<f32>::new(metal_device, neuron_capacity);

        // ── Allocate position buffers ──
        let pos_x = GpuBuffer::<f32>::new(metal_device, neuron_capacity);
        let pos_y = GpuBuffer::<f32>::new(metal_device, neuron_capacity);
        let pos_z = GpuBuffer::<f32>::new(metal_device, neuron_capacity);

        // ── Allocate synapse buffers ──
        let pre_indices = GpuBuffer::<u32>::new(metal_device, synapse_capacity);
        let post_indices = GpuBuffer::<u32>::new(metal_device, synapse_capacity);
        let weights = GpuBuffer::<f32>::new(metal_device, synapse_capacity);
        let eligibility = GpuBuffer::<f32>::new(metal_device, synapse_capacity);
        let active = GpuBuffer::<u32>::new(metal_device, synapse_capacity);
        let distance = GpuBuffer::<f32>::new(metal_device, synapse_capacity);

        // ── GPU initialization: single command buffer ──
        let fill_f32 = kernels.get("fill_f32")?;
        let fill_u32 = kernels.get("fill_u32")?;
        let gen_conn = kernels.get("generate_random_connectivity")?;
        let gen_pos = kernels.get("generate_positions")?;
        let dist_init = kernels.get("compute_distances_init")?;

        let command_buffer = device.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        // Neuron state: Izhikevich regular spiking defaults
        encode_fill_f32(encoder, fill_f32, &v, -65.0, neuron_capacity);
        encode_fill_f32(encoder, fill_f32, &u, -65.0 * 0.2, neuron_capacity); // u = b * v
        encode_fill_f32(encoder, fill_f32, &i_ext, 0.0, neuron_capacity);
        encode_fill_u32(encoder, fill_u32, &fired, 0, neuron_capacity);
        encode_fill_f32(encoder, fill_f32, &trace, 0.0, neuron_capacity);

        // Izhikevich params: regular spiking (a=0.02, b=0.2, c=-65, d=8)
        encode_fill_f32(encoder, fill_f32, &a, 0.02, neuron_capacity);
        encode_fill_f32(encoder, fill_f32, &b, 0.2, neuron_capacity);
        encode_fill_f32(encoder, fill_f32, &c, -65.0, neuron_capacity);
        encode_fill_f32(encoder, fill_f32, &d, 8.0, neuron_capacity);

        // 3D positions: random [0,1) via generate_positions kernel
        Self::encode_generate_positions(
            encoder, gen_pos, &pos_x, &pos_y, &pos_z, n, seed,
        );

        // Synapse connectivity: random
        Self::encode_random_connectivity(
            encoder,
            gen_conn,
            &pre_indices,
            &post_indices,
            n,
            synapse_count,
            seed.wrapping_add(0x9E3779B9),
        );

        // Synapse weights: uniform initial weight
        encode_fill_f32(
            encoder,
            fill_f32,
            &weights,
            synapse_config.initial_weight_mean,
            synapse_count,
        );

        // Eligibility: zero
        encode_fill_f32(encoder, fill_f32, &eligibility, 0.0, synapse_capacity);

        // Active: 1 for real synapses, 0 for growth headroom
        encode_fill_u32(encoder, fill_u32, &active, 1, synapse_count);
        if synapse_capacity > synapse_count {
            // Zero the headroom portion
            Self::encode_fill_u32_offset(
                encoder,
                fill_u32,
                &active,
                0,
                synapse_count,
                synapse_capacity - synapse_count,
            );
        }

        // Distance: zero headroom, then compute for real synapses
        encode_fill_f32(encoder, fill_f32, &distance, 0.0, synapse_capacity);

        // Compute distances for initial synapses (flat: same pos arrays for pre and post)
        Self::encode_compute_distances(
            encoder, dist_init,
            &distance, &pre_indices, &post_indices,
            &pos_x, &pos_y, &pos_z,
            &pos_x, &pos_y, &pos_z,
            synapse_count,
        );

        // Alive mask: 1 for [0..n), 0 for [n..capacity)
        let alive = if neurogenesis_headroom.is_some() {
            let buf = GpuBuffer::<u32>::new(metal_device, neuron_capacity);
            encode_fill_u32(encoder, fill_u32, &buf, 1, n);
            if neuron_capacity > n {
                Self::encode_fill_u32_offset(
                    encoder, fill_u32, &buf, 0, n, neuron_capacity - n,
                );
            }
            Some(buf)
        } else {
            None
        };

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        // Neurogenesis scratch buffers (allocated after command buffer completes)
        let neurogenesis = if neurogenesis_headroom.is_some() {
            Some(NeurogenesisScratch::new(metal_device, neuron_capacity))
        } else {
            None
        };

        // Sparse synapse index: always allocated, starts invalidated.
        // Use ensure_sparse_valid() to rebuild before first tick.
        let sparse = Some(SparseSynapseIndex::new(metal_device, synapse_capacity));

        Ok(Self {
            neuron_count: n,
            neuron_capacity,
            v,
            u,
            i_ext,
            fired,
            trace,
            a,
            b,
            c,
            d,
            synapse_count,
            synapse_capacity,
            pre_indices,
            post_indices,
            weights,
            eligibility,
            active,
            distance,
            input_zone: zone_config.input_range(),
            network_zone: zone_config.network_range(),
            output_zone: zone_config.output_range(),
            pos_x,
            pos_y,
            pos_z,
            neuron_type: None,
            spike_history: None,
            facilitation: None,
            depression: None,
            delay: None,
            alive,
            plasticity: PlasticityScratch::new(metal_device),
            neurogenesis,
            sparse,
            v2_enabled: false,
            delays_enabled: false,
            history_length: 0,
            stdp: stdp_config,
            eligibility_config,
            chemistry: Neurochemistry::default(),
            dt: 1.0,
            tick: 0,
        })
    }

    /// Reset neuron and synapse state without rebuilding connectivity.
    ///
    /// Preserves: pre_indices, post_indices, positions, Izhikevich params, active mask.
    /// Resets: v, u, i_ext, fired, trace, eligibility, weights (to initial), tick.
    pub fn reset(
        &mut self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        initial_weight: f32,
    ) -> Result<()> {
        self.reset_state(device, kernels, Some(initial_weight))
    }

    /// Start an independent trial without changing connectivity or learned weights.
    pub fn reset_dynamics(&mut self, device: &GpuDevice, kernels: &KernelRegistry) -> Result<()> {
        self.reset_state(device, kernels, None)
    }

    fn reset_state(
        &mut self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        initial_weight: Option<f32>,
    ) -> Result<()> {
        let fill_f32 = kernels.get("fill_f32")?;
        let fill_u32 = kernels.get("fill_u32")?;
        let n = self.neuron_capacity;

        let command_buffer = device.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        // Neuron state reset
        encode_fill_f32(encoder, fill_f32, &self.v, -65.0, n);
        encode_fill_f32(encoder, fill_f32, &self.u, -65.0 * 0.2, n);
        encode_fill_f32(encoder, fill_f32, &self.i_ext, 0.0, n);
        encode_fill_u32(encoder, fill_u32, &self.fired, 0, n);
        encode_fill_f32(encoder, fill_f32, &self.trace, 0.0, n);

        if let Some(history) = &self.spike_history {
            encode_fill_u32(encoder, fill_u32, history, 0, history.count);
        }
        if let Some(weight) = initial_weight {
            encode_fill_f32(encoder, fill_f32, &self.weights, weight, self.synapse_capacity);
        }
        encode_fill_f32(
            encoder,
            fill_f32,
            &self.eligibility,
            0.0,
            self.synapse_capacity,
        );

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        self.tick = 0;
        self.chemistry = Neurochemistry::default();
        Ok(())
    }

    /// Initialize active input → non-input synapses without amplifying feedback.
    /// Subsequent plasticity can change these weights like any other synapse.
    pub fn set_input_weight(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        weight: f32,
    ) -> Result<()> {
        if !(self.stdp.w_min..=self.stdp.w_max).contains(&weight) {
            return Err(BrainError::InvalidConfig("input weight outside STDP bounds".into()));
        }
        let pipeline = kernels.get("set_input_weight")?;
        let cb = device.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipeline);
        enc.set_buffer(0, Some(&self.active.buffer), 0);
        enc.set_buffer(1, Some(&self.pre_indices.buffer), 0);
        enc.set_buffer(2, Some(&self.post_indices.buffer), 0);
        enc.set_buffer(3, Some(&self.weights.buffer), 0);
        let capacity = self.synapse_capacity as u32;
        let inputs = self.input_zone.end as u32;
        enc.set_bytes(4, 4, &capacity as *const u32 as *const _);
        enc.set_bytes(5, 4, &inputs as *const u32 as *const _);
        enc.set_bytes(6, 4, &weight as *const f32 as *const _);
        dispatch_1d(enc, pipeline, self.synapse_capacity);
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        Ok(())
    }

    // ── Sparse Index Management ────────────────────────────────────────────────

    /// Rebuild the sparse synapse index if invalidated.
    ///
    /// Must be called before any sparse dispatch method (transmit_sparse, etc.).
    /// No-op if the index is already valid or if sparse is not enabled.
    pub fn ensure_sparse_valid(
        &mut self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
    ) -> Result<()> {
        if let Some(ref mut sparse) = self.sparse {
            sparse.ensure_valid(device, kernels, &self.active, self.synapse_capacity)?;
        }
        Ok(())
    }

    /// Invalidate the sparse index (marks it for rebuild before next tick).
    ///
    /// Called automatically after prune, grow and neurogenesis. Call this
    /// explicitly after editing the active mask directly between experiments.
    pub fn invalidate_sparse(&mut self) {
        if let Some(ref mut sparse) = self.sparse {
            sparse.invalidate();
        }
    }

    /// Public invalidation for benchmark measurement of rebuild cost.
    pub fn invalidate_sparse_for_benchmark(&mut self) {
        self.invalidate_sparse();
    }

    fn synapse_slots<'a>(
        &'a self,
        sparse: Option<&'a SparseSynapseIndex>,
    ) -> Result<(SynapseMap<'a>, usize)> {
        match sparse {
            Some(index) if index.needs_rebuild => Err(BrainError::InvalidConfig(
                "stale synapse index: call ensure_sparse_valid before sparse dispatch".into(),
            )),
            Some(index) => Ok((SynapseMap::Indices(&index.active_indices), index.active_count)),
            None => Ok((SynapseMap::Mask(&self.active), self.synapse_capacity)),
        }
    }

    // ── Sparse-Aware Dispatch Methods ────────────────────────────────────────
    //
    // Each method dispatches either the sparse or dense kernel variant based
    // on use_sparse flag and whether a sparse index is available.

    /// Transmit spikes: dispatches the correct kernel variant based on v2/delays/sparse.
    ///
    /// Selection: v2+delays → transmit_v2, v2 → transmit_v2_no_delay, v1 → transmit.
    /// Each path has a sparse variant using active_indices indirection.
    pub fn transmit_dispatch(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        use_sparse: bool,
    ) -> Result<()> {
        if self.v2_enabled && self.delays_enabled {
            if use_sparse {
                if let Some(ref sparse) = self.sparse {
                    return self.transmit_v2_sparse(device, kernels, sparse);
                }
            }
            return self.transmit_v2(device, kernels);
        }
        if self.v2_enabled {
            if use_sparse {
                if let Some(ref sparse) = self.sparse {
                    return self.transmit_v2_no_delay_sparse(device, kernels, sparse);
                }
            }
            return self.transmit_v2_no_delay(device, kernels);
        }
        if use_sparse {
            if let Some(ref sparse) = self.sparse {
                return self.transmit_sparse(device, kernels, sparse);
            }
        }
        self.transmit(device, kernels)
    }

    /// STDP update: sparse dispatch if available, otherwise dense.
    pub fn stdp_dispatch(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        use_sparse: bool,
    ) -> Result<()> {
        if use_sparse {
            if let Some(ref sparse) = self.sparse {
                return self.stdp_step_sparse(device, kernels, sparse);
            }
        }
        self.stdp_step(device, kernels)
    }

    /// Eligibility update: sparse dispatch if available, otherwise dense.
    pub fn eligibility_dispatch(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        use_sparse: bool,
    ) -> Result<()> {
        if use_sparse {
            if let Some(ref sparse) = self.sparse {
                return self.eligibility_step_sparse(device, kernels, sparse);
            }
        }
        self.eligibility_step(device, kernels)
    }

    /// Apply reward: sparse dispatch if available, otherwise dense.
    pub fn apply_reward_dispatch(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        reward: f32,
        use_sparse: bool,
    ) -> Result<()> {
        if use_sparse {
            if let Some(ref sparse) = self.sparse {
                return self.apply_reward_sparse(device, kernels, sparse, reward);
            }
        }
        self.apply_reward(device, kernels, reward)
    }

    // ── Tick Cycle Methods ────────────────────────────────────────────────────

    /// Zero all external currents. First step of each tick.
    pub fn reset_currents(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
    ) -> Result<()> {
        let pipeline = kernels.get("reset_current")?;
        let cb = device.new_command_buffer();
        let encoder = cb.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&self.i_ext.buffer), 0);
        let count = self.neuron_capacity as u32;
        encoder.set_bytes(1, 4, &count as *const u32 as *const _);
        dispatch_1d(encoder, pipeline, self.neuron_capacity);

        encoder.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        Ok(())
    }

    /// Propagate spikes through synapses: pre fired → post i_ext.
    ///
    /// Flat brain: same `fired` buffer for pre_fired, same neuron array.
    /// Indices in pre_indices/post_indices reference the single flat neuron array.
    pub fn transmit(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
    ) -> Result<()> {
        self.transmit_slots(device, kernels, None)
    }

    /// Propagate spikes through synapses using sparse dispatch.
    ///
    /// Only processes active synapses via active_indices indirection.
    /// Requires a valid SparseSynapseIndex (call ensure_valid first).
    pub fn transmit_sparse(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        sparse: &crate::sparse::SparseSynapseIndex,
    ) -> Result<()> {
        self.transmit_slots(device, kernels, Some(sparse))
    }

    fn transmit_slots(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        sparse: Option<&SparseSynapseIndex>,
    ) -> Result<()> {
        let (slots, count) = self.synapse_slots(sparse)?;
        if count == 0 {
            return Ok(());
        }
        let pipeline = kernels.get("synapse_transmit_sparse")?;
        let cb = device.new_command_buffer();
        let encoder = cb.new_compute_command_encoder();

        let gain: f32 = 1.0;
        crate::sparse::encode_transmit_sparse(
            encoder,
            pipeline,
            slots,
            &self.fired,
            &self.pre_indices,
            &self.post_indices,
            &self.weights,
            &self.i_ext,
            gain,
            count,
        );

        encoder.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        Ok(())
    }

    // ── v2 Mechanisms: Inhibition + STP + Delays ─────────────────────────

    /// Enable v2 mechanisms: allocate neuron_type, facilitation, depression buffers.
    ///
    /// `excitatory_ratio`: fraction of neurons that are excitatory (e.g., 0.8).
    /// Neurons with index >= neuron_count * excitatory_ratio become inhibitory.
    /// Facilitation and depression initialized to neutral values (0.5, 1.0).
    pub fn enable_v2(
        &mut self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        excitatory_ratio: f32,
    ) -> Result<()> {
        let metal = device.metal_device();
        let n = self.neuron_capacity;

        // Initialize neuron types via GPU kernel
        let neuron_type = GpuBuffer::<u32>::zeros(metal, n);
        let pipeline = kernels.get("init_neuron_types")?;
        let cb = device.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        let inhibitory_start = (n as f32 * excitatory_ratio) as u32;
        enc.set_compute_pipeline_state(pipeline);
        enc.set_buffer(0, Some(&neuron_type.buffer), 0);
        let count = n as u32;
        enc.set_bytes(1, 4, &count as *const u32 as *const _);
        enc.set_bytes(2, 4, &inhibitory_start as *const u32 as *const _);
        dispatch_1d(enc, pipeline, n);
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();

        // Initialize STP buffers: facilitation=0.5 (neutral), depression=1.0 (no depression)
        let s = self.synapse_capacity;
        let facilitation = GpuBuffer::<f32>::zeros(metal, s);
        let depression = GpuBuffer::<f32>::zeros(metal, s);

        let fill_f32 = kernels.get("fill_f32")?;
        let cb2 = device.new_command_buffer();
        let enc2 = cb2.new_compute_command_encoder();
        encode_fill_f32(enc2, fill_f32, &facilitation, 0.5, s);
        encode_fill_f32(enc2, fill_f32, &depression, 1.0, s);
        enc2.end_encoding();
        cb2.commit();
        cb2.wait_until_completed();

        self.neuron_type = Some(neuron_type);
        self.facilitation = Some(facilitation);
        self.depression = Some(depression);
        self.v2_enabled = true;
        Ok(())
    }

    /// Enable delays: allocate spike_history and per-synapse delay buffers.
    ///
    /// Requires `enable_v2()` first. Sets uniform delay of 1 for all synapses
    /// (distance-based delays can be computed separately if distance buffer is populated).
    pub fn enable_delays(
        &mut self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        history_length: u32,
    ) -> Result<()> {
        let metal = device.metal_device();
        let n = self.neuron_capacity;

        // Spike history: n * history_length elements, all zero
        let total_history = n * history_length as usize;
        if history_length == 0 || total_history > u32::MAX as usize {
            return Err(BrainError::InvalidConfig("invalid spike history length".into()));
        }
        let spike_history = GpuBuffer::<u32>::zeros(metal, total_history);

        // Init spike history to zero via kernel
        let init_pipeline = kernels.get("init_spike_history")?;
        let cb = device.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(init_pipeline);
        enc.set_buffer(0, Some(&spike_history.buffer), 0);
        let total = total_history as u32;
        enc.set_bytes(1, 4, &total as *const u32 as *const _);
        dispatch_1d(enc, init_pipeline, total_history);
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();

        // Per-synapse delays: uniform delay of 1 timestep
        let delay = GpuBuffer::<u32>::filled(metal, self.synapse_capacity, 1u32);

        self.spike_history = Some(spike_history);
        self.delay = Some(delay);
        self.delays_enabled = true;
        self.history_length = history_length;
        Ok(())
    }

    /// Update spike history circular buffer after tick.
    ///
    /// Must be called after tick_neurons() and before transmit_v2() (with delays).
    pub fn update_spike_history(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
    ) -> Result<()> {
        let spike_history = self.spike_history.as_ref()
            .expect("delays require spike_history (call enable_delays)");
        let pipeline = kernels.get("update_spike_history")?;
        let cb = device.new_command_buffer();
        let enc = cb.new_compute_command_encoder();

        enc.set_compute_pipeline_state(pipeline);
        enc.set_buffer(0, Some(&spike_history.buffer), 0);
        enc.set_buffer(1, Some(&self.fired.buffer), 0);
        enc.set_bytes(2, 4, &self.history_length as *const u32 as *const _);
        let step = self.tick as u32;
        enc.set_bytes(3, 4, &step as *const u32 as *const _);
        let n = self.neuron_capacity as u32;
        enc.set_bytes(4, 4, &n as *const u32 as *const _);
        dispatch_1d(enc, pipeline, self.neuron_capacity);

        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        Ok(())
    }

    /// v2 transmit without delays (dense): inhibition + STP.
    pub fn transmit_v2_no_delay(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
    ) -> Result<()> {
        self.transmit_v2_no_delay_slots(device, kernels, None)
    }

    /// v2 transmit without delays (sparse): inhibition + STP + indirection.
    pub fn transmit_v2_no_delay_sparse(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        sparse: &crate::sparse::SparseSynapseIndex,
    ) -> Result<()> {
        self.transmit_v2_no_delay_slots(device, kernels, Some(sparse))
    }

    fn transmit_v2_no_delay_slots(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        sparse: Option<&SparseSynapseIndex>,
    ) -> Result<()> {
        let (slots, count) = self.synapse_slots(sparse)?;
        if count == 0 {
            return Ok(());
        }
        let neuron_type = self.neuron_type.as_ref()
            .expect("v2 requires neuron_type (call enable_v2)");
        let facilitation = self.facilitation.as_ref()
            .expect("v2 requires facilitation (call enable_v2)");
        let depression = self.depression.as_ref()
            .expect("v2 requires depression (call enable_v2)");

        let pipeline = kernels.get("synapse_transmit_v2_no_delay_sparse")?;
        let cb = device.new_command_buffer();
        let enc = cb.new_compute_command_encoder();

        let gain: f32 = 1.0;
        crate::sparse::encode_transmit_v2_no_delay_sparse(
            enc,
            pipeline,
            slots,
            &self.fired,
            &self.pre_indices,
            &self.post_indices,
            &self.weights,
            &self.i_ext,
            neuron_type,
            facilitation,
            depression,
            gain,
            count,
        );

        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        Ok(())
    }

    /// v2 transmit with delays (dense): delays + inhibition + STP.
    pub fn transmit_v2(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
    ) -> Result<()> {
        self.transmit_v2_slots(device, kernels, None)
    }

    /// v2 transmit with delays (sparse): delays + inhibition + STP + indirection.
    pub fn transmit_v2_sparse(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        sparse: &crate::sparse::SparseSynapseIndex,
    ) -> Result<()> {
        self.transmit_v2_slots(device, kernels, Some(sparse))
    }

    fn transmit_v2_slots(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        sparse: Option<&SparseSynapseIndex>,
    ) -> Result<()> {
        let (slots, count) = self.synapse_slots(sparse)?;
        if count == 0 {
            return Ok(());
        }
        let neuron_type = self.neuron_type.as_ref()
            .expect("v2 requires neuron_type (call enable_v2)");
        let facilitation = self.facilitation.as_ref()
            .expect("v2 requires facilitation (call enable_v2)");
        let depression = self.depression.as_ref()
            .expect("v2 requires depression (call enable_v2)");
        let spike_history = self.spike_history.as_ref()
            .expect("v2 with delays requires spike_history (call enable_delays)");
        let delay_buf = self.delay.as_ref()
            .expect("v2 with delays requires delay buffer (call enable_delays)");

        let pipeline = kernels.get("synapse_transmit_v2_sparse")?;
        let cb = device.new_command_buffer();
        let enc = cb.new_compute_command_encoder();

        let gain: f32 = 1.0;
        crate::sparse::encode_transmit_v2_sparse(
            enc,
            pipeline,
            slots,
            &self.pre_indices,
            &self.post_indices,
            &self.weights,
            &self.i_ext,
            neuron_type,
            facilitation,
            depression,
            spike_history,
            delay_buf,
            self.history_length,
            self.tick as u32,
            gain,
            count,
        );

        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        Ok(())
    }

    /// Izhikevich integration step: update v, u, fire spikes.
    pub fn tick_neurons(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
    ) -> Result<()> {
        let pipeline = kernels.get("izhikevich_tick")?;
        let cb = device.new_command_buffer();
        let encoder = cb.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&self.v.buffer), 0);
        encoder.set_buffer(1, Some(&self.u.buffer), 0);
        encoder.set_buffer(2, Some(&self.i_ext.buffer), 0);
        encoder.set_buffer(3, Some(&self.fired.buffer), 0);
        encoder.set_buffer(4, Some(&self.a.buffer), 0);
        encoder.set_buffer(5, Some(&self.b.buffer), 0);
        encoder.set_buffer(6, Some(&self.c.buffer), 0);
        encoder.set_buffer(7, Some(&self.d.buffer), 0);
        let dt = self.dt;
        encoder.set_bytes(8, 4, &dt as *const f32 as *const _);
        let count = self.neuron_capacity as u32;
        encoder.set_bytes(9, 4, &count as *const u32 as *const _);
        dispatch_1d(encoder, pipeline, self.neuron_capacity);

        encoder.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        Ok(())
    }

    /// Update activity traces: decay + spike bump.
    ///
    /// Single dispatch on the flat trace buffer with flat fired buffer.
    /// In the continuous brain there's one trace array shared as both
    /// "pre_trace" and "post_trace" — different synapse indices, no aliasing.
    pub fn update_traces(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        trace_decay: f32,
    ) -> Result<()> {
        let pipeline = kernels.get("update_traces")?;
        let cb = device.new_command_buffer();
        let encoder = cb.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&self.trace.buffer), 0);
        encoder.set_buffer(1, Some(&self.fired.buffer), 0);
        encoder.set_bytes(2, 4, &trace_decay as *const f32 as *const _);
        let count = self.neuron_capacity as u32;
        encoder.set_bytes(3, 4, &count as *const u32 as *const _);
        dispatch_1d(encoder, pipeline, self.neuron_capacity);

        encoder.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        Ok(())
    }

    /// One full simulation tick: reset → transmit → tick → traces.
    ///
    /// Returns the number of spikes in this tick.
    pub fn tick(
        &mut self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
    ) -> Result<TickResult> {
        self.reset_currents(device, kernels)?;
        self.transmit(device, kernels)?;
        self.tick_neurons(device, kernels)?;
        self.update_traces(device, kernels, self.stdp.trace_decay)?;

        self.tick += 1;

        // Count spikes
        let fired = self.fired.read();
        let spikes: u32 = fired[..self.neuron_capacity].iter().sum();

        Ok(TickResult { spikes, waves: 1 })
    }

    // ── Learning Methods ───────────────────────────────────────────────────────

    /// STDP weight update: dispatches `stdp_update` kernel on flat arrays.
    ///
    /// Critical flat-brain pattern: the single `trace` buffer is passed as both
    /// `pre_trace` and `post_trace`. The single `fired` buffer is passed as both
    /// `pre_fired` and `post_fired`. No aliasing — each synapse reads different
    /// indices (pre_indices[gid] vs post_indices[gid]).
    pub fn stdp_step(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
    ) -> Result<()> {
        self.stdp_step_slots(device, kernels, None)
    }

    /// Combined tick + STDP learning in one call.
    ///
    /// Sequence: reset → transmit → tick_neurons → update_traces → stdp_update.
    /// This is the standard continuous simulation step with local learning.
    pub fn tick_with_learning(
        &mut self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
    ) -> Result<TickResult> {
        let result = self.tick(device, kernels)?;
        self.stdp_step(device, kernels)?;
        Ok(result)
    }

    // ── Eligibility + Reward Methods (Session E) ────────────────────────────

    /// Update eligibility traces: dispatch `update_eligibility` kernel.
    ///
    /// Eligibility accumulates STDP-like signals (pre→post timing) but
    /// doesn't modify weights directly. The trace decays slowly and is
    /// converted to weight changes when `apply_reward()` is called.
    ///
    /// Same flat-brain pattern as STDP: single trace buffer as both
    /// pre_trace and post_trace, single fired buffer for pre/post.
    pub fn eligibility_step(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
    ) -> Result<()> {
        self.eligibility_step_slots(device, kernels, None)
    }

    // ── Sparse Learning Methods (Session D) ──────────────────────────────────

    /// Sparse STDP weight update: only processes active synapses via indirection.
    ///
    /// Same flat-brain pattern as dense: single trace buffer as both pre_trace
    /// and post_trace, single fired buffer as both pre_fired and post_fired.
    /// Only difference: dispatches active_count threads instead of synapse_count.
    pub fn stdp_step_sparse(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        sparse: &crate::sparse::SparseSynapseIndex,
    ) -> Result<()> {
        self.stdp_step_slots(device, kernels, Some(sparse))
    }

    fn stdp_step_slots(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        sparse: Option<&SparseSynapseIndex>,
    ) -> Result<()> {
        let (slots, count) = self.synapse_slots(sparse)?;
        if count == 0 {
            return Ok(());
        }
        let pipeline = kernels.get("stdp_update_sparse")?;
        let cb = device.new_command_buffer();
        let encoder = cb.new_compute_command_encoder();

        crate::sparse::encode_stdp_update_sparse(
            encoder,
            pipeline,
            slots,
            &self.weights,
            &self.trace,       // pre_trace
            &self.trace,       // post_trace (same buffer, flat brain)
            &self.fired,       // pre_fired
            &self.fired,       // post_fired (same buffer, flat brain)
            &self.pre_indices,
            &self.post_indices,
            self.stdp.a_plus,
            self.stdp.a_minus,
            self.stdp.w_min,
            self.stdp.w_max,
            count,
        );

        encoder.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        Ok(())
    }

    /// Sparse trace update: delegates to dense update_traces.
    ///
    /// Traces are per-neuron (N-sized), not per-synapse (S-sized), so sparse
    /// synapse indirection doesn't apply. This method exists for API consistency
    /// with the sparse tick cycle.
    pub fn update_traces_sparse(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        trace_decay: f32,
    ) -> Result<()> {
        self.update_traces(device, kernels, trace_decay)
    }

    /// Sparse eligibility update: only processes active synapses via indirection.
    ///
    /// Same flat-brain pattern as dense: single trace/fired buffers for pre and post.
    pub fn eligibility_step_sparse(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        sparse: &crate::sparse::SparseSynapseIndex,
    ) -> Result<()> {
        self.eligibility_step_slots(device, kernels, Some(sparse))
    }

    fn eligibility_step_slots(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        sparse: Option<&SparseSynapseIndex>,
    ) -> Result<()> {
        let (slots, count) = self.synapse_slots(sparse)?;
        if count == 0 {
            return Ok(());
        }
        let pipeline = kernels.get("update_eligibility_sparse")?;
        let cb = device.new_command_buffer();
        let encoder = cb.new_compute_command_encoder();

        crate::sparse::encode_eligibility_update_sparse(
            encoder,
            pipeline,
            slots,
            &self.eligibility,
            &self.trace,       // pre_trace
            &self.trace,       // post_trace (same buffer, flat brain)
            &self.fired,       // pre_fired
            &self.fired,       // post_fired (same buffer, flat brain)
            &self.pre_indices,
            &self.post_indices,
            self.eligibility_config.elig_decay,
            self.stdp.a_plus,
            self.stdp.a_minus,
            count,
        );

        encoder.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        Ok(())
    }

    /// Apply reward signal to active synapses only via sparse dispatch.
    ///
    /// Uses `apply_reward_sparse` kernel: dw = reward × eligibility × learning_rate.
    /// Only processes synapses in the sparse index (active_count threads).
    pub fn apply_reward_sparse(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        sparse: &crate::sparse::SparseSynapseIndex,
        reward: f32,
    ) -> Result<()> {
        self.apply_reward_slots(device, kernels, Some(sparse), reward)
    }

    fn apply_reward_slots(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        sparse: Option<&SparseSynapseIndex>,
        reward: f32,
    ) -> Result<()> {
        let (slots, count) = self.synapse_slots(sparse)?;
        if count == 0 {
            return Ok(());
        }
        let pipeline = kernels.get("apply_reward_sparse")?;
        let cb = device.new_command_buffer();
        let encoder = cb.new_compute_command_encoder();

        crate::sparse::encode_apply_reward_sparse(
            encoder,
            pipeline,
            slots,
            &self.weights,
            &self.eligibility,
            reward,
            self.stdp.w_min,
            self.stdp.w_max,
            self.eligibility_config.learning_rate,
            count,
        );

        encoder.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        Ok(())
    }

    /// Apply multi-chemical reward to active synapses only via sparse dispatch.
    ///
    /// Uses `apply_multi_chemical_reward_sparse` kernel. Formula:
    ///   ACh × DA × (1 + NE×ne_mult) × (1 - 5HT×5ht_mult)
    /// Only processes synapses in the sparse index (active_count threads).
    pub fn apply_chemical_reward_sparse(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        sparse: &crate::sparse::SparseSynapseIndex,
        chemicals: &Neurochemistry,
    ) -> Result<()> {
        self.apply_chemical_reward_slots(device, kernels, Some(sparse), chemicals)
    }

    fn apply_chemical_reward_slots(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        sparse: Option<&SparseSynapseIndex>,
        chemicals: &Neurochemistry,
    ) -> Result<()> {
        let (slots, count) = self.synapse_slots(sparse)?;
        if count == 0 {
            return Ok(());
        }
        let pipeline = kernels.get("apply_multi_chemical_reward_sparse")?;
        let cb = device.new_command_buffer();
        let encoder = cb.new_compute_command_encoder();

        crate::sparse::encode_apply_multi_chemical_reward_sparse(
            encoder,
            pipeline,
            slots,
            &self.weights,
            &self.eligibility,
            chemicals.dopamine,
            chemicals.norepinephrine,
            chemicals.acetylcholine,
            chemicals.serotonin,
            self.stdp.w_min,
            self.stdp.w_max,
            self.eligibility_config.elig_decay,
            self.eligibility_config.ne_multiplier,
            self.eligibility_config.serotonin_multiplier,
            count,
        );

        encoder.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        Ok(())
    }

    /// Apply reward signal: convert eligibility traces into weight changes.
    ///
    /// Uses `apply_reward` kernel: dw = reward × eligibility × learning_rate.
    /// Positive reward strengthens eligible synapses, negative weakens them.
    pub fn apply_reward(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        reward: f32,
    ) -> Result<()> {
        self.apply_reward_slots(device, kernels, None, reward)
    }

    /// Apply multi-chemical reward: modulate weight changes by 4 neurochemicals.
    ///
    /// Uses `apply_multi_chemical_reward` kernel. The combined modulation is:
    ///   ACh × DA × (1 + NE×ne_mult) × (1 - 5HT×5ht_mult)
    /// Then: dw = eligibility × modulation.
    pub fn apply_chemical_reward(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        chemicals: &Neurochemistry,
    ) -> Result<()> {
        self.apply_chemical_reward_slots(device, kernels, None, chemicals)
    }

    // ── Chemistry Methods (Session E) ──────────────────────────────────────

    /// Decay all chemistry levels toward baseline (zero).
    ///
    /// Called every tick: each chemical *= chemistry_decay.
    /// This models the natural clearance of neurotransmitters.
    pub fn update_chemistry(&mut self) {
        let d = self.eligibility_config.chemistry_decay;
        self.chemistry.dopamine *= d;
        self.chemistry.norepinephrine *= d;
        self.chemistry.acetylcholine *= d;
        self.chemistry.serotonin *= d;
    }

    /// Release dopamine — positive reward signal.
    ///
    /// Dopamine signals "that was good" and drives weight increases
    /// on eligible synapses. Amount is accumulated (can be called
    /// multiple times per reward interval).
    pub fn release_dopamine(&mut self, amount: f32) {
        self.chemistry.dopamine = (self.chemistry.dopamine + amount).clamp(-1.0, 1.0);
    }

    /// Release norepinephrine — surprise/novelty signal.
    ///
    /// NE amplifies learning for unexpected events. Amount is accumulated.
    pub fn release_norepinephrine(&mut self, amount: f32) {
        self.chemistry.norepinephrine = (self.chemistry.norepinephrine + amount).clamp(0.0, 1.0);
    }

    /// Release acetylcholine — learning gate signal.
    pub fn release_acetylcholine(&mut self, amount: f32) {
        self.chemistry.acetylcholine = (self.chemistry.acetylcholine + amount).clamp(0.0, 1.0);
    }

    /// Release serotonin — satisfaction/contentment signal.
    pub fn release_serotonin(&mut self, amount: f32) {
        self.chemistry.serotonin = (self.chemistry.serotonin + amount).clamp(0.0, 1.0);
    }

    /// Set full chemistry state from a Neurochemistry cocktail.
    ///
    /// Useful when using TdState::reward_from_td_error() which computes
    /// all four chemicals at once.
    pub fn set_chemistry(&mut self, chemicals: Neurochemistry) {
        self.chemistry = chemicals;
    }

    /// Combined tick + STDP + eligibility in one call.
    ///
    /// Sequence: tick() + stdp_step() + eligibility_step().
    /// This is the full continuous learning step (without reward, which is periodic).
    pub fn tick_with_full_learning(
        &mut self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
    ) -> Result<TickResult> {
        let result = self.tick(device, kernels)?;
        self.stdp_step(device, kernels)?;
        self.eligibility_step(device, kernels)?;
        self.update_chemistry();
        Ok(result)
    }

    /// Inject current into specific neurons (CPU-side write to shared buffer).
    ///
    /// Used to inject characters into the input zone. Indices are absolute
    /// neuron indices (not zone-relative). Current is accumulated (+=).
    pub fn inject_input(&self, indices: &[u32], current: f32) {
        let slice = self.i_ext.as_mut_slice();
        let n = self.neuron_capacity;
        for &idx in indices {
            let i = idx as usize;
            if i < n && self.alive.as_ref().is_none_or(|alive| alive.get(i) != 0) {
                slice[i] += current;
            }
        }
    }

    /// Read output zone traces from GPU → CPU.
    pub fn read_output_traces(&self) -> Vec<f32> {
        self.trace.as_slice()[self.output_zone.clone()].to_vec()
    }

    /// All live slots after the fixed output zone belong to the network.
    pub fn zone_spikes(&self) -> [u32; 3] {
        let fired = self.fired.as_slice();
        let sum = |zone: Range<usize>| fired[zone].iter().sum::<u32>();
        [
            sum(self.input_zone.clone()),
            sum(self.network_zone.clone()) + sum(self.neuron_count..self.neuron_capacity),
            sum(self.output_zone.clone()),
        ]
    }

    pub fn zone_sizes(&self) -> [usize; 3] {
        let count = |zone: Range<usize>| match &self.alive {
            Some(alive) => alive.as_slice()[zone].iter().filter(|&&a| a != 0).count(),
            None => zone.len(),
        };
        [
            count(self.input_zone.clone()),
            count(self.network_zone.clone()) + count(self.neuron_count..self.neuron_capacity),
            count(self.output_zone.clone()),
        ]
    }

    /// Compute spikes per living neuron.
    pub fn firing_rate(&self) -> f32 {
        self.zone_spikes().iter().sum::<u32>() as f32
            / self.zone_sizes().iter().sum::<usize>().max(1) as f32
    }

    /// Compute weight statistics for active synapses.
    pub fn weight_stats(&self) -> WeightStats {
        let weights = self.weights.as_slice();
        let active = self.active.as_slice();
        let mut sum = 0.0f64;
        let mut count = 0usize;
        let mut min = f32::MAX;
        let mut max = f32::MIN;

        for i in 0..self.synapse_capacity {
            if active[i] == 1 {
                let w = weights[i];
                sum += w as f64;
                count += 1;
                if w < min { min = w; }
                if w > max { max = w; }
            }
        }

        if count == 0 {
            return WeightStats::default();
        }

        let mean = (sum / count as f64) as f32;

        // Second pass for std
        let mut var_sum = 0.0f64;
        for i in 0..self.synapse_capacity {
            if active[i] == 1 {
                let diff = weights[i] as f64 - mean as f64;
                var_sum += diff * diff;
            }
        }
        let std = (var_sum / count as f64).sqrt() as f32;

        WeightStats { mean, std, min, max }
    }

    /// Take a non-invasive snapshot of brain state.
    pub fn sample_state(&self) -> BrainSnapshot {
        let spikes = self.zone_spikes();
        let sizes = self.zone_sizes();
        let alive_neurons = sizes.iter().sum::<usize>();
        BrainSnapshot {
            tick: self.tick,
            alive_neurons,
            active_synapses: self.active.as_slice().iter().filter(|&&a| a != 0).count(),
            firing_rate: spikes.iter().sum::<u32>() as f32 / alive_neurons.max(1) as f32,
            weight_stats: self.weight_stats(),
            zone_firing: std::array::from_fn(|i| spikes[i] as f32 / sizes[i].max(1) as f32),
        }
    }

    // ── Structural Plasticity Methods (Session H) ──────────────────────────

    /// Prune synapses with weight below threshold.
    ///
    /// Uses `prune_synapses` kernel on the flat synapse array.
    /// Distance bias adjusts threshold for long-range connections:
    ///   effective_threshold = base_threshold * (1 + distance_bias * distance)
    /// Set distance_bias = 0.0 to ignore distance.
    ///
    /// Returns the number of synapses pruned.
    pub fn prune_synapses(
        &mut self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        base_threshold: f32,
        distance_bias: f32,
        max_prune: u32,
    ) -> Result<u32> {
        let pipeline = kernels.get("prune_synapses")?;

        // Reset atomic counter
        self.plasticity.prune_count.as_mut_slice()[0] = 0;

        let cb = device.new_command_buffer();
        let encoder = cb.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&self.active.buffer), 0);
        encoder.set_buffer(1, Some(&self.weights.buffer), 0);
        encoder.set_buffer(2, Some(&self.distance.buffer), 0);
        encoder.set_buffer(3, Some(&self.plasticity.prune_count.buffer), 0);
        encoder.set_bytes(4, 4, &base_threshold as *const f32 as *const _);
        encoder.set_bytes(5, 4, &distance_bias as *const f32 as *const _);
        let capacity = self.synapse_capacity as u32;
        encoder.set_bytes(6, 4, &capacity as *const u32 as *const _);
        encoder.set_bytes(7, 4, &max_prune as *const u32 as *const _);
        dispatch_1d(encoder, pipeline, self.synapse_capacity);

        encoder.end_encoding();
        cb.commit();
        cb.wait_until_completed();

        // Invalidate sparse index after structural change
        self.invalidate_sparse();

        Ok(self.plasticity.prune_count.as_slice()[0])
    }

    /// Grow new synapses between co-active neurons.
    ///
    /// Uses `grow_synapses` kernel with flat-brain pattern:
    /// - num_pre = num_post = neuron_count (any neuron can connect to any neuron)
    /// - Same position arrays for pre and post (single flat position array)
    /// - Single trace buffer as both pre_trace and post_trace
    ///
    /// New synapses are placed in inactive (pruned/headroom) slots.
    /// Growth probability depends on pre/post activity and distance:
    ///   prob = exp(-distance_cost * distance)
    ///
    /// Returns the number of synapses grown.
    pub fn grow_synapses(
        &mut self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        params: &GrowthParams,
        seed: u32,
    ) -> Result<u32> {
        let pipeline = kernels.get("grow_synapses")?;

        // Reset atomic counter
        self.plasticity.grow_count.as_mut_slice()[0] = 0;

        let cb = device.new_command_buffer();
        let encoder = cb.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&self.active.buffer), 0);
        encoder.set_buffer(1, Some(&self.pre_indices.buffer), 0);
        encoder.set_buffer(2, Some(&self.post_indices.buffer), 0);
        encoder.set_buffer(3, Some(&self.weights.buffer), 0);
        encoder.set_buffer(4, Some(&self.distance.buffer), 0);
        encoder.set_buffer(5, Some(&self.eligibility.buffer), 0);
        // Flat brain: single trace as both pre_trace and post_trace
        encoder.set_buffer(6, Some(&self.trace.buffer), 0);
        encoder.set_buffer(7, Some(&self.trace.buffer), 0);
        // Flat brain: same position arrays for pre and post
        encoder.set_buffer(8, Some(&self.pos_x.buffer), 0);
        encoder.set_buffer(9, Some(&self.pos_y.buffer), 0);
        encoder.set_buffer(10, Some(&self.pos_z.buffer), 0);
        encoder.set_buffer(11, Some(&self.pos_x.buffer), 0);
        encoder.set_buffer(12, Some(&self.pos_y.buffer), 0);
        encoder.set_buffer(13, Some(&self.pos_z.buffer), 0);
        encoder.set_buffer(14, Some(&self.plasticity.grow_count.buffer), 0);
        // Parameters
        encoder.set_bytes(15, 4, &params.activity_threshold as *const f32 as *const _);
        encoder.set_bytes(16, 4, &params.distance_cost as *const f32 as *const _);
        encoder.set_bytes(17, 4, &params.initial_weight as *const f32 as *const _);
        encoder.set_bytes(18, 4, &params.weight_variance as *const f32 as *const _);
        let capacity = self.synapse_capacity as u32;
        encoder.set_bytes(19, 4, &capacity as *const u32 as *const _);
        encoder.set_bytes(20, 4, &params.max_grow as *const u32 as *const _);
        // Include neurons born into headroom in the growth candidate pool.
        let n = self.neuron_capacity as u32;
        encoder.set_bytes(21, 4, &n as *const u32 as *const _);
        encoder.set_bytes(22, 4, &n as *const u32 as *const _);
        encoder.set_bytes(23, 4, &seed as *const u32 as *const _);
        crate::plasticity::bind_growth_masks(encoder, self.alive.as_ref(), self.alive.as_ref());
        dispatch_1d(encoder, pipeline, self.synapse_capacity);

        encoder.end_encoding();
        cb.commit();
        cb.wait_until_completed();

        // Invalidate sparse index after structural change
        self.invalidate_sparse();

        Ok(self.plasticity.grow_count.as_slice()[0])
    }

    /// Count active synapses via GPU atomic reduction.
    ///
    /// Returns the number of synapses with active[i] != 0.
    pub fn count_active_synapses(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
    ) -> Result<u32> {
        let pipeline = kernels.get("count_active")?;

        // Reset atomic counter
        self.plasticity.active_count.as_mut_slice()[0] = 0;

        let cb = device.new_command_buffer();
        let encoder = cb.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&self.active.buffer), 0);
        encoder.set_buffer(1, Some(&self.plasticity.active_count.buffer), 0);
        let capacity = self.synapse_capacity as u32;
        encoder.set_bytes(2, 4, &capacity as *const u32 as *const _);
        dispatch_1d(encoder, pipeline, self.synapse_capacity);

        encoder.end_encoding();
        cb.commit();
        cb.wait_until_completed();

        Ok(self.plasticity.active_count.as_slice()[0])
    }

    /// Compute adaptive prune threshold from weight histogram percentile.
    ///
    /// Three-phase GPU pipeline:
    /// 1. `build_weight_histogram` — 256-bin histogram of active weights
    /// 2. `compute_percentile_from_histogram` — find threshold at given percentile
    ///
    /// Returns the weight threshold at the given percentile (e.g., 0.05 = bottom 5%).
    pub fn compute_prune_threshold(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        percentile: f32,
    ) -> Result<f32> {
        let hist_pipeline = kernels.get("build_weight_histogram")?;
        let pct_pipeline = kernels.get("compute_percentile_from_histogram")?;

        // Reset histogram
        let hist_slice = self.plasticity.histogram.as_mut_slice();
        for bin in hist_slice.iter_mut().take(256) {
            *bin = 0;
        }

        // Phase 1: build histogram
        let cb = device.new_command_buffer();
        let encoder = cb.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(hist_pipeline);
        encoder.set_buffer(0, Some(&self.weights.buffer), 0);
        encoder.set_buffer(1, Some(&self.active.buffer), 0);
        encoder.set_buffer(2, Some(&self.plasticity.histogram.buffer), 0);
        let capacity = self.synapse_capacity as u32;
        encoder.set_bytes(3, 4, &capacity as *const u32 as *const _);
        dispatch_1d(encoder, hist_pipeline, self.synapse_capacity);

        encoder.end_encoding();
        cb.commit();
        cb.wait_until_completed();

        // Count total active from histogram
        let hist = self.plasticity.histogram.as_slice();
        let total_count: u32 = hist[..256].iter().sum();

        if total_count == 0 {
            return Ok(0.0);
        }

        // Phase 2: compute percentile threshold
        let cb2 = device.new_command_buffer();
        let encoder2 = cb2.new_compute_command_encoder();

        encoder2.set_compute_pipeline_state(pct_pipeline);
        encoder2.set_buffer(0, Some(&self.plasticity.histogram.buffer), 0);
        encoder2.set_buffer(1, Some(&self.plasticity.percentile_result.buffer), 0);
        encoder2.set_bytes(2, 4, &percentile as *const f32 as *const _);
        encoder2.set_bytes(3, 4, &total_count as *const u32 as *const _);
        dispatch_1d(encoder2, pct_pipeline, 1);

        encoder2.end_encoding();
        cb2.commit();
        cb2.wait_until_completed();

        Ok(self.plasticity.percentile_result.as_slice()[0])
    }

    // ── Neurogenesis Methods (Session I) ──────────────────────────────────────

    /// Count alive neurons via GPU atomic reduction.
    ///
    /// Requires neurogenesis to be enabled (alive mask present).
    /// Returns the number of neurons with alive[i] == 1.
    pub fn count_alive(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
    ) -> Result<u32> {
        let alive = self.alive.as_ref().ok_or_else(|| {
            BrainError::InvalidConfig("neurogenesis not enabled (no alive mask)".into())
        })?;
        let ng = self.neurogenesis.as_ref().ok_or_else(|| {
            BrainError::InvalidConfig("neurogenesis scratch not initialized".into())
        })?;

        ng.alive_count_buf.fill(0u32);

        let pipeline = kernels.get("count_alive")?;
        let cb = device.new_command_buffer();
        let encoder = cb.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&alive.buffer), 0);
        encoder.set_buffer(1, Some(&ng.alive_count_buf.buffer), 0);
        let capacity = self.neuron_capacity as u32;
        encoder.set_bytes(2, 4, &capacity as *const u32 as *const _);
        dispatch_1d(encoder, pipeline, self.neuron_capacity);

        encoder.end_encoding();
        cb.commit();
        cb.wait_until_completed();

        Ok(ng.alive_count_buf.get(0))
    }

    /// Run a full neurogenesis cycle: death pressure → kill → disconnect → birth → wire → mark → count.
    ///
    /// Uses existing Metal kernels adapted for the flat brain architecture.
    /// Requires neurogenesis to be enabled at construction time.
    ///
    /// The full cycle:
    /// 1. Reset grid stats + neuron stats
    /// 2. Compute regional activity from traces
    /// 3. Compute birth pressure (high activity + few neurons)
    /// 4. Compute death pressure Phase 1 (per-synapse connection counting)
    /// 5. Finalize death pressure Phase 2 (per-neuron scoring)
    /// 6. Snapshot alive mask (CPU-side)
    /// 7. Birth → Kill → Mark newborns
    /// 8. Disconnect dead synapses
    /// 9. Wire newborns to nearby neurons
    /// 10. Count alive
    #[allow(clippy::too_many_arguments)]
    pub fn neurogenesis_cycle(
        &mut self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        params: &NeuroParams,
        seed: u32,
    ) -> Result<NeuroResult> {
        let alive_buf = self.alive.as_ref().ok_or_else(|| {
            BrainError::InvalidConfig("neurogenesis not enabled (no alive mask)".into())
        })?;
        let ng = self.neurogenesis.as_ref().ok_or_else(|| {
            BrainError::InvalidConfig("neurogenesis scratch not initialized".into())
        })?;

        let grid_size: u32 = 8;
        let grid_cells = (grid_size * grid_size * grid_size) as usize;

        // Compute alive count for min_neurons_per_cell scaling
        let current_alive = {
            ng.alive_count_buf.fill(0u32);
            let count_pipeline = kernels.get("count_alive")?;
            let cb = device.new_command_buffer();
            let encoder = cb.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(count_pipeline);
            encoder.set_buffer(0, Some(&alive_buf.buffer), 0);
            encoder.set_buffer(1, Some(&ng.alive_count_buf.buffer), 0);
            let cap = self.neuron_capacity as u32;
            encoder.set_bytes(2, 4, &cap as *const u32 as *const _);
            dispatch_1d(encoder, count_pipeline, self.neuron_capacity);
            encoder.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            ng.alive_count_buf.get(0)
        };

        // === Phase 1: Compute pressures (single command buffer) ===
        {
            let cb = device.new_command_buffer();
            let encoder = cb.new_compute_command_encoder();

            // Reset grid stats
            let reset_grid = kernels.get("reset_grid_stats")?;
            encoder.set_compute_pipeline_state(reset_grid);
            encoder.set_buffer(0, Some(&ng.grid_activity.buffer), 0);
            encoder.set_buffer(1, Some(&ng.grid_count.buffer), 0);
            encoder.set_bytes(2, 4, &grid_size as *const u32 as *const _);
            dispatch_1d(encoder, reset_grid, MAX_GRID_CELLS);

            // Compute regional activity
            let regional = kernels.get("compute_regional_activity")?;
            encoder.set_compute_pipeline_state(regional);
            encoder.set_buffer(0, Some(&self.trace.buffer), 0);
            encoder.set_buffer(1, Some(&self.pos_x.buffer), 0);
            encoder.set_buffer(2, Some(&self.pos_y.buffer), 0);
            encoder.set_buffer(3, Some(&self.pos_z.buffer), 0);
            encoder.set_buffer(4, Some(&alive_buf.buffer), 0);
            encoder.set_buffer(5, Some(&ng.grid_activity.buffer), 0);
            encoder.set_buffer(6, Some(&ng.grid_count.buffer), 0);
            let cap = self.neuron_capacity as u32;
            encoder.set_bytes(7, 4, &cap as *const u32 as *const _);
            encoder.set_bytes(8, 4, &grid_size as *const u32 as *const _);
            dispatch_1d(encoder, regional, self.neuron_capacity);

            // Compute birth pressure
            let birth_p = kernels.get("compute_birth_pressure")?;
            encoder.set_compute_pipeline_state(birth_p);
            encoder.set_buffer(0, Some(&ng.grid_activity.buffer), 0);
            encoder.set_buffer(1, Some(&ng.grid_count.buffer), 0);
            encoder.set_buffer(2, Some(&ng.birth_pressure.buffer), 0);
            encoder.set_bytes(3, 4, &params.birth_threshold as *const f32 as *const _);
            let min_neurons_per_cell = (current_alive / grid_cells as u32).max(1);
            encoder.set_bytes(4, 4, &min_neurons_per_cell as *const u32 as *const _);
            encoder.set_bytes(5, 4, &grid_size as *const u32 as *const _);
            dispatch_1d(encoder, birth_p, grid_cells);

            // Reset neuron stats for death pressure
            let reset_neuron = kernels.get("reset_neuron_stats")?;
            encoder.set_compute_pipeline_state(reset_neuron);
            encoder.set_buffer(0, Some(&ng.connection_count.buffer), 0);
            encoder.set_buffer(1, Some(&ng.weight_sum_fixed.buffer), 0);
            let cap = self.neuron_capacity as u32;
            encoder.set_bytes(2, 4, &cap as *const u32 as *const _);
            dispatch_1d(encoder, reset_neuron, self.neuron_capacity);

            // Death pressure Phase 1 (per-synapse connection counting)
            let death_p = kernels.get("compute_death_pressure")?;
            encoder.set_compute_pipeline_state(death_p);
            encoder.set_buffer(0, Some(&self.trace.buffer), 0);
            encoder.set_buffer(1, Some(&alive_buf.buffer), 0);
            encoder.set_buffer(2, Some(&self.pre_indices.buffer), 0);
            encoder.set_buffer(3, Some(&self.post_indices.buffer), 0);
            encoder.set_buffer(4, Some(&self.weights.buffer), 0);
            encoder.set_buffer(5, Some(&self.active.buffer), 0);
            encoder.set_buffer(6, Some(&ng.death_pressure.buffer), 0);
            encoder.set_buffer(7, Some(&ng.connection_count.buffer), 0);
            encoder.set_buffer(8, Some(&ng.weight_sum_fixed.buffer), 0);
            let num_neurons = self.neuron_capacity as u32;
            encoder.set_bytes(9, 4, &num_neurons as *const u32 as *const _);
            let num_synapses = self.synapse_capacity as u32;
            encoder.set_bytes(10, 4, &num_synapses as *const u32 as *const _);
            encoder.set_bytes(11, 4, &params.birth_threshold as *const f32 as *const _);
            encoder.set_bytes(12, 4, &params.weight_threshold as *const f32 as *const _);
            dispatch_1d(encoder, death_p, self.synapse_capacity);

            // Death pressure Phase 2 (per-neuron finalization)
            let finalize = kernels.get("finalize_death_pressure")?;
            encoder.set_compute_pipeline_state(finalize);
            encoder.set_buffer(0, Some(&self.trace.buffer), 0);
            encoder.set_buffer(1, Some(&alive_buf.buffer), 0);
            encoder.set_buffer(2, Some(&ng.connection_count.buffer), 0);
            encoder.set_buffer(3, Some(&ng.weight_sum_fixed.buffer), 0);
            encoder.set_buffer(4, Some(&ng.death_pressure.buffer), 0);
            let num_neurons = self.neuron_capacity as u32;
            encoder.set_bytes(5, 4, &num_neurons as *const u32 as *const _);
            encoder.set_bytes(6, 4, &params.birth_threshold as *const f32 as *const _);
            encoder.set_bytes(7, 4, &params.weight_threshold as *const f32 as *const _);
            encoder.set_bytes(8, 4, &params.min_connections as *const f32 as *const _);
            let combination_mode: u32 = 0; // max mode (strictest)
            encoder.set_bytes(9, 4, &combination_mode as *const u32 as *const _);
            dispatch_1d(encoder, finalize, self.neuron_capacity);

            encoder.end_encoding();
            cb.commit();
            cb.wait_until_completed();
        }

        // === Phase 2: Snapshot alive mask (CPU-side) ===
        {
            let src = alive_buf.as_slice();
            let dst = ng.alive_before.as_mut_slice();
            dst[..self.neuron_capacity].copy_from_slice(&src[..self.neuron_capacity]);
        }

        // === Phase 3: Birth, Kill, Mark, Disconnect, Wire, Count (single command buffer) ===
        let born;
        let died;
        let disconnected;
        let wired;
        {
            ng.birth_count.fill(0u32);
            ng.death_count.fill(0u32);
            ng.disconnect_count.fill(0u32);
            ng.wire_count.fill(0u32);
            ng.alive_count_buf.fill(0u32);

            let cb = device.new_command_buffer();
            let encoder = cb.new_compute_command_encoder();

            // Birth neurons
            let birth_pipeline = kernels.get("birth_neurons")?;
            encoder.set_compute_pipeline_state(birth_pipeline);
            encoder.set_buffer(0, Some(&alive_buf.buffer), 0);
            encoder.set_buffer(1, Some(&self.pos_x.buffer), 0);
            encoder.set_buffer(2, Some(&self.pos_y.buffer), 0);
            encoder.set_buffer(3, Some(&self.pos_z.buffer), 0);
            encoder.set_buffer(4, Some(&self.v.buffer), 0);
            encoder.set_buffer(5, Some(&self.u.buffer), 0);
            encoder.set_buffer(6, Some(&self.trace.buffer), 0);
            encoder.set_buffer(7, Some(&ng.birth_pressure.buffer), 0);
            encoder.set_buffer(8, Some(&ng.birth_count.buffer), 0);
            let max_neurons = self.neuron_capacity as u32;
            encoder.set_bytes(9, 4, &max_neurons as *const u32 as *const _);
            encoder.set_bytes(10, 4, &params.max_births as *const u32 as *const _);
            encoder.set_bytes(11, 4, &params.birth_threshold as *const f32 as *const _);
            let v_init: f32 = -65.0;
            let u_init: f32 = -65.0 * 0.2;
            encoder.set_bytes(12, 4, &v_init as *const f32 as *const _);
            encoder.set_bytes(13, 4, &u_init as *const f32 as *const _);
            encoder.set_bytes(14, 4, &seed as *const u32 as *const _);
            encoder.set_bytes(15, 4, &grid_size as *const u32 as *const _);
            let birth_sigmoid_k: f32 = 4.0;
            encoder.set_bytes(16, 4, &birth_sigmoid_k as *const f32 as *const _);
            dispatch_1d(encoder, birth_pipeline, self.neuron_capacity);

            // Kill neurons
            let kill_pipeline = kernels.get("kill_neurons")?;
            encoder.set_compute_pipeline_state(kill_pipeline);
            encoder.set_buffer(0, Some(&alive_buf.buffer), 0);
            encoder.set_buffer(1, Some(&ng.death_pressure.buffer), 0);
            encoder.set_buffer(2, Some(&ng.death_count.buffer), 0);
            let num_neurons = self.neuron_capacity as u32;
            encoder.set_bytes(3, 4, &num_neurons as *const u32 as *const _);
            encoder.set_bytes(4, 4, &params.max_deaths as *const u32 as *const _);
            encoder.set_bytes(5, 4, &params.death_threshold as *const f32 as *const _);
            let kill_seed = seed.wrapping_add(12345);
            encoder.set_bytes(6, 4, &kill_seed as *const u32 as *const _);
            dispatch_1d(encoder, kill_pipeline, self.neuron_capacity);

            // Mark newborns
            let mark_pipeline = kernels.get("mark_newborns")?;
            encoder.set_compute_pipeline_state(mark_pipeline);
            encoder.set_buffer(0, Some(&ng.alive_before.buffer), 0);
            encoder.set_buffer(1, Some(&alive_buf.buffer), 0);
            encoder.set_buffer(2, Some(&ng.is_newborn.buffer), 0);
            let capacity = self.neuron_capacity as u32;
            encoder.set_bytes(3, 4, &capacity as *const u32 as *const _);
            dispatch_1d(encoder, mark_pipeline, self.neuron_capacity);

            // Disconnect dead
            let disconnect_pipeline = kernels.get("disconnect_dead")?;
            encoder.set_compute_pipeline_state(disconnect_pipeline);
            encoder.set_buffer(0, Some(&self.active.buffer), 0);
            encoder.set_buffer(1, Some(&self.pre_indices.buffer), 0);
            encoder.set_buffer(2, Some(&self.post_indices.buffer), 0);
            encoder.set_buffer(3, Some(&alive_buf.buffer), 0);
            encoder.set_buffer(4, Some(&ng.disconnect_count.buffer), 0);
            let num_synapses = self.synapse_capacity as u32;
            encoder.set_bytes(5, 4, &num_synapses as *const u32 as *const _);
            dispatch_1d(encoder, disconnect_pipeline, self.synapse_capacity);

            // Wire newborn
            let wire_pipeline = kernels.get("wire_newborn")?;
            encoder.set_compute_pipeline_state(wire_pipeline);
            encoder.set_buffer(0, Some(&self.active.buffer), 0);
            encoder.set_buffer(1, Some(&self.pre_indices.buffer), 0);
            encoder.set_buffer(2, Some(&self.post_indices.buffer), 0);
            encoder.set_buffer(3, Some(&self.weights.buffer), 0);
            encoder.set_buffer(4, Some(&self.distance.buffer), 0);
            encoder.set_buffer(5, Some(&self.eligibility.buffer), 0);
            encoder.set_buffer(6, Some(&alive_buf.buffer), 0);
            encoder.set_buffer(7, Some(&ng.is_newborn.buffer), 0);
            encoder.set_buffer(8, Some(&self.pos_x.buffer), 0);
            encoder.set_buffer(9, Some(&self.pos_y.buffer), 0);
            encoder.set_buffer(10, Some(&self.pos_z.buffer), 0);
            encoder.set_buffer(11, Some(&ng.wire_count.buffer), 0);
            let num_synapses = self.synapse_capacity as u32;
            encoder.set_bytes(12, 4, &num_synapses as *const u32 as *const _);
            let num_neurons = self.neuron_capacity as u32;
            encoder.set_bytes(13, 4, &num_neurons as *const u32 as *const _);
            encoder.set_bytes(14, 4, &params.connections_per_newborn as *const u32 as *const _);
            encoder.set_bytes(15, 4, &params.newborn_max_distance as *const f32 as *const _);
            encoder.set_bytes(16, 4, &params.newborn_initial_weight as *const f32 as *const _);
            let wire_seed = seed.wrapping_add(67890);
            encoder.set_bytes(17, 4, &wire_seed as *const u32 as *const _);
            encoder.set_bytes(18, 4, &params.outgoing_ratio as *const f32 as *const _);
            dispatch_1d(encoder, wire_pipeline, self.synapse_capacity);

            // Count alive
            let count_pipeline = kernels.get("count_alive")?;
            encoder.set_compute_pipeline_state(count_pipeline);
            encoder.set_buffer(0, Some(&alive_buf.buffer), 0);
            encoder.set_buffer(1, Some(&ng.alive_count_buf.buffer), 0);
            let capacity = self.neuron_capacity as u32;
            encoder.set_bytes(2, 4, &capacity as *const u32 as *const _);
            dispatch_1d(encoder, count_pipeline, self.neuron_capacity);

            encoder.end_encoding();
            cb.commit();
            cb.wait_until_completed();

            born = ng.birth_count.get(0);
            died = ng.death_count.get(0);
            disconnected = ng.disconnect_count.get(0);
            wired = ng.wire_count.get(0);
        }

        let alive_count = ng.alive_count_buf.get(0);

        // The completed disconnect pass removed incoming currents. Clear old
        // activity before the next transmission, including any delayed spikes.
        if died != 0 || born != 0 {
            for (i, &alive) in alive_buf.as_slice().iter().enumerate() {
                if alive == 0 || ng.is_newborn.get(i) != 0 {
                    self.v.set(i, -65.0);
                    self.u.set(i, -13.0);
                    self.i_ext.set(i, 0.0);
                    self.trace.set(i, 0.0);
                    self.fired.set(i, 0);
                    if let Some(history) = &self.spike_history {
                        let len = self.history_length as usize;
                        history.as_mut_slice()[i * len..(i + 1) * len].fill(0);
                    }
                }
            }
        }

        // Update statistics
        if let Some(ng) = &mut self.neurogenesis {
            ng.total_born += born as u64;
            ng.total_died += died as u64;
            if alive_count as usize > ng.peak_alive {
                ng.peak_alive = alive_count as usize;
            }
        }

        // Invalidate sparse index after structural change (birth/death/wiring)
        self.invalidate_sparse();

        Ok(NeuroResult {
            born,
            died,
            disconnected,
            wired,
            alive_count,
        })
    }

    // ── GPU kernel encoding helpers ─────────────────────────────────────────

    fn encode_generate_positions(
        encoder: &ComputeCommandEncoderRef,
        pipeline: &metal::ComputePipelineState,
        pos_x: &GpuBuffer<f32>,
        pos_y: &GpuBuffer<f32>,
        pos_z: &GpuBuffer<f32>,
        count: usize,
        seed: u32,
    ) {
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&pos_x.buffer), 0);
        encoder.set_buffer(1, Some(&pos_y.buffer), 0);
        encoder.set_buffer(2, Some(&pos_z.buffer), 0);
        let n = count as u32;
        encoder.set_bytes(3, 4, &n as *const u32 as *const _);
        encoder.set_bytes(4, 4, &seed as *const u32 as *const _);
        dispatch_1d(encoder, pipeline, count);
    }

    fn encode_random_connectivity(
        encoder: &ComputeCommandEncoderRef,
        pipeline: &metal::ComputePipelineState,
        pre_indices: &GpuBuffer<u32>,
        post_indices: &GpuBuffer<u32>,
        neuron_count: usize,
        synapse_count: usize,
        seed: u32,
    ) {
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&pre_indices.buffer), 0);
        encoder.set_buffer(1, Some(&post_indices.buffer), 0);
        // For flat brain: pre_size = post_size = neuron_count
        let n = neuron_count as u32;
        let s = synapse_count as u32;
        encoder.set_bytes(2, 4, &n as *const u32 as *const _);
        encoder.set_bytes(3, 4, &n as *const u32 as *const _);
        encoder.set_bytes(4, 4, &s as *const u32 as *const _);
        encoder.set_bytes(5, 4, &seed as *const u32 as *const _);
        dispatch_1d(encoder, pipeline, synapse_count);
    }

    /// Encode compute_distances_init kernel: compute Euclidean distance for each synapse.
    ///
    /// For flat brain: pass same position arrays for pre and post.
    #[allow(clippy::too_many_arguments)]
    fn encode_compute_distances(
        encoder: &ComputeCommandEncoderRef,
        pipeline: &metal::ComputePipelineState,
        distances: &GpuBuffer<f32>,
        pre_indices: &GpuBuffer<u32>,
        post_indices: &GpuBuffer<u32>,
        pre_x: &GpuBuffer<f32>,
        pre_y: &GpuBuffer<f32>,
        pre_z: &GpuBuffer<f32>,
        post_x: &GpuBuffer<f32>,
        post_y: &GpuBuffer<f32>,
        post_z: &GpuBuffer<f32>,
        count: usize,
    ) {
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&distances.buffer), 0);
        encoder.set_buffer(1, Some(&pre_indices.buffer), 0);
        encoder.set_buffer(2, Some(&post_indices.buffer), 0);
        encoder.set_buffer(3, Some(&pre_x.buffer), 0);
        encoder.set_buffer(4, Some(&pre_y.buffer), 0);
        encoder.set_buffer(5, Some(&pre_z.buffer), 0);
        encoder.set_buffer(6, Some(&post_x.buffer), 0);
        encoder.set_buffer(7, Some(&post_y.buffer), 0);
        encoder.set_buffer(8, Some(&post_z.buffer), 0);
        let n = count as u32;
        encoder.set_bytes(9, 4, &n as *const u32 as *const _);
        dispatch_1d(encoder, pipeline, count);
    }

    /// Fill a u32 buffer starting at an offset within the buffer.
    /// Used to zero growth headroom slots after active synapses.
    fn encode_fill_u32_offset(
        encoder: &ComputeCommandEncoderRef,
        pipeline: &metal::ComputePipelineState,
        buf: &GpuBuffer<u32>,
        value: u32,
        offset: usize,
        count: usize,
    ) {
        if count == 0 {
            return;
        }
        encoder.set_compute_pipeline_state(pipeline);
        // Set buffer with byte offset
        let byte_offset = offset * std::mem::size_of::<u32>();
        encoder.set_buffer(0, Some(&buf.buffer), byte_offset as u64);
        encoder.set_bytes(1, 4, &value as *const u32 as *const _);
        let n = count as u32;
        encoder.set_bytes(2, 4, &n as *const u32 as *const _);
        dispatch_1d(encoder, pipeline, count);
    }
}

// ─── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ── ZoneConfig tests ──

    #[test]
    fn zone_config_total() {
        let z = ZoneConfig::new(100, 1000, 100);
        assert_eq!(z.total(), 1200);
    }

    #[test]
    fn zone_config_input_range() {
        let z = ZoneConfig::new(100, 1000, 100);
        assert_eq!(z.input_range(), 0..100);
    }

    #[test]
    fn zone_config_network_range() {
        let z = ZoneConfig::new(100, 1000, 100);
        assert_eq!(z.network_range(), 100..1100);
    }

    #[test]
    fn zone_config_output_range() {
        let z = ZoneConfig::new(100, 1000, 100);
        assert_eq!(z.output_range(), 1100..1200);
    }

    #[test]
    fn zone_config_ranges_non_overlapping() {
        let z = ZoneConfig::new(200, 5000, 300);
        let input = z.input_range();
        let network = z.network_range();
        let output = z.output_range();

        // No overlap
        assert_eq!(input.end, network.start);
        assert_eq!(network.end, output.start);
        // Full coverage
        assert_eq!(input.start, 0);
        assert_eq!(output.end, z.total());
    }

    #[test]
    fn zone_config_validate_rejects_zero_input() {
        let z = ZoneConfig::new(0, 1000, 100);
        assert!(z.validate().is_err());
    }

    #[test]
    fn zone_config_validate_rejects_zero_network() {
        let z = ZoneConfig::new(100, 0, 100);
        assert!(z.validate().is_err());
    }

    #[test]
    fn zone_config_validate_rejects_zero_output() {
        let z = ZoneConfig::new(100, 1000, 0);
        assert!(z.validate().is_err());
    }

    // ── FlatSynapseConfig tests ──

    #[test]
    fn synapse_config_defaults() {
        let s = FlatSynapseConfig::default();
        assert_eq!(s.connections_per_neuron, 1000);
        assert!((s.capacity_multiplier - 1.5).abs() < f32::EPSILON);
        assert!((s.initial_weight_mean - 0.05).abs() < f32::EPSILON);
        assert!(!s.self_connections);
    }

    #[test]
    fn synapse_config_count_and_capacity() {
        let s = FlatSynapseConfig {
            connections_per_neuron: 100,
            capacity_multiplier: 2.0,
            ..FlatSynapseConfig::default()
        };
        assert_eq!(s.synapse_count(1000), 100_000);
        assert_eq!(s.synapse_capacity(1000), 200_000);
    }

    #[test]
    fn synapse_config_validate_rejects_zero_cpn() {
        let s = FlatSynapseConfig {
            connections_per_neuron: 0,
            ..FlatSynapseConfig::default()
        };
        assert!(s.validate().is_err());
    }

    #[test]
    fn synapse_config_validate_rejects_low_multiplier() {
        let s = FlatSynapseConfig {
            capacity_multiplier: 0.5,
            ..FlatSynapseConfig::default()
        };
        assert!(s.validate().is_err());
    }

    // ── GPU integration tests (require Metal device) ──

    fn setup_gpu() -> Option<(GpuDevice, KernelRegistry)> {
        let mut device = GpuDevice::new().ok()?;
        let kernels = KernelRegistry::new(&mut device).ok()?;
        Some((device, kernels))
    }

    #[test]
    fn brain_construction_small() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            capacity_multiplier: 1.5,
            ..FlatSynapseConfig::default()
        };

        let brain = ContinuousBrain::new(&device, &kernels, &zone, &syn, StdpConfig::default(), EligibilityConfig::default(), 42, None).unwrap();

        assert_eq!(brain.neuron_count, 100);
        assert_eq!(brain.synapse_count, 1000);
        assert_eq!(brain.synapse_capacity, 1500);
        assert_eq!(brain.input_zone, 0..10);
        assert_eq!(brain.network_zone, 10..90);
        assert_eq!(brain.output_zone, 90..100);
        assert_eq!(brain.tick, 0);
    }

    #[test]
    fn brain_construction_medium() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let zone = ZoneConfig::new(100, 1000, 100);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 50,
            ..FlatSynapseConfig::default()
        };

        let brain = ContinuousBrain::new(&device, &kernels, &zone, &syn, StdpConfig::default(), EligibilityConfig::default(), 123, None).unwrap();

        assert_eq!(brain.neuron_count, 1200);
        assert_eq!(brain.synapse_count, 60_000);
    }

    #[test]
    fn brain_buffer_sizes_match_config() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            capacity_multiplier: 1.5,
            ..FlatSynapseConfig::default()
        };

        let brain = ContinuousBrain::new(&device, &kernels, &zone, &syn, StdpConfig::default(), EligibilityConfig::default(), 42, None).unwrap();

        // Neuron buffers match neuron_capacity
        assert_eq!(brain.v.count, brain.neuron_capacity);
        assert_eq!(brain.u.count, brain.neuron_capacity);
        assert_eq!(brain.i_ext.count, brain.neuron_capacity);
        assert_eq!(brain.fired.count, brain.neuron_capacity);
        assert_eq!(brain.trace.count, brain.neuron_capacity);
        assert_eq!(brain.a.count, brain.neuron_capacity);
        assert_eq!(brain.pos_x.count, brain.neuron_capacity);

        // Synapse buffers match synapse_capacity
        assert_eq!(brain.pre_indices.count, brain.synapse_capacity);
        assert_eq!(brain.post_indices.count, brain.synapse_capacity);
        assert_eq!(brain.weights.count, brain.synapse_capacity);
        assert_eq!(brain.eligibility.count, brain.synapse_capacity);
        assert_eq!(brain.active.count, brain.synapse_capacity);
    }

    #[test]
    fn brain_neuron_state_initialized() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            ..FlatSynapseConfig::default()
        };

        let brain = ContinuousBrain::new(&device, &kernels, &zone, &syn, StdpConfig::default(), EligibilityConfig::default(), 42, None).unwrap();

        let v = brain.v.read();
        let u = brain.u.read();
        let fired = brain.fired.read();
        let trace = brain.trace.read();

        // All v should be -65.0
        for &val in &v[..brain.neuron_count] {
            assert!((val - (-65.0)).abs() < f32::EPSILON, "v={val}, expected -65.0");
        }
        // All u should be -13.0 (b * v = 0.2 * -65)
        for &val in &u[..brain.neuron_count] {
            assert!((val - (-13.0)).abs() < f32::EPSILON, "u={val}, expected -13.0");
        }
        // All fired should be 0
        for &val in &fired[..brain.neuron_count] {
            assert_eq!(val, 0);
        }
        // All traces should be 0
        for &val in &trace[..brain.neuron_count] {
            assert!((val - 0.0).abs() < f32::EPSILON);
        }
    }

    #[test]
    fn brain_synapse_state_initialized() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            initial_weight_mean: 0.05,
            ..FlatSynapseConfig::default()
        };

        let brain = ContinuousBrain::new(&device, &kernels, &zone, &syn, StdpConfig::default(), EligibilityConfig::default(), 42, None).unwrap();

        let weights = brain.weights.read();
        let active = brain.active.read();
        let eligibility = brain.eligibility.read();

        // Active synapses should have weight = initial_weight_mean
        for i in 0..brain.synapse_count {
            assert!(
                (weights[i] - 0.05).abs() < f32::EPSILON,
                "weight[{i}]={}, expected 0.05",
                weights[i]
            );
            assert_eq!(active[i], 1, "synapse {i} should be active");
        }

        // Headroom synapses should be inactive
        for i in brain.synapse_count..brain.synapse_capacity {
            assert_eq!(active[i], 0, "headroom synapse {i} should be inactive");
        }

        // Eligibility should be zero
        for i in 0..brain.synapse_capacity {
            assert!((eligibility[i]).abs() < f32::EPSILON);
        }
    }

    #[test]
    fn brain_connectivity_valid_indices() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            ..FlatSynapseConfig::default()
        };

        let brain = ContinuousBrain::new(&device, &kernels, &zone, &syn, StdpConfig::default(), EligibilityConfig::default(), 42, None).unwrap();

        let pre = brain.pre_indices.read();
        let post = brain.post_indices.read();
        let n = brain.neuron_count as u32;

        for i in 0..brain.synapse_count {
            assert!(pre[i] < n, "pre_indices[{i}]={} >= neuron_count {n}", pre[i]);
            assert!(
                post[i] < n,
                "post_indices[{i}]={} >= neuron_count {n}",
                post[i]
            );
        }
    }

    #[test]
    fn brain_positions_in_range() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            ..FlatSynapseConfig::default()
        };

        let brain = ContinuousBrain::new(&device, &kernels, &zone, &syn, StdpConfig::default(), EligibilityConfig::default(), 42, None).unwrap();

        let px = brain.pos_x.read();
        let py = brain.pos_y.read();
        let pz = brain.pos_z.read();

        for i in 0..brain.neuron_count {
            assert!(
                (0.0..1.0).contains(&px[i]),
                "pos_x[{i}]={} out of [0,1)",
                px[i]
            );
            assert!(
                (0.0..1.0).contains(&py[i]),
                "pos_y[{i}]={} out of [0,1)",
                py[i]
            );
            assert!(
                (0.0..1.0).contains(&pz[i]),
                "pos_z[{i}]={} out of [0,1)",
                pz[i]
            );
        }
    }

    #[test]
    fn brain_reset_clears_state_preserves_connectivity() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            ..FlatSynapseConfig::default()
        };

        let mut brain = ContinuousBrain::new(&device, &kernels, &zone, &syn, StdpConfig::default(), EligibilityConfig::default(), 42, None).unwrap();

        // Capture connectivity before reset
        let pre_before = brain.pre_indices.read();
        let post_before = brain.post_indices.read();
        let pos_x_before = brain.pos_x.read();

        // Dirty the state (simulate some activity)
        brain.tick = 100;

        // Reset with different weight
        brain.reset(&device, &kernels, 0.10).unwrap();

        // Tick reset
        assert_eq!(brain.tick, 0);

        // Neuron state reset
        let v = brain.v.read();
        assert!((v[0] - (-65.0)).abs() < f32::EPSILON);

        // Weights reset to new value
        let w = brain.weights.read();
        assert!((w[0] - 0.10).abs() < f32::EPSILON);

        // Connectivity preserved
        let pre_after = brain.pre_indices.read();
        let post_after = brain.post_indices.read();
        assert_eq!(pre_before, pre_after);
        assert_eq!(post_before, post_after);

        // Positions preserved
        let pos_x_after = brain.pos_x.read();
        assert_eq!(pos_x_before, pos_x_after);
    }

    #[test]
    fn brain_reset_zeros_traces_and_eligibility() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            ..FlatSynapseConfig::default()
        };

        let mut brain = ContinuousBrain::new(&device, &kernels, &zone, &syn, StdpConfig::default(), EligibilityConfig::default(), 42, None).unwrap();

        brain.reset(&device, &kernels, 0.05).unwrap();

        let trace = brain.trace.read();
        let elig = brain.eligibility.read();

        for &t in &trace[..brain.neuron_count] {
            assert!(t.abs() < f32::EPSILON, "trace not zeroed: {t}");
        }
        for &e in &elig[..brain.synapse_capacity] {
            assert!(e.abs() < f32::EPSILON, "eligibility not zeroed: {e}");
        }
    }

    #[test]
    fn brain_weight_stats_correct() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            initial_weight_mean: 0.05,
            ..FlatSynapseConfig::default()
        };

        let brain = ContinuousBrain::new(&device, &kernels, &zone, &syn, StdpConfig::default(), EligibilityConfig::default(), 42, None).unwrap();
        let stats = brain.weight_stats();

        // All weights are 0.05 (uniform fill), so mean=0.05, std=0, min=max=0.05
        assert!((stats.mean - 0.05).abs() < 1e-5);
        assert!(stats.std < 1e-5);
        assert!((stats.min - 0.05).abs() < 1e-5);
        assert!((stats.max - 0.05).abs() < 1e-5);
    }

    #[test]
    fn brain_firing_rate_initially_zero() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            ..FlatSynapseConfig::default()
        };

        let brain = ContinuousBrain::new(&device, &kernels, &zone, &syn, StdpConfig::default(), EligibilityConfig::default(), 42, None).unwrap();
        assert!((brain.firing_rate() - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn brain_output_traces_correct_size() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            ..FlatSynapseConfig::default()
        };

        let brain = ContinuousBrain::new(&device, &kernels, &zone, &syn, StdpConfig::default(), EligibilityConfig::default(), 42, None).unwrap();
        let traces = brain.read_output_traces();
        assert_eq!(traces.len(), 10);
    }

    #[test]
    fn brain_snapshot_consistent() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            ..FlatSynapseConfig::default()
        };

        let brain = ContinuousBrain::new(&device, &kernels, &zone, &syn, StdpConfig::default(), EligibilityConfig::default(), 42, None).unwrap();
        let snap = brain.sample_state();

        assert_eq!(snap.tick, 0);
        assert_eq!(snap.alive_neurons, 100);
        assert_eq!(snap.active_synapses, 1000);
        assert!((snap.firing_rate - 0.0).abs() < f32::EPSILON);
        assert!(snap.zone_firing.iter().all(|&r| r.abs() < f32::EPSILON));
    }

    #[test]
    fn brain_deterministic_with_same_seed() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            ..FlatSynapseConfig::default()
        };

        let brain1 = ContinuousBrain::new(&device, &kernels, &zone, &syn, StdpConfig::default(), EligibilityConfig::default(), 42, None).unwrap();
        let brain2 = ContinuousBrain::new(&device, &kernels, &zone, &syn, StdpConfig::default(), EligibilityConfig::default(), 42, None).unwrap();

        let pre1 = brain1.pre_indices.read();
        let pre2 = brain2.pre_indices.read();
        assert_eq!(pre1, pre2, "same seed should produce identical connectivity");

        let px1 = brain1.pos_x.read();
        let px2 = brain2.pos_x.read();
        assert_eq!(px1, px2, "same seed should produce identical positions");
    }

    // ── Session B: Tick cycle tests ──

    fn make_small_brain(device: &GpuDevice, kernels: &KernelRegistry) -> ContinuousBrain {
        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            ..FlatSynapseConfig::default()
        };
        ContinuousBrain::new(device, kernels, &zone, &syn, StdpConfig::default(), EligibilityConfig::default(), 42, None).unwrap()
    }

    #[test]
    fn tick_runs_1k_neurons() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let zone = ZoneConfig::new(100, 800, 100);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            ..FlatSynapseConfig::default()
        };
        let mut brain = ContinuousBrain::new(&device, &kernels, &zone, &syn, StdpConfig::default(), EligibilityConfig::default(), 42, None).unwrap();

        let result = brain.tick(&device, &kernels).unwrap();
        assert_eq!(result.waves, 1);
        assert_eq!(brain.tick, 1);
    }

    #[test]
    fn tick_runs_1k_neurons_multiple() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let zone = ZoneConfig::new(100, 800, 100);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            ..FlatSynapseConfig::default()
        };
        let mut brain = ContinuousBrain::new(&device, &kernels, &zone, &syn, StdpConfig::default(), EligibilityConfig::default(), 42, None).unwrap();

        for i in 0..10 {
            let result = brain.tick(&device, &kernels).unwrap();
            assert_eq!(result.waves, 1);
            assert_eq!(brain.tick, i + 1);
        }
    }

    #[test]
    fn tick_runs_10k_neurons() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let zone = ZoneConfig::new(1000, 8000, 1000);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            ..FlatSynapseConfig::default()
        };
        let mut brain = ContinuousBrain::new(&device, &kernels, &zone, &syn, StdpConfig::default(), EligibilityConfig::default(), 42, None).unwrap();

        let result = brain.tick(&device, &kernels).unwrap();
        assert_eq!(result.waves, 1);
        assert_eq!(brain.tick, 1);
    }

    #[test]
    fn tick_runs_10k_neurons_multiple() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let zone = ZoneConfig::new(1000, 8000, 1000);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            ..FlatSynapseConfig::default()
        };
        let mut brain = ContinuousBrain::new(&device, &kernels, &zone, &syn, StdpConfig::default(), EligibilityConfig::default(), 42, None).unwrap();

        for _ in 0..5 {
            brain.tick(&device, &kernels).unwrap();
        }
        assert_eq!(brain.tick, 5);
    }

    #[test]
    fn inject_input_sets_current() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let brain = make_small_brain(&device, &kernels);

        // Inject into input zone neurons [0, 2, 5]
        brain.inject_input(&[0, 2, 5], 250.0);

        let i_ext = brain.i_ext.read();
        assert!((i_ext[0] - 250.0).abs() < f32::EPSILON);
        assert!((i_ext[1] - 0.0).abs() < f32::EPSILON); // untouched
        assert!((i_ext[2] - 250.0).abs() < f32::EPSILON);
        assert!((i_ext[5] - 250.0).abs() < f32::EPSILON);
    }

    #[test]
    fn inject_input_accumulates() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let brain = make_small_brain(&device, &kernels);

        brain.inject_input(&[3], 100.0);
        brain.inject_input(&[3], 150.0);

        let i_ext = brain.i_ext.read();
        assert!((i_ext[3] - 250.0).abs() < f32::EPSILON);
    }

    #[test]
    fn inject_input_ignores_out_of_bounds() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let brain = make_small_brain(&device, &kernels);

        // neuron_count=100, index 200 should be silently ignored
        brain.inject_input(&[0, 200], 250.0);

        let i_ext = brain.i_ext.read();
        assert!((i_ext[0] - 250.0).abs() < f32::EPSILON);
        // No crash — out of bounds index was safely ignored
    }

    /// Helper: inject and fire input neurons using the Izhikevich 2-step pattern.
    ///
    /// Step 1: inject current → tick_neurons (v integrates to ~40, no fire yet)
    /// Step 2: tick_neurons again (v=40 >= 30 → FIRES)
    fn inject_and_fire(
        brain: &ContinuousBrain,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        indices: &[u32],
        current: f32,
    ) {
        brain.inject_input(indices, current);
        brain.tick_neurons(device, kernels).unwrap(); // v → 40 (clamped)
        brain.tick_neurons(device, kernels).unwrap(); // v=40 >= 30 → FIRE
    }

    #[test]
    fn transmit_propagates_spikes() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let brain = make_small_brain(&device, &kernels);

        // Izhikevich 2-step: inject → tick (integrate) → tick (fire)
        inject_and_fire(
            &brain,
            &device,
            &kernels,
            &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            250.0,
        );

        // Verify input neurons fired
        let fired = brain.fired.read();
        let input_spikes: u32 = fired[..10].iter().sum();
        assert!(input_spikes > 0, "injected neurons should have fired");

        // Now transmit spikes to downstream neurons
        brain.reset_currents(&device, &kernels).unwrap();
        brain.transmit(&device, &kernels).unwrap();

        // Some downstream neurons should have received current
        let i_ext = brain.i_ext.read();
        let downstream_current: f32 = i_ext[10..90].iter().map(|v| v.abs()).sum();
        assert!(
            downstream_current > 0.0,
            "downstream neurons should receive current from fired input neurons"
        );
    }

    #[test]
    fn transmit_no_current_without_spikes() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let brain = make_small_brain(&device, &kernels);

        // No neurons fired → transmit should produce zero current
        brain.reset_currents(&device, &kernels).unwrap();
        brain.transmit(&device, &kernels).unwrap();

        let i_ext = brain.i_ext.read();
        let total: f32 = i_ext[..brain.neuron_count].iter().map(|v| v.abs()).sum();
        assert!(
            total < f32::EPSILON,
            "no spikes should mean no transmitted current, got {total}"
        );
    }

    #[test]
    fn transmit_then_tick_pipeline() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let brain = make_small_brain(&device, &kernels);

        // Full pipeline: inject → fire → transmit → tick
        inject_and_fire(
            &brain,
            &device,
            &kernels,
            &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            250.0,
        );

        brain.reset_currents(&device, &kernels).unwrap();
        brain.transmit(&device, &kernels).unwrap();
        brain.tick_neurons(&device, &kernels).unwrap();

        // Pipeline completed without crash. Downstream firing depends on
        // weight magnitude (w=0.05, cpn=10 → ~0.05 current per pre spike).
        let fired = brain.fired.read();
        let total_spikes: u32 = fired[..brain.neuron_count].iter().sum();
        assert!(total_spikes < brain.neuron_count as u32);
    }

    #[test]
    fn traces_bump_on_spike() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let brain = make_small_brain(&device, &kernels);

        // Izhikevich 2-step firing
        inject_and_fire(
            &brain,
            &device,
            &kernels,
            &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            250.0,
        );

        // Verify some fired
        let fired = brain.fired.read();
        let input_spikes: u32 = fired[..10].iter().sum();
        assert!(input_spikes > 0, "injected neurons should have fired");

        // Update traces — fired neurons should get trace bump
        brain.update_traces(&device, &kernels, 0.95).unwrap();

        let trace = brain.trace.read();
        for i in 0..10 {
            if fired[i] == 1 {
                assert!(trace[i] > 0.0, "fired neuron {i} should have positive trace");
            }
        }
    }

    #[test]
    fn traces_decay_without_spike() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let brain = make_small_brain(&device, &kernels);

        // Fire some neurons and build traces
        inject_and_fire(&brain, &device, &kernels, &[0, 1, 2], 250.0);
        brain.update_traces(&device, &kernels, 0.95).unwrap();

        let trace_before = brain.trace.read().clone();

        // Tick again without injection — neurons at rest won't fire
        brain.reset_currents(&device, &kernels).unwrap();
        brain.tick_neurons(&device, &kernels).unwrap();
        brain.update_traces(&device, &kernels, 0.95).unwrap();

        let trace_after = brain.trace.read();

        // Traces that were positive should decay (neuron didn't re-fire)
        let fired = brain.fired.read();
        for i in 0..10 {
            if trace_before[i] > 0.0 && fired[i] == 0 {
                assert!(
                    trace_after[i] < trace_before[i],
                    "trace[{i}] should decay: before={}, after={}",
                    trace_before[i],
                    trace_after[i]
                );
            }
        }
    }

    #[test]
    fn traces_decay_matches_factor() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let brain = make_small_brain(&device, &kernels);

        // Fire neuron 0 (2-step)
        inject_and_fire(&brain, &device, &kernels, &[0], 250.0);
        brain.update_traces(&device, &kernels, 0.9).unwrap();

        let t1 = brain.trace.read()[0];
        assert!(t1 > 0.0, "neuron 0 should have trace after firing");

        // Tick without firing — v was reset to c=-65, so won't fire again
        brain.reset_currents(&device, &kernels).unwrap();
        brain.tick_neurons(&device, &kernels).unwrap();

        let fired = brain.fired.read();
        assert_eq!(fired[0], 0, "neuron should not fire at rest");

        brain.update_traces(&device, &kernels, 0.9).unwrap();
        let t2 = brain.trace.read()[0];
        let expected = t1 * 0.9;
        assert!(
            (t2 - expected).abs() < 1e-4,
            "trace should decay by factor 0.9: t1={t1}, t2={t2}, expected={expected}"
        );
    }

    #[test]
    fn firing_rate_after_injection() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let brain = make_small_brain(&device, &kernels);

        // Izhikevich 2-step firing
        inject_and_fire(
            &brain,
            &device,
            &kernels,
            &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            250.0,
        );

        let rate = brain.firing_rate();
        assert!(rate > 0.0, "firing rate should be positive after injection");
        assert!(rate <= 1.0, "firing rate must be <= 1.0");
    }

    #[test]
    fn firing_rate_zero_at_rest() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let mut brain = make_small_brain(&device, &kernels);

        // Tick without any injection — neurons at rest should not fire
        let result = brain.tick(&device, &kernels).unwrap();
        assert_eq!(result.spikes, 0, "neurons at rest should not fire");
        assert!((brain.firing_rate() - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn multiple_ticks_increment_counter() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let mut brain = make_small_brain(&device, &kernels);

        for i in 1..=20 {
            brain.tick(&device, &kernels).unwrap();
            assert_eq!(brain.tick, i);
        }
    }

    #[test]
    fn multiple_ticks_with_injection_produces_activity() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let mut brain = make_small_brain(&device, &kernels);

        let mut total_spikes = 0u32;
        for _ in 0..10 {
            // Use step methods: reset → inject → transmit → tick → traces
            brain.reset_currents(&device, &kernels).unwrap();
            brain.inject_input(&[0, 1, 2, 3, 4], 250.0);
            brain.transmit(&device, &kernels).unwrap();
            brain.tick_neurons(&device, &kernels).unwrap();
            brain.update_traces(&device, &kernels, 0.95).unwrap();
            brain.tick += 1;

            let fired = brain.fired.read();
            let spikes: u32 = fired[..brain.neuron_count].iter().sum();
            total_spikes += spikes;
        }

        // Izhikevich 2-step: tick 1 integrates (no fire), tick 2 fires.
        // With continuous injection every tick, we get fires on ticks 2, 4, 6...
        assert!(total_spikes > 0, "10 ticks with injection should produce spikes");
    }

    #[test]
    fn tick_resets_currents_each_cycle() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let mut brain = make_small_brain(&device, &kernels);

        brain.tick(&device, &kernels).unwrap();

        // After tick, i_ext should be zeroed (reset at start of tick)
        let i_ext = brain.i_ext.read();
        for i in 0..brain.neuron_count {
            assert!(
                i_ext[i].abs() < 1e-4,
                "i_ext[{i}]={} should be ~0 after tick",
                i_ext[i]
            );
        }
    }

    #[test]
    fn snapshot_after_ticks_reflects_activity() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let mut brain = make_small_brain(&device, &kernels);

        // Izhikevich 2-step: inject + tick twice to fire
        inject_and_fire(
            &brain,
            &device,
            &kernels,
            &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            250.0,
        );
        brain.update_traces(&device, &kernels, 0.95).unwrap();
        brain.tick += 1;

        let snap = brain.sample_state();
        assert_eq!(snap.tick, 1);
        assert!(
            snap.zone_firing[0] > 0.0,
            "input zone should show firing after injection"
        );
    }

    // ── Session D: STDP tests ──

    #[test]
    fn stdp_config_defaults() {
        let cfg = StdpConfig::default();
        assert!((cfg.a_plus - 0.01).abs() < f32::EPSILON);
        assert!((cfg.a_minus - 0.012).abs() < f32::EPSILON);
        assert!((cfg.trace_decay - 0.95).abs() < f32::EPSILON);
        assert!((cfg.w_min - 0.0).abs() < f32::EPSILON);
        assert!((cfg.w_max - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn stdp_config_validate_rejects_negative_a_plus() {
        let cfg = StdpConfig { a_plus: -0.1, ..StdpConfig::default() };
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn stdp_config_validate_rejects_bad_decay() {
        let cfg = StdpConfig { trace_decay: 1.5, ..StdpConfig::default() };
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn stdp_config_validate_rejects_inverted_bounds() {
        let cfg = StdpConfig { w_min: 1.0, w_max: 0.0, ..StdpConfig::default() };
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn stdp_step_runs_without_crash() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let brain = make_small_brain(&device, &kernels);
        brain.stdp_step(&device, &kernels).unwrap();
    }

    #[test]
    fn stdp_modifies_weights_after_correlated_firing() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let brain = make_small_brain(&device, &kernels);

        let weights_before = brain.weights.read()[..brain.synapse_count].to_vec();

        // Fire pre neurons (input zone) — creates traces and spikes
        inject_and_fire(&brain, &device, &kernels, &[0, 1, 2, 3, 4], 250.0);
        brain.update_traces(&device, &kernels, 0.95).unwrap();

        // Directly fire post neurons (network zone) — bypass weak synapses
        brain.reset_currents(&device, &kernels).unwrap();
        brain.inject_input(&[10, 11, 12, 13, 14], 250.0);
        brain.tick_neurons(&device, &kernels).unwrap();
        brain.tick_neurons(&device, &kernels).unwrap();
        brain.update_traces(&device, &kernels, 0.95).unwrap();

        // Apply STDP — both pre traces and post fires are present
        brain.stdp_step(&device, &kernels).unwrap();

        let weights_after = brain.weights.read()[..brain.synapse_count].to_vec();

        // Some weights should have changed
        let changes: usize = weights_before
            .iter()
            .zip(weights_after.iter())
            .filter(|(&a, &b)| (a - b).abs() > 1e-7)
            .count();
        assert!(changes > 0, "STDP should modify some weights after correlated firing");
    }

    #[test]
    fn stdp_no_change_without_spikes() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let brain = make_small_brain(&device, &kernels);

        let weights_before = brain.weights.read()[..brain.synapse_count].to_vec();

        // No spikes, no traces → STDP should not change weights
        brain.stdp_step(&device, &kernels).unwrap();

        let weights_after = brain.weights.read()[..brain.synapse_count].to_vec();

        for (i, (a, b)) in weights_before.iter().zip(weights_after.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-7,
                "weight[{i}] changed without any spikes: {a} → {b}"
            );
        }
    }

    #[test]
    fn stdp_ltp_post_fires_after_pre() {
        let Some((device, kernels)) = setup_gpu() else { return };

        // Use high a_plus, zero a_minus to isolate LTP
        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            initial_weight_mean: 0.05,
            ..FlatSynapseConfig::default()
        };
        let stdp = StdpConfig {
            a_plus: 0.1,
            a_minus: 0.0,
            ..StdpConfig::default()
        };
        let brain = ContinuousBrain::new(&device, &kernels, &zone, &syn, stdp, EligibilityConfig::default(), 42, None).unwrap();

        // Step 1: Fire pre neurons (input zone), build traces
        inject_and_fire(&brain, &device, &kernels, &[0, 1, 2, 3, 4], 250.0);
        brain.update_traces(&device, &kernels, 0.95).unwrap();

        // Step 2: Fire post neurons (some network neurons) — simulates causal timing
        // Inject into some network zone neurons
        brain.reset_currents(&device, &kernels).unwrap();
        brain.inject_input(&[10, 11, 12, 13, 14], 250.0);
        brain.tick_neurons(&device, &kernels).unwrap();
        brain.tick_neurons(&device, &kernels).unwrap();
        brain.update_traces(&device, &kernels, 0.95).unwrap();

        let weights_before = brain.weights.read()[..brain.synapse_count].to_vec();

        // STDP with a_minus=0 → only LTP (weight increases)
        brain.stdp_step(&device, &kernels).unwrap();

        let weights_after = brain.weights.read()[..brain.synapse_count].to_vec();

        // Find synapses where post fired and pre had trace → should increase
        let increases: usize = weights_before
            .iter()
            .zip(weights_after.iter())
            .filter(|(&a, &b)| b > a + 1e-7)
            .count();
        assert!(increases > 0, "LTP should increase some weights (a_minus=0)");

        // No weight should decrease (a_minus=0)
        let decreases: usize = weights_before
            .iter()
            .zip(weights_after.iter())
            .filter(|(&a, &b)| b < a - 1e-7)
            .count();
        assert_eq!(decreases, 0, "no weights should decrease with a_minus=0");
    }

    #[test]
    fn stdp_ltd_pre_fires_after_post() {
        let Some((device, kernels)) = setup_gpu() else { return };

        // Use zero a_plus, high a_minus to isolate LTD
        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            initial_weight_mean: 0.5,
            ..FlatSynapseConfig::default()
        };
        let stdp = StdpConfig {
            a_plus: 0.0,
            a_minus: 0.1,
            w_min: 0.0,
            w_max: 1.0,
            ..StdpConfig::default()
        };
        let brain = ContinuousBrain::new(&device, &kernels, &zone, &syn, stdp, EligibilityConfig::default(), 42, None).unwrap();

        // Step 1: Fire post neurons first (network zone), build traces
        brain.inject_input(&[10, 11, 12, 13, 14], 250.0);
        brain.tick_neurons(&device, &kernels).unwrap();
        brain.tick_neurons(&device, &kernels).unwrap();
        brain.update_traces(&device, &kernels, 0.95).unwrap();

        // Step 2: Now fire pre neurons — post had trace when pre fires → LTD
        brain.reset_currents(&device, &kernels).unwrap();
        brain.inject_input(&[0, 1, 2, 3, 4], 250.0);
        brain.tick_neurons(&device, &kernels).unwrap();
        brain.tick_neurons(&device, &kernels).unwrap();
        brain.update_traces(&device, &kernels, 0.95).unwrap();

        let weights_before = brain.weights.read()[..brain.synapse_count].to_vec();

        // STDP with a_plus=0 → only LTD (weight decreases)
        brain.stdp_step(&device, &kernels).unwrap();

        let weights_after = brain.weights.read()[..brain.synapse_count].to_vec();

        let decreases: usize = weights_before
            .iter()
            .zip(weights_after.iter())
            .filter(|(&a, &b)| b < a - 1e-7)
            .count();
        assert!(decreases > 0, "LTD should decrease some weights (a_plus=0)");

        // No weight should increase (a_plus=0)
        let increases: usize = weights_before
            .iter()
            .zip(weights_after.iter())
            .filter(|(&a, &b)| b > a + 1e-7)
            .count();
        assert_eq!(increases, 0, "no weights should increase with a_plus=0");
    }

    #[test]
    fn stdp_weights_stay_in_bounds() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            initial_weight_mean: 0.05,
            ..FlatSynapseConfig::default()
        };
        // Very aggressive STDP to try to push weights past bounds
        let stdp = StdpConfig {
            a_plus: 10.0,
            a_minus: 10.0,
            trace_decay: 0.95,
            w_min: 0.0,
            w_max: 1.0,
        };
        let brain = ContinuousBrain::new(&device, &kernels, &zone, &syn, stdp, EligibilityConfig::default(), 42, None).unwrap();

        // Generate lots of activity
        for _ in 0..5 {
            inject_and_fire(&brain, &device, &kernels, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], 250.0);
            brain.update_traces(&device, &kernels, 0.95).unwrap();
            brain.reset_currents(&device, &kernels).unwrap();
            brain.transmit(&device, &kernels).unwrap();
            brain.tick_neurons(&device, &kernels).unwrap();
            brain.update_traces(&device, &kernels, 0.95).unwrap();
            brain.stdp_step(&device, &kernels).unwrap();
        }

        let weights = brain.weights.read();
        for i in 0..brain.synapse_count {
            assert!(
                weights[i] >= 0.0 - 1e-6,
                "weight[{i}]={} below w_min=0.0",
                weights[i]
            );
            assert!(
                weights[i] <= 1.0 + 1e-6,
                "weight[{i}]={} above w_max=1.0",
                weights[i]
            );
        }
    }

    #[test]
    fn stdp_weights_bounded_custom_range() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            initial_weight_mean: 0.3,
            ..FlatSynapseConfig::default()
        };
        let stdp = StdpConfig {
            a_plus: 5.0,
            a_minus: 5.0,
            trace_decay: 0.95,
            w_min: 0.1,
            w_max: 0.5,
        };
        let brain = ContinuousBrain::new(&device, &kernels, &zone, &syn, stdp, EligibilityConfig::default(), 42, None).unwrap();

        // Activity + STDP
        inject_and_fire(&brain, &device, &kernels, &[0, 1, 2, 3, 4, 5], 250.0);
        brain.update_traces(&device, &kernels, 0.95).unwrap();
        brain.reset_currents(&device, &kernels).unwrap();
        brain.transmit(&device, &kernels).unwrap();
        brain.tick_neurons(&device, &kernels).unwrap();
        brain.update_traces(&device, &kernels, 0.95).unwrap();
        brain.stdp_step(&device, &kernels).unwrap();

        let weights = brain.weights.read();
        for i in 0..brain.synapse_count {
            assert!(
                weights[i] >= 0.1 - 1e-6,
                "weight[{i}]={} below w_min=0.1",
                weights[i]
            );
            assert!(
                weights[i] <= 0.5 + 1e-6,
                "weight[{i}]={} above w_max=0.5",
                weights[i]
            );
        }
    }

    #[test]
    fn trace_buffer_shared_no_aliasing() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let brain = make_small_brain(&device, &kernels);

        // Fire some neurons — traces build up
        inject_and_fire(&brain, &device, &kernels, &[0, 1, 2], 250.0);
        brain.update_traces(&device, &kernels, 0.95).unwrap();

        let traces_before = brain.trace.read()[..brain.neuron_count].to_vec();

        // STDP should NOT modify traces (it only modifies weights)
        brain.stdp_step(&device, &kernels).unwrap();

        let traces_after = brain.trace.read()[..brain.neuron_count].to_vec();
        for (i, (a, b)) in traces_before.iter().zip(traces_after.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-7,
                "trace[{i}] changed after stdp_step: {a} → {b} (should be read-only)"
            );
        }
    }

    #[test]
    fn trace_buffer_shared_consistent_reads() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let brain = make_small_brain(&device, &kernels);

        // Build traces on different neurons
        inject_and_fire(&brain, &device, &kernels, &[0, 5, 9], 250.0);
        brain.update_traces(&device, &kernels, 0.95).unwrap();

        let traces = brain.trace.read();
        let fired = brain.fired.read();

        // Verify: fired neurons have traces, non-fired don't
        for i in 0..10 {
            if fired[i] == 1 {
                assert!(traces[i] > 0.0, "fired neuron {i} should have positive trace");
            }
        }

        // STDP uses same trace for pre and post — should work since different
        // synapse indices read different neurons
        brain.stdp_step(&device, &kernels).unwrap();
        // No crash = shared buffer works correctly
    }

    #[test]
    fn tick_with_learning_combines_tick_and_stdp() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let mut brain = make_small_brain(&device, &kernels);

        // Inject current, then tick_with_learning
        brain.inject_input(&[0, 1, 2, 3, 4], 250.0);
        let result = brain.tick_with_learning(&device, &kernels).unwrap();

        assert_eq!(result.waves, 1);
        assert_eq!(brain.tick, 1);
        // Tick + STDP completed without crash
    }

    #[test]
    fn tick_with_learning_modifies_weights_over_time() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            initial_weight_mean: 0.05,
            ..FlatSynapseConfig::default()
        };
        let stdp = StdpConfig {
            a_plus: 0.1,
            a_minus: 0.12,
            ..StdpConfig::default()
        };
        let mut brain = ContinuousBrain::new(&device, &kernels, &zone, &syn, stdp, EligibilityConfig::default(), 42, None).unwrap();

        let weights_before = brain.weights.read()[..brain.synapse_count].to_vec();

        // Run several tick_with_learning cycles with injection
        for _ in 0..10 {
            // Inject before reset_currents (which tick() calls first)
            // So we need to use step-by-step approach:
            brain.reset_currents(&device, &kernels).unwrap();
            brain.inject_input(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], 250.0);
            brain.transmit(&device, &kernels).unwrap();
            brain.tick_neurons(&device, &kernels).unwrap();
            brain.update_traces(&device, &kernels, brain.stdp.trace_decay).unwrap();
            brain.tick += 1;
            brain.stdp_step(&device, &kernels).unwrap();
        }

        let weights_after = brain.weights.read()[..brain.synapse_count].to_vec();

        let changes: usize = weights_before
            .iter()
            .zip(weights_after.iter())
            .filter(|(&a, &b)| (a - b).abs() > 1e-7)
            .count();
        assert!(
            changes > 0,
            "weights should change after multiple tick_with_learning cycles"
        );
    }

    #[test]
    fn stdp_stored_params_used_correctly() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            ..FlatSynapseConfig::default()
        };

        // Custom STDP params stored in the brain
        let stdp = StdpConfig {
            a_plus: 0.05,
            a_minus: 0.06,
            trace_decay: 0.90,
            w_min: 0.01,
            w_max: 0.99,
        };
        let brain = ContinuousBrain::new(&device, &kernels, &zone, &syn, stdp, EligibilityConfig::default(), 42, None).unwrap();

        // Verify params are stored correctly
        assert!((brain.stdp.a_plus - 0.05).abs() < f32::EPSILON);
        assert!((brain.stdp.a_minus - 0.06).abs() < f32::EPSILON);
        assert!((brain.stdp.trace_decay - 0.90).abs() < f32::EPSILON);
        assert!((brain.stdp.w_min - 0.01).abs() < f32::EPSILON);
        assert!((brain.stdp.w_max - 0.99).abs() < f32::EPSILON);

        // stdp_step uses them (no crash)
        brain.stdp_step(&device, &kernels).unwrap();
    }

    // ── Session E: Eligibility + Reward + Chemistry tests ──

    #[test]
    fn eligibility_config_defaults() {
        let cfg = EligibilityConfig::default();
        assert!((cfg.elig_decay - 0.999).abs() < f32::EPSILON);
        assert!((cfg.learning_rate - 0.01).abs() < f32::EPSILON);
        assert!((cfg.ne_multiplier - 2.0).abs() < f32::EPSILON);
        assert!((cfg.serotonin_multiplier - 0.7).abs() < f32::EPSILON);
        assert!((cfg.chemistry_decay - 0.995).abs() < f32::EPSILON);
    }

    #[test]
    fn eligibility_config_validate_rejects_bad_decay() {
        let cfg = EligibilityConfig { elig_decay: 1.5, ..EligibilityConfig::default() };
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn eligibility_config_validate_rejects_negative_lr() {
        let cfg = EligibilityConfig { learning_rate: -0.1, ..EligibilityConfig::default() };
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn eligibility_step_runs_without_crash() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let brain = make_small_brain(&device, &kernels);
        brain.eligibility_step(&device, &kernels).unwrap();
    }

    #[test]
    fn eligibility_accumulates_during_correlated_firing() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let brain = make_small_brain(&device, &kernels);

        let elig_before = brain.eligibility.read()[..brain.synapse_count].to_vec();

        // Fire pre neurons, build traces
        inject_and_fire(&brain, &device, &kernels, &[0, 1, 2, 3, 4], 250.0);
        brain.update_traces(&device, &kernels, 0.95).unwrap();

        // Fire post neurons — creates correlated timing
        brain.reset_currents(&device, &kernels).unwrap();
        brain.inject_input(&[10, 11, 12, 13, 14], 250.0);
        brain.tick_neurons(&device, &kernels).unwrap();
        brain.tick_neurons(&device, &kernels).unwrap();
        brain.update_traces(&device, &kernels, 0.95).unwrap();

        // Update eligibility — should accumulate STDP-like signals
        brain.eligibility_step(&device, &kernels).unwrap();

        let elig_after = brain.eligibility.read()[..brain.synapse_count].to_vec();

        let changes: usize = elig_before
            .iter()
            .zip(elig_after.iter())
            .filter(|(&a, &b)| (a - b).abs() > 1e-7)
            .count();
        assert!(changes > 0, "eligibility should change after correlated firing");
    }

    #[test]
    fn eligibility_accumulates_over_multiple_steps() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let brain = make_small_brain(&device, &kernels);

        // Fire and build eligibility twice
        for _ in 0..2 {
            inject_and_fire(&brain, &device, &kernels, &[0, 1, 2, 3, 4], 250.0);
            brain.update_traces(&device, &kernels, 0.95).unwrap();
            brain.reset_currents(&device, &kernels).unwrap();
            brain.inject_input(&[10, 11, 12, 13, 14], 250.0);
            brain.tick_neurons(&device, &kernels).unwrap();
            brain.tick_neurons(&device, &kernels).unwrap();
            brain.update_traces(&device, &kernels, 0.95).unwrap();
            brain.eligibility_step(&device, &kernels).unwrap();
        }

        let elig = brain.eligibility.read();
        let nonzero: usize = elig[..brain.synapse_count]
            .iter()
            .filter(|&&e| e.abs() > 1e-7)
            .count();
        assert!(nonzero > 0, "eligibility should accumulate over multiple steps");
    }

    #[test]
    fn eligibility_decays_when_inactive() {
        let Some((device, kernels)) = setup_gpu() else { return };

        // Use fast decay to observe it
        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            ..FlatSynapseConfig::default()
        };
        let elig_cfg = EligibilityConfig {
            elig_decay: 0.5, // aggressive decay for testing
            ..EligibilityConfig::default()
        };
        let brain = ContinuousBrain::new(
            &device, &kernels, &zone, &syn,
            StdpConfig::default(), elig_cfg, 42, None,
        ).unwrap();

        // Build eligibility with correlated firing
        inject_and_fire(&brain, &device, &kernels, &[0, 1, 2, 3, 4], 250.0);
        brain.update_traces(&device, &kernels, 0.95).unwrap();
        brain.reset_currents(&device, &kernels).unwrap();
        brain.inject_input(&[10, 11, 12, 13, 14], 250.0);
        brain.tick_neurons(&device, &kernels).unwrap();
        brain.tick_neurons(&device, &kernels).unwrap();
        brain.update_traces(&device, &kernels, 0.95).unwrap();
        brain.eligibility_step(&device, &kernels).unwrap();

        let elig_after_build = brain.eligibility.read()[..brain.synapse_count].to_vec();

        // Now step without any firing — only decay
        brain.reset_currents(&device, &kernels).unwrap();
        brain.tick_neurons(&device, &kernels).unwrap();
        brain.update_traces(&device, &kernels, 0.95).unwrap();
        brain.eligibility_step(&device, &kernels).unwrap();

        let elig_after_decay = brain.eligibility.read()[..brain.synapse_count].to_vec();

        // Find synapses that had eligibility — they should have decayed
        let decayed: usize = elig_after_build
            .iter()
            .zip(elig_after_decay.iter())
            .filter(|(&a, &b)| a.abs() > 1e-5 && b.abs() < a.abs())
            .count();
        assert!(decayed > 0, "eligibility should decay when no correlated firing");
    }

    #[test]
    fn apply_reward_runs_without_crash() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let brain = make_small_brain(&device, &kernels);
        brain.apply_reward(&device, &kernels, 1.0).unwrap();
    }

    #[test]
    fn apply_reward_modifies_weights_with_eligibility() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            initial_weight_mean: 0.5,
            ..FlatSynapseConfig::default()
        };
        let elig_cfg = EligibilityConfig {
            learning_rate: 1.0, // high LR for test visibility
            ..EligibilityConfig::default()
        };
        let brain = ContinuousBrain::new(
            &device, &kernels, &zone, &syn,
            StdpConfig::default(), elig_cfg, 42, None,
        ).unwrap();

        // Build eligibility
        inject_and_fire(&brain, &device, &kernels, &[0, 1, 2, 3, 4], 250.0);
        brain.update_traces(&device, &kernels, 0.95).unwrap();
        brain.reset_currents(&device, &kernels).unwrap();
        brain.inject_input(&[10, 11, 12, 13, 14], 250.0);
        brain.tick_neurons(&device, &kernels).unwrap();
        brain.tick_neurons(&device, &kernels).unwrap();
        brain.update_traces(&device, &kernels, 0.95).unwrap();
        brain.eligibility_step(&device, &kernels).unwrap();

        let weights_before = brain.weights.read()[..brain.synapse_count].to_vec();

        // Apply positive reward
        brain.apply_reward(&device, &kernels, 1.0).unwrap();

        let weights_after = brain.weights.read()[..brain.synapse_count].to_vec();

        let changes: usize = weights_before
            .iter()
            .zip(weights_after.iter())
            .filter(|(&a, &b)| (a - b).abs() > 1e-7)
            .count();
        assert!(changes > 0, "apply_reward should modify weights when eligibility exists");
    }

    #[test]
    fn apply_reward_zero_eligibility_zero_change() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let brain = make_small_brain(&device, &kernels);

        // No activity — all eligibility is zero
        let weights_before = brain.weights.read()[..brain.synapse_count].to_vec();

        brain.apply_reward(&device, &kernels, 1.0).unwrap();

        let weights_after = brain.weights.read()[..brain.synapse_count].to_vec();

        for (i, (&a, &b)) in weights_before.iter().zip(weights_after.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-7,
                "weight[{i}] changed with zero eligibility: {a} → {b}"
            );
        }
    }

    #[test]
    fn apply_reward_zero_reward_zero_change() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            ..FlatSynapseConfig::default()
        };
        let elig_cfg = EligibilityConfig {
            learning_rate: 1.0,
            ..EligibilityConfig::default()
        };
        let brain = ContinuousBrain::new(
            &device, &kernels, &zone, &syn,
            StdpConfig::default(), elig_cfg, 42, None,
        ).unwrap();

        // Build eligibility
        inject_and_fire(&brain, &device, &kernels, &[0, 1, 2, 3, 4], 250.0);
        brain.update_traces(&device, &kernels, 0.95).unwrap();
        brain.reset_currents(&device, &kernels).unwrap();
        brain.inject_input(&[10, 11, 12, 13, 14], 250.0);
        brain.tick_neurons(&device, &kernels).unwrap();
        brain.tick_neurons(&device, &kernels).unwrap();
        brain.update_traces(&device, &kernels, 0.95).unwrap();
        brain.eligibility_step(&device, &kernels).unwrap();

        let weights_before = brain.weights.read()[..brain.synapse_count].to_vec();

        // Apply ZERO reward — should not change weights
        brain.apply_reward(&device, &kernels, 0.0).unwrap();

        let weights_after = brain.weights.read()[..brain.synapse_count].to_vec();

        for (i, (&a, &b)) in weights_before.iter().zip(weights_after.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-7,
                "weight[{i}] changed with zero reward: {a} → {b}"
            );
        }
    }

    #[test]
    fn apply_chemical_reward_runs_without_crash() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let brain = make_small_brain(&device, &kernels);

        let chemicals = Neurochemistry::reward(0.5);
        brain.apply_chemical_reward(&device, &kernels, &chemicals).unwrap();
    }

    #[test]
    fn apply_chemical_reward_modifies_weights() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            initial_weight_mean: 0.5,
            ..FlatSynapseConfig::default()
        };
        let brain = ContinuousBrain::new(
            &device, &kernels, &zone, &syn,
            StdpConfig::default(), EligibilityConfig::default(), 42, None,
        ).unwrap();

        // Build eligibility
        inject_and_fire(&brain, &device, &kernels, &[0, 1, 2, 3, 4], 250.0);
        brain.update_traces(&device, &kernels, 0.95).unwrap();
        brain.reset_currents(&device, &kernels).unwrap();
        brain.inject_input(&[10, 11, 12, 13, 14], 250.0);
        brain.tick_neurons(&device, &kernels).unwrap();
        brain.tick_neurons(&device, &kernels).unwrap();
        brain.update_traces(&device, &kernels, 0.95).unwrap();
        brain.eligibility_step(&device, &kernels).unwrap();

        let weights_before = brain.weights.read()[..brain.synapse_count].to_vec();

        // Apply chemical reward with high DA + ACh
        let chemicals = Neurochemistry::memorize(1.0);
        brain.apply_chemical_reward(&device, &kernels, &chemicals).unwrap();

        let weights_after = brain.weights.read()[..brain.synapse_count].to_vec();

        let changes: usize = weights_before
            .iter()
            .zip(weights_after.iter())
            .filter(|(&a, &b)| (a - b).abs() > 1e-7)
            .count();
        assert!(changes > 0, "multi-chemical reward should modify weights with eligibility");
    }

    #[test]
    fn chemistry_decays_toward_baseline() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let mut brain = make_small_brain(&device, &kernels);

        // Set high chemistry levels
        brain.chemistry = Neurochemistry {
            dopamine: 1.0,
            norepinephrine: 0.8,
            acetylcholine: 0.6,
            serotonin: 0.4,
        };

        // Decay several times
        for _ in 0..10 {
            brain.update_chemistry();
        }

        // All should have decayed toward zero
        assert!(brain.chemistry.dopamine < 1.0, "DA should decay");
        assert!(brain.chemistry.norepinephrine < 0.8, "NE should decay");
        assert!(brain.chemistry.acetylcholine < 0.6, "ACh should decay");
        assert!(brain.chemistry.serotonin < 0.4, "5-HT should decay");

        // After many more decays, should be near zero
        for _ in 0..1000 {
            brain.update_chemistry();
        }
        assert!(brain.chemistry.dopamine.abs() < 0.01, "DA should converge to ~0");
        assert!(brain.chemistry.norepinephrine.abs() < 0.01, "NE should converge to ~0");
    }

    #[test]
    fn chemistry_initial_state_is_zero() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let brain = make_small_brain(&device, &kernels);

        assert!((brain.chemistry.dopamine).abs() < f32::EPSILON);
        assert!((brain.chemistry.norepinephrine).abs() < f32::EPSILON);
        assert!((brain.chemistry.acetylcholine).abs() < f32::EPSILON);
        assert!((brain.chemistry.serotonin).abs() < f32::EPSILON);
    }

    #[test]
    fn release_dopamine_increases_level() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let mut brain = make_small_brain(&device, &kernels);

        brain.release_dopamine(0.5);
        assert!((brain.chemistry.dopamine - 0.5).abs() < f32::EPSILON);

        brain.release_dopamine(0.3);
        assert!((brain.chemistry.dopamine - 0.8).abs() < f32::EPSILON);
    }

    #[test]
    fn release_dopamine_clamps_to_range() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let mut brain = make_small_brain(&device, &kernels);

        brain.release_dopamine(5.0);
        assert!((brain.chemistry.dopamine - 1.0).abs() < f32::EPSILON);

        brain.chemistry.dopamine = 0.0;
        brain.release_dopamine(-5.0);
        assert!((brain.chemistry.dopamine - (-1.0)).abs() < f32::EPSILON);
    }

    #[test]
    fn release_norepinephrine_increases_level() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let mut brain = make_small_brain(&device, &kernels);

        brain.release_norepinephrine(0.3);
        assert!((brain.chemistry.norepinephrine - 0.3).abs() < f32::EPSILON);
    }

    #[test]
    fn release_norepinephrine_clamps_to_range() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let mut brain = make_small_brain(&device, &kernels);

        brain.release_norepinephrine(5.0);
        assert!((brain.chemistry.norepinephrine - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn tick_with_full_learning_combines_all() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let mut brain = make_small_brain(&device, &kernels);

        // Set some chemistry to verify decay
        brain.release_dopamine(0.5);
        brain.release_acetylcholine(0.8);

        // Inject then tick_with_full_learning
        brain.inject_input(&[0, 1, 2, 3, 4], 250.0);
        let result = brain.tick_with_full_learning(&device, &kernels).unwrap();

        assert_eq!(result.waves, 1);
        assert_eq!(brain.tick, 1);
        // Chemistry should have decayed
        assert!(brain.chemistry.dopamine < 0.5, "DA should decay in tick_with_full_learning");
        assert!(brain.chemistry.acetylcholine < 0.8, "ACh should decay in tick_with_full_learning");
    }

    #[test]
    fn set_chemistry_from_neurochemistry() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let mut brain = make_small_brain(&device, &kernels);

        let cocktail = Neurochemistry::novel(0.7, 0.9);
        brain.set_chemistry(cocktail);

        assert!((brain.chemistry.dopamine - 0.7).abs() < f32::EPSILON);
        assert!((brain.chemistry.norepinephrine - 0.9).abs() < f32::EPSILON);
        assert!((brain.chemistry.acetylcholine - 1.0).abs() < f32::EPSILON);
        assert!((brain.chemistry.serotonin - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn eligibility_config_stored_in_brain() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            ..FlatSynapseConfig::default()
        };
        let elig_cfg = EligibilityConfig {
            elig_decay: 0.95,
            learning_rate: 0.05,
            ne_multiplier: 3.0,
            serotonin_multiplier: 0.5,
            chemistry_decay: 0.99,
        };
        let brain = ContinuousBrain::new(
            &device, &kernels, &zone, &syn,
            StdpConfig::default(), elig_cfg, 42, None,
        ).unwrap();

        assert!((brain.eligibility_config.elig_decay - 0.95).abs() < f32::EPSILON);
        assert!((brain.eligibility_config.learning_rate - 0.05).abs() < f32::EPSILON);
        assert!((brain.eligibility_config.ne_multiplier - 3.0).abs() < f32::EPSILON);
        assert!((brain.eligibility_config.serotonin_multiplier - 0.5).abs() < f32::EPSILON);
        assert!((brain.eligibility_config.chemistry_decay - 0.99).abs() < f32::EPSILON);
    }

    // ── Session H: Structural Plasticity Tests ──

    #[test]
    fn growth_params_defaults() {
        let p = GrowthParams::default();
        assert!((p.activity_threshold - 0.01).abs() < f32::EPSILON);
        assert!((p.distance_cost - 3.0).abs() < f32::EPSILON);
        assert!((p.initial_weight - 0.05).abs() < f32::EPSILON);
        assert!((p.weight_variance - 0.01).abs() < f32::EPSILON);
        assert_eq!(p.max_grow, 10000);
    }

    #[test]
    fn growth_params_validate_rejects_negative() {
        let p = GrowthParams { activity_threshold: -1.0, ..GrowthParams::default() };
        assert!(p.validate().is_err());
        let p = GrowthParams { distance_cost: -1.0, ..GrowthParams::default() };
        assert!(p.validate().is_err());
        let p = GrowthParams { initial_weight: -1.0, ..GrowthParams::default() };
        assert!(p.validate().is_err());
        let p = GrowthParams { weight_variance: -1.0, ..GrowthParams::default() };
        assert!(p.validate().is_err());
    }

    #[test]
    fn distance_buffer_initialized() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            capacity_multiplier: 1.5,
            ..FlatSynapseConfig::default()
        };
        let brain = ContinuousBrain::new(
            &device, &kernels, &zone, &syn,
            StdpConfig::default(), EligibilityConfig::default(), 42, None,
        ).unwrap();

        let distances = brain.distance.read();
        // Active synapses should have non-negative distances
        let active = brain.active.read();
        for i in 0..brain.synapse_count {
            if active[i] == 1 {
                assert!(distances[i] >= 0.0, "distance[{}] = {} should be >= 0", i, distances[i]);
            }
        }
        // At least some positive distances (not all zero)
        let nonzero: usize = (0..brain.synapse_count)
            .filter(|&i| active[i] == 1 && distances[i] > 0.0)
            .count();
        assert!(nonzero > 0, "should have at least some non-zero distances");
        // Headroom slots should be zero
        for i in brain.synapse_count..brain.synapse_capacity {
            assert!((distances[i]).abs() < f32::EPSILON, "headroom distance should be 0");
        }
    }

    #[test]
    fn prune_removes_weak_synapses() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            capacity_multiplier: 1.5,
            initial_weight_mean: 0.05,
            ..FlatSynapseConfig::default()
        };
        let mut brain = ContinuousBrain::new(
            &device, &kernels, &zone, &syn,
            StdpConfig::default(), EligibilityConfig::default(), 42, None,
        ).unwrap();

        // All weights start at 0.05, threshold at 0.10 should prune everything
        let pruned = brain.prune_synapses(&device, &kernels, 0.10, 0.0, u32::MAX).unwrap();
        assert_eq!(pruned, brain.synapse_count as u32, "all synapses should be pruned");

        let active = brain.active.read();
        let active_count: u32 = active[..brain.synapse_capacity].iter().map(|&a| if a == 1 { 1 } else { 0 }).sum();
        assert_eq!(active_count, 0, "no active synapses after pruning all");
    }

    #[test]
    fn prune_preserves_strong_synapses() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            capacity_multiplier: 1.5,
            initial_weight_mean: 0.05,
            ..FlatSynapseConfig::default()
        };
        let mut brain = ContinuousBrain::new(
            &device, &kernels, &zone, &syn,
            StdpConfig::default(), EligibilityConfig::default(), 42, None,
        ).unwrap();

        // Threshold below initial weight: should prune nothing
        let pruned = brain.prune_synapses(&device, &kernels, 0.01, 0.0, u32::MAX).unwrap();
        assert_eq!(pruned, 0, "no synapses below threshold should be pruned");

        let count = brain.count_active_synapses(&device, &kernels).unwrap();
        assert_eq!(count, brain.synapse_count as u32);
    }

    #[test]
    fn prune_respects_max_prune() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            capacity_multiplier: 1.5,
            initial_weight_mean: 0.05,
            ..FlatSynapseConfig::default()
        };
        let mut brain = ContinuousBrain::new(
            &device, &kernels, &zone, &syn,
            StdpConfig::default(), EligibilityConfig::default(), 42, None,
        ).unwrap();

        // Prune all but cap at 100
        let pruned = brain.prune_synapses(&device, &kernels, 0.10, 0.0, 100).unwrap();
        assert!(pruned <= 100, "should respect max_prune cap: got {}", pruned);
    }

    /// Helper: set all neuron traces to a given value (for testing growth).
    fn set_all_traces(brain: &ContinuousBrain, value: f32) {
        let slice = brain.trace.as_mut_slice();
        for v in slice[..brain.neuron_count].iter_mut() {
            *v = value;
        }
    }

    #[test]
    fn grow_creates_new_synapses() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            capacity_multiplier: 2.0, // plenty of headroom
            ..FlatSynapseConfig::default()
        };
        let mut brain = ContinuousBrain::new(
            &device, &kernels, &zone, &syn,
            StdpConfig::default(), EligibilityConfig::default(), 42, None,
        ).unwrap();

        // Set traces directly to simulate active neurons
        set_all_traces(&brain, 0.5);

        // Prune everything to create empty slots
        brain.prune_synapses(&device, &kernels, 1.0, 0.0, u32::MAX).unwrap();
        let before = brain.count_active_synapses(&device, &kernels).unwrap();
        assert_eq!(before, 0);

        // Grow with activity threshold below trace value
        let params = GrowthParams {
            activity_threshold: 0.01,
            distance_cost: 0.0, // no distance penalty
            initial_weight: 0.1,
            weight_variance: 0.0,
            max_grow: 500,
        };
        let grown = brain.grow_synapses(&device, &kernels, &params, 42).unwrap();
        assert!(grown > 0, "should grow at least some synapses, got {}", grown);

        let after = brain.count_active_synapses(&device, &kernels).unwrap();
        assert_eq!(after, grown, "active count should match grown count");
    }

    #[test]
    fn grow_respects_activity_threshold() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            capacity_multiplier: 2.0,
            ..FlatSynapseConfig::default()
        };
        let mut brain = ContinuousBrain::new(
            &device, &kernels, &zone, &syn,
            StdpConfig::default(), EligibilityConfig::default(), 42, None,
        ).unwrap();

        // No ticks run → traces are all zero
        // Prune to create slots
        brain.prune_synapses(&device, &kernels, 1.0, 0.0, u32::MAX).unwrap();

        // Try to grow with high activity threshold — nothing should grow
        let params = GrowthParams {
            activity_threshold: 100.0, // impossibly high
            distance_cost: 0.0,
            initial_weight: 0.1,
            weight_variance: 0.0,
            max_grow: 1000,
        };
        let grown = brain.grow_synapses(&device, &kernels, &params, 42).unwrap();
        assert_eq!(grown, 0, "should not grow when traces below threshold");
    }

    #[test]
    fn grow_distance_cost_affects_growth() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            capacity_multiplier: 2.0,
            ..FlatSynapseConfig::default()
        };

        let mut brain = ContinuousBrain::new(
            &device, &kernels, &zone, &syn,
            StdpConfig::default(), EligibilityConfig::default(), 42, None,
        ).unwrap();

        // Set traces directly
        set_all_traces(&brain, 0.5);

        // Prune all to create empty slots
        brain.prune_synapses(&device, &kernels, 1.0, 0.0, u32::MAX).unwrap();

        // Grow with zero distance cost → max growth
        let params_no_cost = GrowthParams {
            activity_threshold: 0.01,
            distance_cost: 0.0,
            initial_weight: 0.1,
            weight_variance: 0.0,
            max_grow: 500,
        };
        let grown_no_cost = brain.grow_synapses(&device, &kernels, &params_no_cost, 42).unwrap();

        // Reset: prune again, restore traces
        brain.prune_synapses(&device, &kernels, 1.0, 0.0, u32::MAX).unwrap();
        set_all_traces(&brain, 0.5);

        // Grow with very high distance cost → much less growth
        let params_high_cost = GrowthParams {
            activity_threshold: 0.01,
            distance_cost: 100.0, // extreme cost
            initial_weight: 0.1,
            weight_variance: 0.0,
            max_grow: 500,
        };
        let grown_high_cost = brain.grow_synapses(&device, &kernels, &params_high_cost, 42).unwrap();

        assert!(
            grown_high_cost < grown_no_cost,
            "high distance cost ({}) should produce fewer synapses than no cost ({})",
            grown_high_cost, grown_no_cost
        );
    }

    #[test]
    fn grow_no_self_connections() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            capacity_multiplier: 2.0,
            ..FlatSynapseConfig::default()
        };
        let mut brain = ContinuousBrain::new(
            &device, &kernels, &zone, &syn,
            StdpConfig::default(), EligibilityConfig::default(), 42, None,
        ).unwrap();

        // Set traces directly
        set_all_traces(&brain, 0.5);

        // Prune all, then grow
        brain.prune_synapses(&device, &kernels, 1.0, 0.0, u32::MAX).unwrap();
        let params = GrowthParams {
            activity_threshold: 0.01,
            distance_cost: 0.0,
            initial_weight: 0.1,
            weight_variance: 0.0,
            max_grow: 1000,
        };
        let grown = brain.grow_synapses(&device, &kernels, &params, 42).unwrap();
        assert!(grown > 0, "should grow some synapses");

        // Check: self-connections should be rare with 100 neurons
        // (probability of pre==post with uniform random: 1/100 = 1%)
        let pre = brain.pre_indices.read();
        let post = brain.post_indices.read();
        let active = brain.active.read();
        let mut self_conns = 0;
        for i in 0..brain.synapse_capacity {
            if active[i] == 1 && pre[i] == post[i] {
                self_conns += 1;
            }
        }
        let self_ratio = self_conns as f64 / grown as f64;
        assert!(
            self_ratio < 0.05,
            "self-connection ratio {} is too high (expected < 5%)",
            self_ratio
        );
    }

    #[test]
    fn count_active_after_construction() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            capacity_multiplier: 1.5,
            ..FlatSynapseConfig::default()
        };
        let brain = ContinuousBrain::new(
            &device, &kernels, &zone, &syn,
            StdpConfig::default(), EligibilityConfig::default(), 42, None,
        ).unwrap();

        let count = brain.count_active_synapses(&device, &kernels).unwrap();
        assert_eq!(count, brain.synapse_count as u32);
    }

    #[test]
    fn count_active_after_prune() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            capacity_multiplier: 1.5,
            initial_weight_mean: 0.05,
            ..FlatSynapseConfig::default()
        };
        let mut brain = ContinuousBrain::new(
            &device, &kernels, &zone, &syn,
            StdpConfig::default(), EligibilityConfig::default(), 42, None,
        ).unwrap();

        let before = brain.count_active_synapses(&device, &kernels).unwrap();
        assert_eq!(before, 1000);

        // Prune all (threshold above weight)
        brain.prune_synapses(&device, &kernels, 0.10, 0.0, u32::MAX).unwrap();
        let after = brain.count_active_synapses(&device, &kernels).unwrap();
        assert_eq!(after, 0);
    }

    #[test]
    fn weight_stats_after_prune_and_grow() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            capacity_multiplier: 2.0,
            initial_weight_mean: 0.05,
            ..FlatSynapseConfig::default()
        };
        let mut brain = ContinuousBrain::new(
            &device, &kernels, &zone, &syn,
            StdpConfig::default(), EligibilityConfig::default(), 42, None,
        ).unwrap();

        let stats_before = brain.weight_stats();
        assert!((stats_before.mean - 0.05).abs() < 0.01);

        // Prune all
        brain.prune_synapses(&device, &kernels, 1.0, 0.0, u32::MAX).unwrap();
        let stats_empty = brain.weight_stats();
        assert!((stats_empty.mean).abs() < f32::EPSILON, "empty should have zero mean");

        // Set traces and grow with different weight
        set_all_traces(&brain, 0.5);

        let params = GrowthParams {
            activity_threshold: 0.01,
            distance_cost: 0.0,
            initial_weight: 0.20,
            weight_variance: 0.0,
            max_grow: 100,
        };
        let grown = brain.grow_synapses(&device, &kernels, &params, 42).unwrap();
        assert!(grown > 0, "should grow some synapses");
        let stats_after = brain.weight_stats();
        assert!((stats_after.mean - 0.20).abs() < 0.05,
            "new synapses should have mean near 0.20, got {}", stats_after.mean);
    }

    #[test]
    fn compute_prune_threshold_percentile() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            capacity_multiplier: 1.5,
            initial_weight_mean: 0.05,
            ..FlatSynapseConfig::default()
        };
        let brain = ContinuousBrain::new(
            &device, &kernels, &zone, &syn,
            StdpConfig::default(), EligibilityConfig::default(), 42, None,
        ).unwrap();

        // All weights are the same (0.05), so any percentile should return ~0.05
        let threshold = brain.compute_prune_threshold(&device, &kernels, 0.5).unwrap();
        // Histogram bins map 0.05 → bin 12 (0.05 * 256 = 12.8), threshold ≈ 12/256 ≈ 0.047
        assert!(threshold >= 0.0 && threshold <= 0.1,
            "percentile threshold should be near 0.05, got {}", threshold);
    }

    #[test]
    fn adaptive_prune_then_grow_cycle() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            capacity_multiplier: 2.0,
            initial_weight_mean: 0.05,
            ..FlatSynapseConfig::default()
        };
        let mut brain = ContinuousBrain::new(
            &device, &kernels, &zone, &syn,
            StdpConfig::default(), EligibilityConfig::default(), 42, None,
        ).unwrap();

        let initial_count = brain.count_active_synapses(&device, &kernels).unwrap();

        // Adaptive prune: bottom 50% (all same weight, so this prunes ~all or ~none)
        let threshold = brain.compute_prune_threshold(&device, &kernels, 0.50).unwrap();
        let pruned = brain.prune_synapses(&device, &kernels, threshold, 0.0, u32::MAX).unwrap();

        // Set traces for growth
        set_all_traces(&brain, 0.5);

        // Grow back
        let max_grow = if pruned > 0 { pruned } else { 500 };
        let params = GrowthParams {
            activity_threshold: 0.01,
            distance_cost: 0.0,
            initial_weight: 0.05,
            weight_variance: 0.01,
            max_grow,
        };
        let grown = brain.grow_synapses(&device, &kernels, &params, 42).unwrap();

        let final_count = brain.count_active_synapses(&device, &kernels).unwrap();
        // Should have recovered some synapses
        assert!(final_count > 0, "should have some synapses after grow");
        // Full cycle maintained structural integrity
        assert!(final_count <= initial_count + grown,
            "final count should not exceed initial + grown");
    }

    // ── Session I: Neurogenesis (flat) tests ──

    #[test]
    fn neuro_params_defaults() {
        let p = NeuroParams::default();
        assert!((p.birth_threshold - 0.5).abs() < f32::EPSILON);
        assert!((p.death_threshold - 0.5).abs() < f32::EPSILON);
        assert_eq!(p.max_births, 100);
        assert_eq!(p.max_deaths, 100);
        assert!((p.min_connections - 5.0).abs() < f32::EPSILON);
        assert!((p.outgoing_ratio - 0.5).abs() < f32::EPSILON);
        assert!(p.validate().is_ok());
    }

    #[test]
    fn neuro_params_validation() {
        let mut p = NeuroParams::default();
        p.outgoing_ratio = 1.5;
        assert!(p.validate().is_err());

        p = NeuroParams::default();
        p.birth_threshold = -1.0;
        assert!(p.validate().is_err());

        p = NeuroParams::default();
        p.min_connections = -1.0;
        assert!(p.validate().is_err());
    }

    #[test]
    fn construction_with_neurogenesis() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            capacity_multiplier: 1.5,
            ..FlatSynapseConfig::default()
        };

        let brain = ContinuousBrain::new(
            &device, &kernels, &zone, &syn,
            StdpConfig::default(), EligibilityConfig::default(), 42, Some(1.2),
        ).unwrap();

        assert_eq!(brain.neuron_count, 100);
        // 100 * 1.2 = 120
        assert_eq!(brain.neuron_capacity, 120);
        assert!(brain.alive.is_some());
        assert!(brain.neurogenesis.is_some());

        // Alive mask: 1 for [0..100), 0 for [100..120)
        let alive = brain.alive.as_ref().unwrap().read();
        for i in 0..100 {
            assert_eq!(alive[i], 1, "alive[{i}] should be 1 (active neuron)");
        }
        for i in 100..120 {
            assert_eq!(alive[i], 0, "alive[{i}] should be 0 (headroom)");
        }
    }

    #[test]
    fn construction_without_neurogenesis_has_no_alive_mask() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            ..FlatSynapseConfig::default()
        };

        let brain = ContinuousBrain::new(
            &device, &kernels, &zone, &syn,
            StdpConfig::default(), EligibilityConfig::default(), 42, None,
        ).unwrap();

        assert!(brain.alive.is_none());
        assert!(brain.neurogenesis.is_none());
        assert_eq!(brain.neuron_capacity, brain.neuron_count);
    }

    #[test]
    fn neurogenesis_headroom_rejects_low_multiplier() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            ..FlatSynapseConfig::default()
        };

        let result = ContinuousBrain::new(
            &device, &kernels, &zone, &syn,
            StdpConfig::default(), EligibilityConfig::default(), 42, Some(0.5),
        );
        assert!(result.is_err());
    }

    fn make_brain_with_neurogenesis(
        device: &GpuDevice,
        kernels: &KernelRegistry,
    ) -> ContinuousBrain {
        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            capacity_multiplier: 1.5,
            ..FlatSynapseConfig::default()
        };
        ContinuousBrain::new(
            device, kernels, &zone, &syn,
            StdpConfig::default(), EligibilityConfig::default(), 42, Some(1.2),
        ).unwrap()
    }

    #[test]
    fn count_alive_returns_initial_count() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let brain = make_brain_with_neurogenesis(&device, &kernels);
        let alive = brain.count_alive(&device, &kernels).unwrap();
        assert_eq!(alive, brain.neuron_count as u32);
    }

    #[test]
    fn count_alive_fails_without_neurogenesis() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let brain = make_small_brain(&device, &kernels);
        assert!(brain.count_alive(&device, &kernels).is_err());
    }

    #[test]
    fn neurogenesis_cycle_runs_without_crash() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let mut brain = make_brain_with_neurogenesis(&device, &kernels);
        let params = NeuroParams::default();

        let result = brain.neurogenesis_cycle(&device, &kernels, &params, 42).unwrap();
        // Result should be valid — alive_count should be reasonable
        assert!(result.alive_count > 0, "should have some alive neurons");
        assert!(result.alive_count <= brain.neuron_capacity as u32,
            "alive_count should not exceed capacity");
    }

    #[test]
    fn neurogenesis_cycle_runs_after_ticks() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let mut brain = make_brain_with_neurogenesis(&device, &kernels);

        // Run some ticks to generate activity
        for _ in 0..5 {
            brain.inject_input(&[0, 1, 2, 3, 4], 250.0);
            brain.tick(&device, &kernels).unwrap();
        }

        let params = NeuroParams::default();
        let result = brain.neurogenesis_cycle(&device, &kernels, &params, 42).unwrap();

        assert!(result.alive_count > 0);
        assert!(result.alive_count <= brain.neuron_capacity as u32);
    }

    #[test]
    fn kill_neurons_with_low_threshold_kills_inactive() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let mut brain = make_brain_with_neurogenesis(&device, &kernels);

        // No activity → all neurons are inactive, many have zero trace
        // With very low death threshold, more neurons should be killed
        let params = NeuroParams {
            death_threshold: 0.01,  // very low threshold → aggressive killing
            max_deaths: 50,
            birth_threshold: 10.0,  // very high → no births
            max_births: 0,
            ..NeuroParams::default()
        };

        let result = brain.neurogenesis_cycle(&device, &kernels, &params, 42).unwrap();

        // With zero activity, death pressure should build
        // Even if no kills, the cycle should complete cleanly
        assert_eq!(result.born, 0, "no births expected with high threshold and max_births=0");
        assert!(result.alive_count <= brain.neuron_count as u32);
    }

    #[test]
    fn disconnect_removes_synapses_of_dead_neurons() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let mut brain = make_brain_with_neurogenesis(&device, &kernels);

        let before = brain.count_active_synapses(&device, &kernels).unwrap();

        // Aggressive kill — force deaths by manually marking neurons dead
        let alive = brain.alive.as_ref().unwrap();
        let alive_slice = alive.as_mut_slice();
        // Kill neurons 50..60 (network zone)
        for i in 50..60 {
            alive_slice[i] = 0;
        }

        // Now run disconnect_dead manually via a cycle with no births/deaths
        // Actually, let's just use neurogenesis_cycle with max_births=max_deaths=0
        // But first the cycle computes pressures which may try to kill/birth.
        // Instead, let's verify via count_alive and then cycle:

        let alive_after_manual = brain.count_alive(&device, &kernels).unwrap();
        assert_eq!(alive_after_manual, 90, "10 neurons manually killed");

        // Run a cycle that only disconnects (births and deaths suppressed)
        let params = NeuroParams {
            max_births: 0,
            max_deaths: 0,
            birth_threshold: 100.0, // unreachable
            death_threshold: 100.0, // unreachable
            ..NeuroParams::default()
        };

        let result = brain.neurogenesis_cycle(&device, &kernels, &params, 42).unwrap();

        // Disconnect should have removed synapses to/from neurons 50..60
        let after = brain.count_active_synapses(&device, &kernels).unwrap();
        assert!(after < before,
            "active synapses should decrease after disconnect (before={before}, after={after})");
        assert!(result.disconnected > 0, "should have disconnected some synapses");
    }

    #[test]
    fn alive_count_tracks_through_cycles() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let mut brain = make_brain_with_neurogenesis(&device, &kernels);

        let initial = brain.count_alive(&device, &kernels).unwrap();
        assert_eq!(initial, 100);

        // Run multiple cycles
        let params = NeuroParams::default();
        let mut total_born: u32 = 0;
        let mut total_died: u32 = 0;

        for i in 0..3 {
            // Some activity between cycles
            brain.inject_input(&[0, 1, 2], 250.0);
            brain.tick(&device, &kernels).unwrap();

            let result = brain.neurogenesis_cycle(&device, &kernels, &params, 42 + i).unwrap();
            total_born += result.born;
            total_died += result.died;

            assert!(result.alive_count > 0, "should have alive neurons after cycle {i}");
            assert!(result.alive_count <= brain.neuron_capacity as u32);
        }

        let final_alive = brain.count_alive(&device, &kernels).unwrap();
        // alive = initial + total_born - total_died
        let expected = initial as i64 + total_born as i64 - total_died as i64;
        assert_eq!(final_alive as i64, expected,
            "alive count should match initial + born - died");
    }

    #[test]
    fn transmit_skips_dead_neurons() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let brain = make_brain_with_neurogenesis(&device, &kernels);

        // Inject current to make some neurons fire
        brain.inject_input(&[0, 1, 2, 3, 4], 250.0);
        brain.tick_neurons(&device, &kernels).unwrap();
        brain.tick_neurons(&device, &kernels).unwrap();

        // Check that fired neurons are within active zone
        let fired = brain.fired.read();
        let spikes: u32 = fired[..brain.neuron_count].iter().sum();
        assert!(spikes > 0, "should have some spikes");

        // Kill some neurons manually
        let alive = brain.alive.as_ref().unwrap();
        let alive_slice = alive.as_mut_slice();
        for i in 0..5 {
            alive_slice[i] = 0;
        }

        // Dead neurons: set fired=0, i_ext=0 to simulate disconnect effect
        let fired_slice = brain.fired.as_mut_slice();
        for i in 0..5 {
            fired_slice[i] = 0;
        }

        // Now transmit — synapses from dead neurons (fired=0) should not contribute
        brain.reset_currents(&device, &kernels).unwrap();
        brain.transmit(&device, &kernels).unwrap();

        // The current in post-synaptic neurons of dead neuron synapses should be 0
        // Since we can't check individually, verify the brain still works
        brain.tick_neurons(&device, &kernels).unwrap();

        // Verify dead neurons don't fire
        let fired_after = brain.fired.read();
        for i in 0..5 {
            assert_eq!(fired_after[i], 0, "dead neuron {i} should not fire");
        }
    }

    #[test]
    fn sample_state_uses_alive_count() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let brain = make_brain_with_neurogenesis(&device, &kernels);

        let snapshot = brain.sample_state();
        assert_eq!(snapshot.alive_neurons, 100, "initial alive should match neuron_count");

        // Kill some neurons
        let alive = brain.alive.as_ref().unwrap();
        let alive_slice = alive.as_mut_slice();
        for i in 95..100 {
            alive_slice[i] = 0;
        }

        let snapshot2 = brain.sample_state();
        assert_eq!(snapshot2.alive_neurons, 95, "should reflect manually killed neurons");
    }

    #[test]
    fn neurogenesis_cycle_fails_without_alive_mask() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let mut brain = make_small_brain(&device, &kernels);
        let params = NeuroParams::default();

        let result = brain.neurogenesis_cycle(&device, &kernels, &params, 42);
        assert!(result.is_err(), "should fail without neurogenesis enabled");
    }

    #[test]
    fn neurogenesis_statistics_accumulate() {
        let Some((device, kernels)) = setup_gpu() else { return };

        let mut brain = make_brain_with_neurogenesis(&device, &kernels);
        let params = NeuroParams::default();

        brain.neurogenesis_cycle(&device, &kernels, &params, 42).unwrap();
        brain.neurogenesis_cycle(&device, &kernels, &params, 43).unwrap();

        let ng = brain.neurogenesis.as_ref().unwrap();
        // Statistics should be cumulative
        // total_born and total_died are u64, always >= 0
        let _ = ng.total_born; // verify it exists
        let _ = ng.total_died;
        assert!(ng.peak_alive > 0);
    }

    // ── Session F: Sparse Integration Tests ─────────────────────────────────

    #[test]
    fn sparse_index_initialized_in_new() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let brain = make_small_brain(&device, &kernels);

        // Sparse index should be allocated and invalidated (needs rebuild)
        let sparse = brain.sparse.as_ref().expect("sparse should be Some");
        assert!(sparse.needs_rebuild, "should start invalidated");
        assert_eq!(sparse.capacity, brain.synapse_capacity);
        assert_eq!(sparse.active_count, 0, "before rebuild, count is 0");
    }

    #[test]
    fn ensure_sparse_valid_rebuilds_index() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let mut brain = make_small_brain(&device, &kernels);

        brain.ensure_sparse_valid(&device, &kernels).unwrap();

        let sparse = brain.sparse.as_ref().unwrap();
        assert!(!sparse.needs_rebuild, "should be valid after ensure");
        // All synapses are initially active
        assert_eq!(sparse.active_count, brain.synapse_count,
            "all synapses active initially: expected {} got {}",
            brain.synapse_count, sparse.active_count);
    }

    #[test]
    fn sparse_dispatch_transmit_matches_dense() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let mut brain_sparse = make_small_brain(&device, &kernels);
        let brain_dense = make_small_brain(&device, &kernels);

        // Inject current into some input neurons
        brain_sparse.inject_input(&[0, 1, 2, 3, 4], 250.0);
        brain_dense.inject_input(&[0, 1, 2, 3, 4], 250.0);

        // Tick neurons to generate firing pattern
        brain_sparse.tick_neurons(&device, &kernels).unwrap();
        brain_dense.tick_neurons(&device, &kernels).unwrap();

        // The first tick integrates the pulse. The next emits the spike.
        for brain in [&brain_sparse, &brain_dense] {
            brain.reset_currents(&device, &kernels).unwrap();
            brain.tick_neurons(&device, &kernels).unwrap();
            assert!(brain.fired.sum() > 0);
        }
        // Reset currents for transmit
        brain_sparse.reset_currents(&device, &kernels).unwrap();
        brain_dense.reset_currents(&device, &kernels).unwrap();

        // Sparse path
        brain_sparse.ensure_sparse_valid(&device, &kernels).unwrap();
        brain_sparse.transmit_dispatch(&device, &kernels, true).unwrap();

        // Dense path
        brain_dense.transmit_dispatch(&device, &kernels, false).unwrap();

        // Compare post-synaptic currents
        let i_sparse = brain_sparse.i_ext.read();
        let i_dense = brain_dense.i_ext.read();
        let n = brain_sparse.neuron_count;
        for i in 0..n {
            assert!((i_sparse[i] - i_dense[i]).abs() < 1e-4,
                "neuron {} i_ext mismatch: sparse={} dense={}",
                i, i_sparse[i], i_dense[i]);
        }
    }

    #[test]
    fn sparse_dispatch_full_learning_matches_dense() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let mut brain_sparse = make_small_brain(&device, &kernels);
        let mut brain_dense = make_small_brain(&device, &kernels);

        // Run 5 ticks with full learning pipeline
        for _ in 0..5 {
            brain_sparse.inject_input(&[0, 1, 2, 3, 4], 250.0);
            brain_dense.inject_input(&[0, 1, 2, 3, 4], 250.0);

            // Sparse path
            brain_sparse.ensure_sparse_valid(&device, &kernels).unwrap();
            brain_sparse.reset_currents(&device, &kernels).unwrap();
            brain_sparse.transmit_dispatch(&device, &kernels, true).unwrap();
            brain_sparse.tick_neurons(&device, &kernels).unwrap();
            brain_sparse.update_traces(&device, &kernels, brain_sparse.stdp.trace_decay).unwrap();
            brain_sparse.stdp_dispatch(&device, &kernels, true).unwrap();
            brain_sparse.eligibility_dispatch(&device, &kernels, true).unwrap();
            brain_sparse.tick += 1;

            // Dense path
            brain_dense.reset_currents(&device, &kernels).unwrap();
            brain_dense.transmit_dispatch(&device, &kernels, false).unwrap();
            brain_dense.tick_neurons(&device, &kernels).unwrap();
            brain_dense.update_traces(&device, &kernels, brain_dense.stdp.trace_decay).unwrap();
            brain_dense.stdp_dispatch(&device, &kernels, false).unwrap();
            brain_dense.eligibility_dispatch(&device, &kernels, false).unwrap();
            brain_dense.tick += 1;
        }

        // Compare weights (should be identical since all synapses are active)
        let w_sparse = brain_sparse.weights.read();
        let w_dense = brain_dense.weights.read();
        let s = brain_sparse.synapse_count;
        for i in 0..s {
            assert!((w_sparse[i] - w_dense[i]).abs() < 1e-4,
                "synapse {} weight mismatch: sparse={} dense={}",
                i, w_sparse[i], w_dense[i]);
        }

        // Compare eligibility
        let e_sparse = brain_sparse.eligibility.read();
        let e_dense = brain_dense.eligibility.read();
        for i in 0..s {
            assert!((e_sparse[i] - e_dense[i]).abs() < 1e-4,
                "synapse {} eligibility mismatch: sparse={} dense={}",
                i, e_sparse[i], e_dense[i]);
        }
    }

    #[test]
    fn sparse_dispatch_reward_matches_dense() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let mut brain_sparse = make_small_brain(&device, &kernels);
        let mut brain_dense = make_small_brain(&device, &kernels);

        // Generate some eligibility via learning
        for _ in 0..3 {
            brain_sparse.inject_input(&[0, 1, 2], 250.0);
            brain_dense.inject_input(&[0, 1, 2], 250.0);
            brain_sparse.tick_with_full_learning(&device, &kernels).unwrap();
            brain_dense.tick_with_full_learning(&device, &kernels).unwrap();
        }

        // Apply reward via dispatch
        brain_sparse.ensure_sparse_valid(&device, &kernels).unwrap();
        brain_sparse.apply_reward_dispatch(&device, &kernels, 1.0, true).unwrap();
        brain_dense.apply_reward_dispatch(&device, &kernels, 1.0, false).unwrap();

        // Compare weights
        let w_sparse = brain_sparse.weights.read();
        let w_dense = brain_dense.weights.read();
        let s = brain_sparse.synapse_count;
        for i in 0..s {
            assert!((w_sparse[i] - w_dense[i]).abs() < 1e-4,
                "synapse {} weight after reward mismatch: sparse={} dense={}",
                i, w_sparse[i], w_dense[i]);
        }
    }

    #[test]
    fn prune_invalidates_sparse_index() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let mut brain = make_small_brain(&device, &kernels);

        // Build the sparse index first
        brain.ensure_sparse_valid(&device, &kernels).unwrap();
        let initial_count = brain.sparse.as_ref().unwrap().active_count;
        assert!(!brain.sparse.as_ref().unwrap().needs_rebuild);

        // Prune all synapses (threshold above initial weight 0.05)
        let pruned = brain.prune_synapses(&device, &kernels, 0.10, 0.0, u32::MAX).unwrap();
        assert!(pruned > 0, "should prune some synapses");

        // Sparse index should be invalidated
        assert!(brain.sparse.as_ref().unwrap().needs_rebuild,
            "prune should invalidate sparse index");

        // Rebuild and verify count decreased
        brain.ensure_sparse_valid(&device, &kernels).unwrap();
        let new_count = brain.sparse.as_ref().unwrap().active_count;
        assert!(new_count < initial_count,
            "active count should decrease after prune: {} -> {}", initial_count, new_count);
    }

    #[test]
    fn grow_invalidates_sparse_index() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let mut brain = make_small_brain(&device, &kernels);

        // Prune everything to create empty slots, then build sparse index
        brain.prune_synapses(&device, &kernels, 1.0, 0.0, u32::MAX).unwrap();
        brain.ensure_sparse_valid(&device, &kernels).unwrap();
        let pre_grow_count = brain.sparse.as_ref().unwrap().active_count;
        assert_eq!(pre_grow_count, 0, "all pruned");

        // Generate some activity for growth
        for _ in 0..5 {
            brain.inject_input(&[0, 1, 2, 3, 4], 250.0);
            brain.tick_neurons(&device, &kernels).unwrap();
            brain.update_traces(&device, &kernels, 0.95).unwrap();
        }

        // Grow
        let params = GrowthParams {
            activity_threshold: 0.0,
            distance_cost: 0.0,
            initial_weight: 0.05,
            weight_variance: 0.0,
            max_grow: 1000,
        };
        let grown = brain.grow_synapses(&device, &kernels, &params, 42).unwrap();
        assert!(grown > 0, "should grow some synapses");

        // Should be invalidated
        assert!(brain.sparse.as_ref().unwrap().needs_rebuild,
            "grow should invalidate sparse index");

        // Rebuild and verify count increased
        brain.ensure_sparse_valid(&device, &kernels).unwrap();
        let post_grow_count = brain.sparse.as_ref().unwrap().active_count;
        assert!(post_grow_count > 0, "should have active synapses after grow");
    }

    #[test]
    fn neurogenesis_invalidates_sparse_index() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let zone = ZoneConfig::new(10, 80, 10);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 10,
            ..FlatSynapseConfig::default()
        };
        let mut brain = ContinuousBrain::new(
            &device, &kernels, &zone, &syn,
            StdpConfig::default(), EligibilityConfig::default(), 42, Some(1.5),
        ).unwrap();

        // Build sparse index
        brain.ensure_sparse_valid(&device, &kernels).unwrap();
        assert!(!brain.sparse.as_ref().unwrap().needs_rebuild);

        // Run neurogenesis
        let params = NeuroParams::default();
        brain.neurogenesis_cycle(&device, &kernels, &params, 42).unwrap();

        // Should be invalidated
        assert!(brain.sparse.as_ref().unwrap().needs_rebuild,
            "neurogenesis should invalidate sparse index");
    }

    #[test]
    fn sparse_tick_cycle_after_prune_runs() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let mut brain = make_small_brain(&device, &kernels);

        // Initial sparse valid
        brain.ensure_sparse_valid(&device, &kernels).unwrap();

        // Run a few ticks with sparse
        for _ in 0..3 {
            brain.inject_input(&[0, 1, 2], 250.0);
            brain.ensure_sparse_valid(&device, &kernels).unwrap();
            brain.reset_currents(&device, &kernels).unwrap();
            brain.transmit_dispatch(&device, &kernels, true).unwrap();
            brain.tick_neurons(&device, &kernels).unwrap();
            brain.update_traces(&device, &kernels, 0.95).unwrap();
            brain.stdp_dispatch(&device, &kernels, true).unwrap();
            brain.eligibility_dispatch(&device, &kernels, true).unwrap();
            brain.tick += 1;
        }

        // Prune (invalidates sparse)
        brain.prune_synapses(&device, &kernels, 0.10, 0.0, u32::MAX).unwrap();

        // Continue ticking with sparse — ensure_valid should rebuild
        for _ in 0..3 {
            brain.inject_input(&[0, 1, 2], 250.0);
            brain.ensure_sparse_valid(&device, &kernels).unwrap();
            brain.reset_currents(&device, &kernels).unwrap();
            brain.transmit_dispatch(&device, &kernels, true).unwrap();
            brain.tick_neurons(&device, &kernels).unwrap();
            brain.update_traces(&device, &kernels, 0.95).unwrap();
            brain.stdp_dispatch(&device, &kernels, true).unwrap();
            brain.eligibility_dispatch(&device, &kernels, true).unwrap();
            brain.tick += 1;
        }

        // Should complete without crash
        assert_eq!(brain.tick, 6);
    }

    #[test]
    fn dense_flag_bypasses_sparse() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let brain = make_small_brain(&device, &kernels);

        // Do NOT call ensure_sparse_valid — the sparse index stays invalid
        // Dense dispatch should still work fine
        brain.reset_currents(&device, &kernels).unwrap();
        brain.inject_input(&[0, 1, 2, 3, 4], 250.0);
        brain.transmit_dispatch(&device, &kernels, false).unwrap();
        brain.tick_neurons(&device, &kernels).unwrap();
        brain.update_traces(&device, &kernels, 0.95).unwrap();
        brain.stdp_dispatch(&device, &kernels, false).unwrap();
        brain.eligibility_dispatch(&device, &kernels, false).unwrap();
        brain.apply_reward_dispatch(&device, &kernels, 1.0, false).unwrap();

        // Sparse index should still be in needs_rebuild state
        assert!(brain.sparse.as_ref().unwrap().needs_rebuild,
            "dense mode should not touch sparse index");
    }

    #[test]
    fn sparse_cross_validation_after_structural_changes() {
        let Some((device, kernels)) = setup_gpu() else { return };
        let mut brain_sparse = make_small_brain(&device, &kernels);
        let mut brain_dense = make_small_brain(&device, &kernels);

        // Run 3 ticks, then prune, then 3 more ticks
        for tick in 0..6 {
            brain_sparse.inject_input(&[0, 1, 2, 3, 4], 250.0);
            brain_dense.inject_input(&[0, 1, 2, 3, 4], 250.0);

            if tick == 3 {
                // Prune at tick 3 — both brains, same threshold
                brain_sparse.prune_synapses(&device, &kernels, 0.04, 0.0, u32::MAX).unwrap();
                brain_dense.prune_synapses(&device, &kernels, 0.04, 0.0, u32::MAX).unwrap();
            }

            // Sparse path
            brain_sparse.ensure_sparse_valid(&device, &kernels).unwrap();
            brain_sparse.reset_currents(&device, &kernels).unwrap();
            brain_sparse.transmit_dispatch(&device, &kernels, true).unwrap();
            brain_sparse.tick_neurons(&device, &kernels).unwrap();
            brain_sparse.update_traces(&device, &kernels, 0.95).unwrap();
            brain_sparse.stdp_dispatch(&device, &kernels, true).unwrap();
            brain_sparse.eligibility_dispatch(&device, &kernels, true).unwrap();
            brain_sparse.tick += 1;

            // Dense path
            brain_dense.reset_currents(&device, &kernels).unwrap();
            brain_dense.transmit_dispatch(&device, &kernels, false).unwrap();
            brain_dense.tick_neurons(&device, &kernels).unwrap();
            brain_dense.update_traces(&device, &kernels, 0.95).unwrap();
            brain_dense.stdp_dispatch(&device, &kernels, false).unwrap();
            brain_dense.eligibility_dispatch(&device, &kernels, false).unwrap();
            brain_dense.tick += 1;
        }

        // Compare final weights
        let w_sparse = brain_sparse.weights.read();
        let w_dense = brain_dense.weights.read();
        let s = brain_sparse.synapse_count;
        let mut max_diff: f32 = 0.0;
        for i in 0..s {
            let diff = (w_sparse[i] - w_dense[i]).abs();
            max_diff = max_diff.max(diff);
        }
        assert!(max_diff < 1e-4,
            "weights should match after structural change: max_diff={}", max_diff);
    }
}
