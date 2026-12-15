//! Kernel registry and shader management
//!
//! Manages all Metal compute shaders, organized by category:
//! - Neuron models (Izhikevich, LIF)
//! - Synapse transmission (v1 + v2 with inhibition/STP/delays)
//! - Plasticity rules (STDP, structural, STP)
//! - Neurogenesis (birth/death/wiring)
//! - Measurement (differential scoring)

use metal::ComputePipelineState;
use crate::GpuDevice;
use brain_core::{BrainError, Result};
use std::collections::HashMap;

// === Neuron model shaders ===
const IZHIKEVICH_SHADER: &str = include_str!("../shaders/neurons/izhikevich.metal");
const IZHIKEVICH_V2_SHADER: &str = include_str!("../shaders/neurons/izhikevich_v2.metal");
const LIF_SHADER: &str = include_str!("../shaders/neurons/lif.metal");

// === Synapse shaders ===
const SYNAPSE_SHADER: &str = include_str!("../shaders/synapses/synapse.metal");
const SYNAPSE_V2_SHADER: &str = include_str!("../shaders/synapses/synapse_v2.metal");
const GAP_JUNCTION_SHADER: &str = include_str!("../shaders/synapses/gap_junction.metal");

// === Plasticity shaders ===
// IMPORTANT: structural MUST come before neurogenesis (defines hash_uint/hash_to_float)
const STDP_SHADER: &str = include_str!("../shaders/plasticity/stdp.metal");
const STRUCTURAL_SHADER: &str = include_str!("../shaders/plasticity/structural.metal");
const STP_SHADER: &str = include_str!("../shaders/plasticity/stp.metal");

// === Initialization shaders (depends on structural for hash functions) ===
const INIT_SHADER: &str = include_str!("../shaders/init/init.metal");

// === Neurogenesis shaders (depends on structural for hash functions) ===
const NEUROGENESIS_SHADER: &str = include_str!("../shaders/neurogenesis/neurogenesis.metal");

// === Measurement shaders ===
const MEASUREMENT_SHADER: &str = include_str!("../shaders/measurement/measurement.metal");

// === Sparse primitives shaders ===
const SPARSE_SHADER: &str = include_str!("../shaders/sparse/sparse.metal");

/// Registry of compiled compute pipelines
pub struct KernelRegistry {
    pipelines: HashMap<String, ComputePipelineState>,
}

impl KernelRegistry {
    /// Create a new kernel registry and compile all shaders
    pub fn new(device: &mut GpuDevice) -> Result<Self> {
        let mut registry = Self {
            pipelines: HashMap::new(),
        };

        // Combine all shader sources
        // Order matters: structural MUST come before neurogenesis (hash function dependency)
        let combined_source = [
            IZHIKEVICH_SHADER,
            IZHIKEVICH_V2_SHADER,
            LIF_SHADER,
            SYNAPSE_SHADER,
            SYNAPSE_V2_SHADER,
            GAP_JUNCTION_SHADER,
            STDP_SHADER,
            STRUCTURAL_SHADER,   // defines hash_uint, hash_to_float
            STP_SHADER,
            INIT_SHADER,         // uses hash_uint, hash_to_float (connectivity, fill, etc.)
            NEUROGENESIS_SHADER, // uses hash_uint, hash_to_float
            MEASUREMENT_SHADER,
            SPARSE_SHADER,
        ]
        .join("\n");

        device.load_shaders(&combined_source)?;

        // === v1 kernels (existing) ===
        registry.register_kernel(device, "izhikevich_tick")?;
        registry.register_kernel(device, "lif_tick")?;
        registry.register_kernel(device, "synapse_transmit")?;
        registry.register_kernel(device, "reset_current")?;
        registry.register_kernel(device, "add_uniform_current")?;
        registry.register_kernel(device, "update_traces")?;
        registry.register_kernel(device, "stdp_update")?;
        registry.register_kernel(device, "reward_stdp_update")?;
        registry.register_kernel(device, "apply_reward")?;
        registry.register_kernel(device, "update_eligibility")?;

        // === v2 neuron kernels ===
        registry.register_kernel(device, "izhikevich_tick_v2")?;

        // === v2 synapse kernels ===
        registry.register_kernel(device, "synapse_transmit_v2")?;
        registry.register_kernel(device, "synapse_transmit_v2_no_delay")?;
        registry.register_kernel(device, "update_spike_history")?;
        registry.register_kernel(device, "init_spike_history")?;
        registry.register_kernel(device, "init_neuron_types")?;
        registry.register_kernel(device, "compute_delay_from_distance")?;

        // === Gap junction kernels ===
        registry.register_kernel(device, "gap_junction_transmit")?;
        registry.register_kernel(device, "gap_junction_plasticity")?;
        registry.register_kernel(device, "gap_junction_init")?;

        // === Structural plasticity kernels ===
        registry.register_kernel(device, "prune_synapses")?;
        registry.register_kernel(device, "grow_synapses")?;
        registry.register_kernel(device, "count_active")?;
        registry.register_kernel(device, "emergency_seed")?;
        registry.register_kernel(device, "build_weight_histogram")?;
        registry.register_kernel(device, "compute_percentile_from_histogram")?;
        registry.register_kernel(device, "compute_trace_stats")?;
        registry.register_kernel(device, "compute_growth_threshold")?;
        registry.register_kernel(device, "prune_synapses_batched")?;
        registry.register_kernel(device, "grow_synapses_batched")?;

        // === STP kernels ===
        registry.register_kernel(device, "stp_update")?;
        registry.register_kernel(device, "stp_init")?;

        // === Initialization kernels (GPU-accelerated construction) ===
        registry.register_kernel(device, "generate_random_connectivity")?;
        registry.register_kernel(device, "set_input_weight")?;
        registry.register_kernel(device, "generate_all_to_all")?;
        registry.register_kernel(device, "generate_one_to_one")?;
        registry.register_kernel(device, "generate_small_world_ring")?;
        registry.register_kernel(device, "rewire_small_world")?;
        registry.register_kernel(device, "fill_f32")?;
        registry.register_kernel(device, "fill_u32")?;
        registry.register_kernel(device, "generate_positions")?;
        registry.register_kernel(device, "compute_distances_init")?;
        registry.register_kernel(device, "zero_pruned_weights_init")?;
        registry.register_kernel(device, "set_neuron_params_range")?;
        registry.register_kernel(device, "count_nonzero_init")?;

        // === Neurogenesis kernels ===
        registry.register_kernel(device, "compute_regional_activity")?;
        registry.register_kernel(device, "compute_birth_pressure")?;
        registry.register_kernel(device, "compute_death_pressure")?;
        registry.register_kernel(device, "finalize_death_pressure")?;
        registry.register_kernel(device, "birth_neurons")?;
        registry.register_kernel(device, "kill_neurons")?;
        registry.register_kernel(device, "disconnect_dead")?;
        registry.register_kernel(device, "wire_newborn")?;
        registry.register_kernel(device, "count_alive")?;
        registry.register_kernel(device, "mark_newborns")?;
        registry.register_kernel(device, "reset_grid_stats")?;
        registry.register_kernel(device, "reset_neuron_stats")?;

        // === Measurement kernels ===
        registry.register_kernel(device, "find_max_trace")?;
        registry.register_kernel(device, "sum_target_traces")?;
        registry.register_kernel(device, "sum_other_traces")?;
        registry.register_kernel(device, "compute_anticipation_score")?;
        registry.register_kernel(device, "compute_differential_score")?;
        registry.register_kernel(device, "apply_multi_chemical_reward")?;

        // === Sparse primitives kernels ===
        registry.register_kernel(device, "sparse_scatter_add_f32")?;
        registry.register_kernel(device, "sparse_gather_f32")?;
        registry.register_kernel(device, "sparse_gather_u32")?;
        registry.register_kernel(device, "sparse_prefix_sum_exclusive")?;
        registry.register_kernel(device, "sparse_prefix_sum_fixup")?;
        registry.register_kernel(device, "sparse_compact")?;
        registry.register_kernel(device, "sparse_reduce_sum")?;
        registry.register_kernel(device, "sparse_reduce_sum_pass1")?;
        registry.register_kernel(device, "sparse_count_nonzero")?;
        registry.register_kernel(device, "sparse_count_nonzero_pass1")?;

        // === Sparse synapse kernels ===
        registry.register_kernel(device, "synapse_transmit_sparse")?;
        registry.register_kernel(device, "stdp_update_sparse")?;
        registry.register_kernel(device, "update_eligibility_sparse")?;
        registry.register_kernel(device, "reward_stdp_update_sparse")?;
        registry.register_kernel(device, "apply_reward_sparse")?;
        registry.register_kernel(device, "apply_multi_chemical_reward_sparse")?;
        registry.register_kernel(device, "synapse_transmit_v2_no_delay_sparse")?;
        registry.register_kernel(device, "synapse_transmit_v2_sparse")?;

        Ok(registry)
    }

    /// Register a single kernel
    fn register_kernel(&mut self, device: &GpuDevice, name: &str) -> Result<()> {
        match device.get_pipeline(name) {
            Ok(pipeline) => {
                self.pipelines.insert(name.to_string(), pipeline);
                Ok(())
            }
            Err(BrainError::KernelNotFound(_)) => {
                eprintln!("Warning: Kernel '{}' not found", name);
                Ok(())
            }
            Err(e) => Err(e),
        }
    }

    /// Get a kernel pipeline by name
    pub fn get(&self, name: &str) -> Result<&ComputePipelineState> {
        self.pipelines
            .get(name)
            .ok_or_else(|| BrainError::KernelNotFound(name.into()))
    }

    /// Check if a kernel exists
    pub fn has(&self, name: &str) -> bool {
        self.pipelines.contains_key(name)
    }

    /// List all registered kernels
    pub fn list(&self) -> Vec<&str> {
        self.pipelines.keys().map(|s| s.as_str()).collect()
    }
}
