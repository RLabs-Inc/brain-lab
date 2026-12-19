//! # Brain GPU
//!
//! Metal GPU acceleration for the Brain Lab.
//!
//! This crate provides:
//! - GPU device management
//! - Type-safe buffer abstractions
//! - Kernel registry and pipeline management
//! - Neuron model implementations (Izhikevich, LIF, etc.)

pub mod device;
pub mod buffer;
pub mod kernels;
pub mod population;
pub mod synapse;
pub mod network;
pub mod plasticity;
pub mod neurogenesis;
pub mod encoding;
pub mod gap_junction;
pub mod measurement;
pub mod continuous;
pub mod sparse;

pub use device::{GpuDevice, gpu_info};
pub use buffer::GpuBuffer;
pub use kernels::KernelRegistry;
pub use population::{GpuPopulation, GRID_SIZE, GRID_CELLS, MAX_GRID_SIZE, MAX_GRID_CELLS};
pub use synapse::{GpuSynapseGroup, dispatch_1d, encode_fill_f32, encode_fill_u32};
pub use network::{GpuNetwork, Injection, CascadeResult};
pub use plasticity::StructuralPlasticity;
pub use neurogenesis::{NeurogenesisManager, NeurogenesisResult, KernelParams};
pub use encoding::TokenEncoder;
pub use gap_junction::GpuGapJunctionGroup;
pub use measurement::MeasurementState;
pub use continuous::{
    ContinuousBrain, ZoneConfig, FlatSynapseConfig, BrainSnapshot, TickResult,
    WeightStats as ContinuousWeightStats, StdpConfig, EligibilityConfig,
    GrowthParams, NeuroParams, NeuroResult,
};
pub use sparse::{
    gpu_scatter_add, gpu_gather_f32, gpu_gather_u32,
    gpu_prefix_sum_exclusive, gpu_compact, gpu_count_nonzero, gpu_reduce_sum,
    encode_transmit_sparse, encode_stdp_update_sparse, encode_eligibility_update_sparse,
    encode_reward_stdp_update_sparse, encode_apply_reward_sparse,
    encode_apply_multi_chemical_reward_sparse,
    encode_transmit_v2_no_delay_sparse, encode_transmit_v2_sparse,
    SparseSynapseIndex,
};

/// Compiled event-driven CPU/Metal comparison.
pub mod frontier;

/// Share a single recurrent stream across Metal SIMD groups.
pub mod columns;
