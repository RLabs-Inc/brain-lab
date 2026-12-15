//! GPU-accelerated neuron populations

use metal::{MTLSize, ComputePipelineState, ComputeCommandEncoderRef};
use spark_signals::{signal, Signal};
use brain_core::{IzhikevichParams, NeuronModelType, NeuronSubtype, PopulationConfig};
use crate::{GpuDevice, GpuBuffer};
use rand::Rng;

/// Default grid size for neurogenesis spatial binning: 8x8x8 = 512 cells
pub const GRID_SIZE: usize = 8;
/// Total number of grid cells at default size
pub const GRID_CELLS: usize = GRID_SIZE * GRID_SIZE * GRID_SIZE; // 512

/// Maximum grid size (Session Q: grid_size scales with cbrt(alive_count), clamped to 16)
pub const MAX_GRID_SIZE: usize = 16;
/// Maximum grid cells — buffers are allocated at this size to avoid reallocation
pub const MAX_GRID_CELLS: usize = MAX_GRID_SIZE * MAX_GRID_SIZE * MAX_GRID_SIZE; // 4096

/// A population of neurons on the GPU
pub struct GpuPopulation {
    pub name: String,
    pub count: usize,
    pub model: NeuronModelType,
    pub subtype: NeuronSubtype,
    pub is_excitatory: bool,

    // State buffers (model-dependent)
    pub v: GpuBuffer<f32>,      // Membrane potential (all models)
    pub u: Option<GpuBuffer<f32>>,      // Recovery variable (Izhikevich)
    pub i_ext: GpuBuffer<f32>,  // External/synaptic current
    pub fired: GpuBuffer<u32>,  // Spike flags

    // Parameter buffers (model-dependent)
    pub params: PopulationParams,

    // 3D positions (for structural plasticity, neurogenesis, distance-based delays)
    pub pos_x: Option<GpuBuffer<f32>>,
    pub pos_y: Option<GpuBuffer<f32>>,
    pub pos_z: Option<GpuBuffer<f32>>,

    // Neurogenesis: capacity vs count
    pub capacity: usize,                        // Pre-allocated slots (>= count)
    pub alive: Option<GpuBuffer<u32>>,          // 1=alive, 0=dead/vacant

    // Neurogenesis grid (8³ = 512 cells)
    pub ng_grid_activity: Option<GpuBuffer<u32>>,   // Activity sum per cell (fixed-point)
    pub ng_grid_count: Option<GpuBuffer<u32>>,      // Neuron count per cell
    pub ng_birth_pressure: Option<GpuBuffer<f32>>,  // Birth pressure per cell
    pub ng_death_pressure: Option<GpuBuffer<f32>>,  // Death pressure per neuron

    // Brain v2: neuron types
    pub neuron_type: Option<GpuBuffer<u32>>,         // 0=excitatory, 1=inhibitory

    // Brain v2: spike history for synaptic delays
    pub spike_history: Option<GpuBuffer<u32>>,        // Circular buffer [neuron * history_length + step]
    pub history_length: u32,                          // Circular buffer size (max_delay + 1)

    // Reactive spike signal
    spike_count: Signal<u32>,
    total_spikes: u64,
}

/// Model-specific parameters stored on GPU
pub enum PopulationParams {
    Izhikevich {
        a: GpuBuffer<f32>,
        b: GpuBuffer<f32>,
        c: GpuBuffer<f32>,
        d: GpuBuffer<f32>,
    },
    LIF {
        tau_m: GpuBuffer<f32>,
        v_rest: GpuBuffer<f32>,
        v_thresh: GpuBuffer<f32>,
        v_reset: GpuBuffer<f32>,
        r: GpuBuffer<f32>,
    },
}

impl GpuPopulation {
    /// Create a new neuron population
    pub fn new(device: &GpuDevice, config: &PopulationConfig) -> Self {
        let metal_device = device.metal_device();
        let count = config.count;
        let subtype = config.subtype;
        let is_excitatory = subtype.is_excitatory();

        // Create state buffers
        let (initial_v, params, u) = match config.model {
            NeuronModelType::Izhikevich => {
                let (a, b, c, d) = subtype.izhikevich_params();
                let initial_v = -65.0f32;
                let initial_u = b * initial_v;

                let params = PopulationParams::Izhikevich {
                    a: GpuBuffer::filled(metal_device, count, a),
                    b: GpuBuffer::filled(metal_device, count, b),
                    c: GpuBuffer::filled(metal_device, count, c),
                    d: GpuBuffer::filled(metal_device, count, d),
                };

                let u = Some(GpuBuffer::filled(metal_device, count, initial_u));
                (initial_v, params, u)
            }
            NeuronModelType::LIF => {
                let (tau_m, v_rest, v_thresh, v_reset) = subtype.lif_params();
                let initial_v = v_rest;

                let params = PopulationParams::LIF {
                    tau_m: GpuBuffer::filled(metal_device, count, tau_m),
                    v_rest: GpuBuffer::filled(metal_device, count, v_rest),
                    v_thresh: GpuBuffer::filled(metal_device, count, v_thresh),
                    v_reset: GpuBuffer::filled(metal_device, count, v_reset),
                    r: GpuBuffer::filled(metal_device, count, 1.0), // Default resistance
                };

                (initial_v, params, None)
            }
            _ => {
                // Default to Izhikevich for unimplemented models
                let (a, b, c, d) = subtype.izhikevich_params();
                let initial_v = -65.0f32;
                let initial_u = b * initial_v;

                let params = PopulationParams::Izhikevich {
                    a: GpuBuffer::filled(metal_device, count, a),
                    b: GpuBuffer::filled(metal_device, count, b),
                    c: GpuBuffer::filled(metal_device, count, c),
                    d: GpuBuffer::filled(metal_device, count, d),
                };

                let u = Some(GpuBuffer::filled(metal_device, count, initial_u));
                (initial_v, params, u)
            }
        };

        Self {
            name: config.name.clone(),
            count,
            model: config.model,
            subtype,
            is_excitatory,
            v: GpuBuffer::filled(metal_device, count, initial_v),
            u,
            i_ext: GpuBuffer::zeros(metal_device, count),
            fired: GpuBuffer::zeros(metal_device, count),
            params,
            pos_x: None,
            pos_y: None,
            pos_z: None,
            capacity: count,
            alive: None,
            ng_grid_activity: None,
            ng_grid_count: None,
            ng_birth_pressure: None,
            ng_death_pressure: None,
            neuron_type: None,
            spike_history: None,
            history_length: 0,
            spike_count: signal(0u32),
            total_spikes: 0,
        }
    }

    /// Create a population with random 3D positions in unit cube [0,1]³
    pub fn new_with_positions(device: &GpuDevice, config: &PopulationConfig) -> Self {
        let mut pop = Self::new(device, config);
        let metal_device = device.metal_device();
        let count = config.count;

        let mut rng = rand::thread_rng();
        let x: Vec<f32> = (0..count).map(|_| rng.gen::<f32>()).collect();
        let y: Vec<f32> = (0..count).map(|_| rng.gen::<f32>()).collect();
        let z: Vec<f32> = (0..count).map(|_| rng.gen::<f32>()).collect();

        pop.pos_x = Some(GpuBuffer::from_slice(metal_device, &x));
        pop.pos_y = Some(GpuBuffer::from_slice(metal_device, &y));
        pop.pos_z = Some(GpuBuffer::from_slice(metal_device, &z));
        pop
    }

    /// Create a population with neurogenesis support.
    ///
    /// `capacity` is the pre-allocated number of neuron slots (must be >= initial_count).
    /// `initial_count` neurons are alive; the rest are vacant (dead) slots for future births.
    /// Positions are randomized in unit cube [0,1]³ for all capacity slots.
    pub fn new_with_neurogenesis(
        device: &GpuDevice,
        config: &PopulationConfig,
        capacity: usize,
    ) -> Self {
        assert!(
            capacity >= config.count,
            "capacity ({}) must be >= initial count ({})",
            capacity, config.count
        );

        // Build a config with capacity-sized buffers
        let cap_config = PopulationConfig {
            count: capacity,
            ..config.clone()
        };
        let mut pop = Self::new(device, &cap_config);
        let metal_device = device.metal_device();

        // Override count to reflect actual alive neurons
        pop.count = config.count;
        pop.capacity = capacity;

        // Alive mask: first `count` slots alive, rest dead
        let mut alive_data = vec![0u32; capacity];
        for slot in alive_data.iter_mut().take(config.count) {
            *slot = 1;
        }
        pop.alive = Some(GpuBuffer::from_slice(metal_device, &alive_data));

        // Random 3D positions for all capacity slots
        let mut rng = rand::thread_rng();
        let x: Vec<f32> = (0..capacity).map(|_| rng.gen::<f32>()).collect();
        let y: Vec<f32> = (0..capacity).map(|_| rng.gen::<f32>()).collect();
        let z: Vec<f32> = (0..capacity).map(|_| rng.gen::<f32>()).collect();
        pop.pos_x = Some(GpuBuffer::from_slice(metal_device, &x));
        pop.pos_y = Some(GpuBuffer::from_slice(metal_device, &y));
        pop.pos_z = Some(GpuBuffer::from_slice(metal_device, &z));

        // Neurogenesis grid buffers — allocated at MAX_GRID_CELLS to avoid reallocation
        // when grid_size changes adaptively (Session Q)
        pop.ng_grid_activity = Some(GpuBuffer::zeros(metal_device, MAX_GRID_CELLS));
        pop.ng_grid_count = Some(GpuBuffer::zeros(metal_device, MAX_GRID_CELLS));
        pop.ng_birth_pressure = Some(GpuBuffer::zeros(metal_device, MAX_GRID_CELLS));

        // Death pressure: per neuron (capacity-sized)
        pop.ng_death_pressure = Some(GpuBuffer::zeros(metal_device, capacity));

        pop
    }

    /// Returns true if this population has neurogenesis support
    pub fn has_neurogenesis(&self) -> bool {
        self.alive.is_some()
    }

    /// Returns true if this population has 3D position data
    pub fn has_positions(&self) -> bool {
        self.pos_x.is_some()
    }

    /// Count alive neurons (CPU-side)
    pub fn count_alive(&self) -> usize {
        match &self.alive {
            Some(alive) => alive.as_slice().iter().filter(|&&a| a != 0).count(),
            None => self.count,
        }
    }

    /// Encode the compute_regional_activity kernel.
    ///
    /// Bins alive neurons into a grid based on 3D position,
    /// accumulating activity traces (fixed-point ×1,000,000) and neuron counts.
    /// Grid buffers must be zeroed first (call encode_reset_grid_stats).
    /// Session Q: grid_size is now a runtime parameter.
    pub fn encode_compute_regional_activity(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        traces: &GpuBuffer<f32>,
        grid_size: u32,
    ) {
        let alive = self.alive.as_ref().expect("neurogenesis not initialized");
        let pos_x = self.pos_x.as_ref().expect("positions not initialized");
        let pos_y = self.pos_y.as_ref().expect("positions not initialized");
        let pos_z = self.pos_z.as_ref().expect("positions not initialized");
        let grid_activity = self.ng_grid_activity.as_ref().expect("grid not initialized");
        let grid_count = self.ng_grid_count.as_ref().expect("grid not initialized");

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&traces.buffer), 0);
        encoder.set_buffer(1, Some(&pos_x.buffer), 0);
        encoder.set_buffer(2, Some(&pos_y.buffer), 0);
        encoder.set_buffer(3, Some(&pos_z.buffer), 0);
        encoder.set_buffer(4, Some(&alive.buffer), 0);
        encoder.set_buffer(5, Some(&grid_activity.buffer), 0);
        encoder.set_buffer(6, Some(&grid_count.buffer), 0);
        let num_neurons = self.capacity as u32;
        encoder.set_bytes(7, 4, &num_neurons as *const u32 as *const _);
        encoder.set_bytes(8, 4, &grid_size as *const u32 as *const _);

        let threads_per_group = pipeline.max_total_threads_per_threadgroup().min(self.capacity as u64);
        let thread_groups = (self.capacity as u64).div_ceil(threads_per_group);
        encoder.dispatch_thread_groups(
            MTLSize::new(thread_groups, 1, 1),
            MTLSize::new(threads_per_group, 1, 1),
        );
    }

    /// Encode the compute_birth_pressure kernel.
    ///
    /// Computes birth pressure per grid cell: high activity + few neurons = high pressure.
    /// `activity_threshold`: minimum average activity for a cell to generate pressure.
    /// `min_neurons_per_cell`: below this count, the cell is under-served.
    /// Session Q: grid_size is now a runtime parameter.
    pub fn encode_compute_birth_pressure(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        activity_threshold: f32,
        min_neurons_per_cell: u32,
        grid_size: u32,
    ) {
        let grid_activity = self.ng_grid_activity.as_ref().expect("grid not initialized");
        let grid_count = self.ng_grid_count.as_ref().expect("grid not initialized");
        let birth_pressure = self.ng_birth_pressure.as_ref().expect("grid not initialized");

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&grid_activity.buffer), 0);
        encoder.set_buffer(1, Some(&grid_count.buffer), 0);
        encoder.set_buffer(2, Some(&birth_pressure.buffer), 0);
        encoder.set_bytes(3, 4, &activity_threshold as *const f32 as *const _);
        encoder.set_bytes(4, 4, &min_neurons_per_cell as *const u32 as *const _);
        encoder.set_bytes(5, 4, &grid_size as *const u32 as *const _);

        let grid_cells = (grid_size * grid_size * grid_size) as u64;
        let threads_per_group = pipeline.max_total_threads_per_threadgroup().min(grid_cells);
        let thread_groups = grid_cells.div_ceil(threads_per_group);
        encoder.dispatch_thread_groups(
            MTLSize::new(thread_groups, 1, 1),
            MTLSize::new(threads_per_group, 1, 1),
        );
    }

    /// Encode the compute_death_pressure kernel (Phase 1: connection counting).
    ///
    /// Iterates over synapses, counting connections per neuron and accumulating weights.
    /// Must be called BEFORE finalize_death_pressure.
    /// `connection_count` and `weight_sum_fixed` must be zeroed first (encode_reset_neuron_stats).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_compute_death_pressure(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        traces: &GpuBuffer<f32>,
        synapse_pre: &GpuBuffer<u32>,
        synapse_post: &GpuBuffer<u32>,
        synapse_weights: &GpuBuffer<f32>,
        synapse_active: &GpuBuffer<u32>,
        death_pressure: &GpuBuffer<f32>,
        connection_count: &GpuBuffer<u32>,
        weight_sum_fixed: &GpuBuffer<u32>,
        num_synapses: u32,
        activity_threshold: f32,
        weight_threshold: f32,
    ) {
        let alive = self.alive.as_ref().expect("neurogenesis not initialized");

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&traces.buffer), 0);
        encoder.set_buffer(1, Some(&alive.buffer), 0);
        encoder.set_buffer(2, Some(&synapse_pre.buffer), 0);
        encoder.set_buffer(3, Some(&synapse_post.buffer), 0);
        encoder.set_buffer(4, Some(&synapse_weights.buffer), 0);
        encoder.set_buffer(5, Some(&synapse_active.buffer), 0);
        encoder.set_buffer(6, Some(&death_pressure.buffer), 0);
        encoder.set_buffer(7, Some(&connection_count.buffer), 0);
        encoder.set_buffer(8, Some(&weight_sum_fixed.buffer), 0);
        let num_neurons = self.capacity as u32;
        encoder.set_bytes(9, 4, &num_neurons as *const u32 as *const _);
        encoder.set_bytes(10, 4, &num_synapses as *const u32 as *const _);
        encoder.set_bytes(11, 4, &activity_threshold as *const f32 as *const _);
        encoder.set_bytes(12, 4, &weight_threshold as *const f32 as *const _);

        // Dispatch over synapses (Phase 1 operates per synapse)
        let threads_per_group = pipeline.max_total_threads_per_threadgroup().min(num_synapses as u64);
        let thread_groups = (num_synapses as u64).div_ceil(threads_per_group);
        encoder.dispatch_thread_groups(
            MTLSize::new(thread_groups, 1, 1),
            MTLSize::new(threads_per_group, 1, 1),
        );
    }

    /// Encode the finalize_death_pressure kernel (Phase 2: per-neuron pressure).
    ///
    /// Uses connection counts from Phase 1 to compute death pressure per neuron.
    /// Inactive + poorly connected neurons get high pressure.
    /// Session Q: combination_mode selects how weak+few connections combine:
    ///   0=max(weak,few), 1=weak*few, 2=(weak+few)/2
    #[allow(clippy::too_many_arguments)]
    pub fn encode_finalize_death_pressure(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        traces: &GpuBuffer<f32>,
        connection_count: &GpuBuffer<u32>,
        weight_sum_fixed: &GpuBuffer<u32>,
        death_pressure: &GpuBuffer<f32>,
        activity_threshold: f32,
        weight_threshold: f32,
        min_connections: f32,
        combination_mode: u32,
    ) {
        let alive = self.alive.as_ref().expect("neurogenesis not initialized");

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&traces.buffer), 0);
        encoder.set_buffer(1, Some(&alive.buffer), 0);
        encoder.set_buffer(2, Some(&connection_count.buffer), 0);
        encoder.set_buffer(3, Some(&weight_sum_fixed.buffer), 0);
        encoder.set_buffer(4, Some(&death_pressure.buffer), 0);
        let num_neurons = self.capacity as u32;
        encoder.set_bytes(5, 4, &num_neurons as *const u32 as *const _);
        encoder.set_bytes(6, 4, &activity_threshold as *const f32 as *const _);
        encoder.set_bytes(7, 4, &weight_threshold as *const f32 as *const _);
        encoder.set_bytes(8, 4, &min_connections as *const f32 as *const _);
        encoder.set_bytes(9, 4, &combination_mode as *const u32 as *const _);

        let threads_per_group = pipeline.max_total_threads_per_threadgroup().min(self.capacity as u64);
        let thread_groups = (self.capacity as u64).div_ceil(threads_per_group);
        encoder.dispatch_thread_groups(
            MTLSize::new(thread_groups, 1, 1),
            MTLSize::new(threads_per_group, 1, 1),
        );
    }

    /// Encode reset_grid_stats kernel — zeros grid_activity and grid_count.
    /// Session Q: grid_size is now a runtime parameter.
    pub fn encode_reset_grid_stats(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        grid_size: u32,
    ) {
        let grid_activity = self.ng_grid_activity.as_ref().expect("grid not initialized");
        let grid_count = self.ng_grid_count.as_ref().expect("grid not initialized");

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&grid_activity.buffer), 0);
        encoder.set_buffer(1, Some(&grid_count.buffer), 0);
        encoder.set_bytes(2, 4, &grid_size as *const u32 as *const _);

        // Dispatch over max grid cells to ensure all are zeroed
        let dispatch_cells = MAX_GRID_CELLS as u64;
        let threads_per_group = pipeline.max_total_threads_per_threadgroup().min(dispatch_cells);
        let thread_groups = dispatch_cells.div_ceil(threads_per_group);
        encoder.dispatch_thread_groups(
            MTLSize::new(thread_groups, 1, 1),
            MTLSize::new(threads_per_group, 1, 1),
        );
    }

    /// Encode reset_neuron_stats kernel — zeros connection_count and weight_sum_fixed.
    pub fn encode_reset_neuron_stats(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        connection_count: &GpuBuffer<u32>,
        weight_sum_fixed: &GpuBuffer<u32>,
    ) {
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&connection_count.buffer), 0);
        encoder.set_buffer(1, Some(&weight_sum_fixed.buffer), 0);
        let capacity = self.capacity as u32;
        encoder.set_bytes(2, 4, &capacity as *const u32 as *const _);

        let threads_per_group = pipeline.max_total_threads_per_threadgroup().min(self.capacity as u64);
        let thread_groups = (self.capacity as u64).div_ceil(threads_per_group);
        encoder.dispatch_thread_groups(
            MTLSize::new(thread_groups, 1, 1),
            MTLSize::new(threads_per_group, 1, 1),
        );
    }

    /// Returns true if this population has spike history (for synaptic delays)
    pub fn has_spike_history(&self) -> bool {
        self.spike_history.is_some()
    }

    /// Initialize spike history circular buffer for synaptic delays.
    ///
    /// `history_length` is the number of timesteps to remember (max_delay + 1).
    /// Allocates a buffer of size `count * history_length` and dispatches the
    /// init_spike_history kernel to zero it out.
    pub fn init_spike_history(
        &mut self,
        device: &GpuDevice,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        history_length: u32,
    ) {
        let metal_device = device.metal_device();
        let total_size = self.count as u32 * history_length;

        self.spike_history = Some(GpuBuffer::zeros(metal_device, total_size as usize));
        self.history_length = history_length;

        let spike_history = self.spike_history.as_ref().unwrap();

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&spike_history.buffer), 0);
        encoder.set_bytes(1, 4, &total_size as *const u32 as *const _);

        let threads = pipeline.max_total_threads_per_threadgroup().min(total_size as u64);
        let groups = (total_size as u64).div_ceil(threads);
        encoder.dispatch_thread_groups(
            MTLSize::new(groups, 1, 1),
            MTLSize::new(threads, 1, 1),
        );
    }

    /// Encode the update_spike_history kernel.
    ///
    /// Records current spike flags into the circular buffer at position
    /// `current_step % history_length`. Called after izhikevich_tick in the
    /// v2 cascade so delayed transmission can read past spikes.
    pub fn encode_update_spike_history(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        current_step: u32,
    ) {
        let spike_history = self.spike_history.as_ref()
            .expect("spike history not initialized (call init_spike_history)");

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&spike_history.buffer), 0);
        encoder.set_buffer(1, Some(&self.fired.buffer), 0);
        encoder.set_bytes(2, 4, &self.history_length as *const u32 as *const _);
        encoder.set_bytes(3, 4, &current_step as *const u32 as *const _);
        let num_neurons = self.count as u32;
        encoder.set_bytes(4, 4, &num_neurons as *const u32 as *const _);

        let threads = pipeline.max_total_threads_per_threadgroup().min(self.count as u64);
        let groups = (self.count as u64).div_ceil(threads);
        encoder.dispatch_thread_groups(
            MTLSize::new(groups, 1, 1),
            MTLSize::new(threads, 1, 1),
        );
    }

    /// Returns true if this population has neuron type data (inhibitory/excitatory)
    pub fn has_neuron_types(&self) -> bool {
        self.neuron_type.is_some()
    }

    /// Encode the init_neuron_types kernel.
    ///
    /// Sets neurons with index >= `inhibitory_start` as type 1 (inhibitory),
    /// all others as type 0 (excitatory).
    pub fn encode_init_neuron_types(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        inhibitory_start: u32,
    ) {
        let neuron_type = self.neuron_type.as_ref().expect("neuron_type buffer not initialized");

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&neuron_type.buffer), 0);
        let count = self.count as u32;
        encoder.set_bytes(1, 4, &count as *const u32 as *const _);
        encoder.set_bytes(2, 4, &inhibitory_start as *const u32 as *const _);

        let threads_per_group = pipeline.max_total_threads_per_threadgroup().min(self.count as u64);
        let thread_groups = (self.count as u64).div_ceil(threads_per_group);
        encoder.dispatch_thread_groups(
            MTLSize::new(thread_groups, 1, 1),
            MTLSize::new(threads_per_group, 1, 1),
        );
    }

    /// Set fast-spiking Izhikevich parameters for inhibitory neurons.
    ///
    /// Modifies param buffers from `start_idx` to `count` with fast-spiking values
    /// (a=0.1, b=0.2, c=-65, d=2). Only meaningful for Izhikevich populations.
    pub fn set_fast_spiking_params(&self, start_idx: usize) {
        if let PopulationParams::Izhikevich { a, b, c, d } = &self.params {
            let fs = IzhikevichParams::fast_spiking();
            let a_s = a.as_mut_slice();
            let b_s = b.as_mut_slice();
            let c_s = c.as_mut_slice();
            let d_s = d.as_mut_slice();
            for i in start_idx..self.count {
                a_s[i] = fs.a;
                b_s[i] = fs.b;
                c_s[i] = fs.c;
                d_s[i] = fs.d;
            }
        }
    }

    /// Get the reactive spike count signal
    pub fn spike_signal(&self) -> &Signal<u32> {
        &self.spike_count
    }

    /// Get current spike count
    pub fn get_spike_count(&self) -> u32 {
        self.spike_count.get()
    }

    /// Inject uniform current to all neurons
    pub fn inject_current(&self, value: f32) {
        let slice = self.i_ext.as_mut_slice();
        for i in slice.iter_mut() {
            *i += value;
        }
    }

    /// Inject current to specific neurons
    pub fn inject_sparse_current(&self, indices: &[usize], values: &[f32]) {
        let slice = self.i_ext.as_mut_slice();
        for (&idx, &val) in indices.iter().zip(values.iter()) {
            if idx < self.count {
                slice[idx] += val;
            }
        }
    }

    /// Encode the neuron integration kernel
    pub fn encode_tick(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        dt: f32,
    ) {
        encoder.set_compute_pipeline_state(pipeline);

        match &self.params {
            PopulationParams::Izhikevich { a, b, c, d } => {
                encoder.set_buffer(0, Some(&self.v.buffer), 0);
                encoder.set_buffer(1, Some(&self.u.as_ref().unwrap().buffer), 0);
                encoder.set_buffer(2, Some(&self.i_ext.buffer), 0);
                encoder.set_buffer(3, Some(&self.fired.buffer), 0);
                encoder.set_buffer(4, Some(&a.buffer), 0);
                encoder.set_buffer(5, Some(&b.buffer), 0);
                encoder.set_buffer(6, Some(&c.buffer), 0);
                encoder.set_buffer(7, Some(&d.buffer), 0);
                encoder.set_bytes(8, 4, &dt as *const f32 as *const _);
                let count = self.count as u32;
                encoder.set_bytes(9, 4, &count as *const u32 as *const _);
            }
            PopulationParams::LIF { tau_m, v_rest, v_thresh, v_reset, r } => {
                encoder.set_buffer(0, Some(&self.v.buffer), 0);
                encoder.set_buffer(1, Some(&self.i_ext.buffer), 0);
                encoder.set_buffer(2, Some(&self.fired.buffer), 0);
                encoder.set_buffer(3, Some(&tau_m.buffer), 0);
                encoder.set_buffer(4, Some(&v_rest.buffer), 0);
                encoder.set_buffer(5, Some(&v_thresh.buffer), 0);
                encoder.set_buffer(6, Some(&v_reset.buffer), 0);
                encoder.set_buffer(7, Some(&r.buffer), 0);
                encoder.set_bytes(8, 4, &dt as *const f32 as *const _);
                let count = self.count as u32;
                encoder.set_bytes(9, 4, &count as *const u32 as *const _);
            }
        }

        let threads_per_group = pipeline.max_total_threads_per_threadgroup().min(self.count as u64);
        let thread_groups = (self.count as u64).div_ceil(threads_per_group);

        encoder.dispatch_thread_groups(
            MTLSize::new(thread_groups, 1, 1),
            MTLSize::new(threads_per_group, 1, 1),
        );
    }

    /// Encode the v2 neuron integration kernel with oscillatory dynamics.
    ///
    /// Dispatches izhikevich_tick_v2 which adds burst-like theta/gamma
    /// oscillatory currents before Izhikevich integration. Only works
    /// for Izhikevich populations (panics for LIF).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_tick_v2(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        dt: f32,
        timestep: u32,
        theta_freq: f32,
        gamma_freq: f32,
        theta_amp: f32,
        gamma_amp: f32,
        theta_duty: f32,
        gamma_duty: f32,
    ) {
        encoder.set_compute_pipeline_state(pipeline);

        match &self.params {
            PopulationParams::Izhikevich { a, b, c, d } => {
                encoder.set_buffer(0, Some(&self.v.buffer), 0);
                encoder.set_buffer(1, Some(&self.u.as_ref().unwrap().buffer), 0);
                encoder.set_buffer(2, Some(&self.i_ext.buffer), 0);
                encoder.set_buffer(3, Some(&self.fired.buffer), 0);
                encoder.set_buffer(4, Some(&a.buffer), 0);
                encoder.set_buffer(5, Some(&b.buffer), 0);
                encoder.set_buffer(6, Some(&c.buffer), 0);
                encoder.set_buffer(7, Some(&d.buffer), 0);
                encoder.set_bytes(8, 4, &dt as *const f32 as *const _);
                let count = self.count as u32;
                encoder.set_bytes(9, 4, &count as *const u32 as *const _);
                // Oscillation parameters
                encoder.set_bytes(10, 4, &timestep as *const u32 as *const _);
                encoder.set_bytes(11, 4, &theta_freq as *const f32 as *const _);
                encoder.set_bytes(12, 4, &gamma_freq as *const f32 as *const _);
                encoder.set_bytes(13, 4, &theta_amp as *const f32 as *const _);
                encoder.set_bytes(14, 4, &gamma_amp as *const f32 as *const _);
                encoder.set_bytes(15, 4, &theta_duty as *const f32 as *const _);
                encoder.set_bytes(16, 4, &gamma_duty as *const f32 as *const _);
            }
            PopulationParams::LIF { .. } => {
                panic!("izhikevich_tick_v2 is only supported for Izhikevich populations");
            }
        }

        let threads_per_group = pipeline.max_total_threads_per_threadgroup().min(self.count as u64);
        let thread_groups = (self.count as u64).div_ceil(threads_per_group);

        encoder.dispatch_thread_groups(
            MTLSize::new(thread_groups, 1, 1),
            MTLSize::new(threads_per_group, 1, 1),
        );
    }

    /// Encode current reset kernel
    pub fn encode_reset_current(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
    ) {
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&self.i_ext.buffer), 0);
        let count = self.count as u32;
        encoder.set_bytes(1, 4, &count as *const u32 as *const _);

        let threads_per_group = pipeline.max_total_threads_per_threadgroup().min(self.count as u64);
        let thread_groups = (self.count as u64).div_ceil(threads_per_group);

        encoder.dispatch_thread_groups(
            MTLSize::new(thread_groups, 1, 1),
            MTLSize::new(threads_per_group, 1, 1),
        );
    }

    /// Update reactive spike signal (call after GPU work completes)
    pub fn update_spike_signal(&mut self) {
        let count = self.fired.count_nonzero() as u32;
        self.total_spikes += count as u64;
        self.spike_count.set(count);
    }

    /// Get voltage array (for visualization)
    pub fn get_voltages(&self) -> Vec<f32> {
        self.v.read()
    }

    /// Get fired indices
    pub fn get_fired_indices(&self) -> Vec<usize> {
        self.fired
            .as_slice()
            .iter()
            .enumerate()
            .filter_map(|(i, &f)| if f > 0 { Some(i) } else { None })
            .collect()
    }

    /// Reset population to initial state
    pub fn reset(&mut self) {
        let initial_v = match &self.params {
            PopulationParams::Izhikevich { b, .. } => {
                let b_val = b.get(0);
                if let Some(u) = &self.u {
                    u.fill(-65.0 * b_val);
                }
                -65.0
            }
            PopulationParams::LIF { v_rest, .. } => v_rest.get(0),
        };

        self.v.fill(initial_v);
        self.i_ext.fill(0.0);
        self.fired.fill(0);
        if let Some(ref history) = self.spike_history {
            history.fill(0);
        }
        self.total_spikes = 0;
        self.spike_count.set(0);
    }

    /// Total spikes since creation/reset
    pub fn total_spikes(&self) -> u64 {
        self.total_spikes
    }
}
