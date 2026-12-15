//! Neurogenesis — GPU-accelerated neuron birth, death, and wiring
//!
//! Dispatches the neurogenesis.metal kernels:
//! - `birth_neurons` — activate dead slots in high-pressure regions
//! - `kill_neurons` — deactivate neurons with high death pressure
//! - `disconnect_dead` — prune synapses to/from dead neurons
//! - `wire_newborn` — create initial local connections for newborns
//! - `count_alive` — GPU atomic reduction of alive mask
//! - `mark_newborns` — diff alive_before vs alive_after
//!
//! The full cycle (neurogenesis_update):
//! 1. Compute regional activity + birth/death pressures
//! 2. Snapshot alive mask
//! 3. Birth neurons in high-demand regions
//! 4. Kill inactive, poorly-connected neurons
//! 5. Mark which neurons are newborn (diff of snapshots)
//! 6. Disconnect synapses to/from dead neurons
//! 7. Wire newborns to nearby active neurons
//! 8. Count alive, update statistics
//!
//! "The network decides how much scale it needs" — Session 30

use metal::MTLSize;
use crate::{GpuDevice, GpuBuffer, GpuPopulation, GpuSynapseGroup, KernelRegistry, GRID_SIZE};
use brain_core::{NeurogenesisParams, Result};

/// Session Q: Metal kernel parameters that were previously hardcoded #define constants.
/// These are computed adaptively from network state in free mode.
#[derive(Debug, Clone)]
pub struct KernelParams {
    /// Grid size for spatial binning (default 8, adaptive range 4-16)
    pub grid_size: u32,
    /// Death pressure combination mode: 0=max(weak,few), 1=weak*few, 2=(weak+few)/2
    pub combination_mode: u32,
    /// Birth probability sigmoid steepness (default 4.0, 0=uniform, high=step)
    pub birth_sigmoid_k: f32,
}

impl Default for KernelParams {
    fn default() -> Self {
        Self {
            grid_size: GRID_SIZE as u32,
            combination_mode: 0,     // max — original behavior
            birth_sigmoid_k: 4.0,    // moderate sigmoid
        }
    }
}

/// Result of a neurogenesis update cycle
#[derive(Debug, Clone)]
pub struct NeurogenesisResult {
    /// Number of neurons born this cycle
    pub born: u32,
    /// Number of neurons killed this cycle
    pub died: u32,
    /// Number of synapses disconnected (from dead neurons)
    pub disconnected: u32,
    /// Number of synapses wired to newborns
    pub wired: u32,
    /// Current alive count after the cycle
    pub alive_count: u32,
}

/// Neurogenesis manager — holds scratch GPU buffers for birth/death/wiring operations.
///
/// Create one per population that uses neurogenesis.
pub struct NeurogenesisManager {
    // Atomic counters (single-element buffers)
    pub birth_count: GpuBuffer<u32>,
    pub death_count: GpuBuffer<u32>,
    pub disconnect_count: GpuBuffer<u32>,
    pub wire_count: GpuBuffer<u32>,
    pub alive_count_buf: GpuBuffer<u32>,

    // Per-neuron scratch buffers (capacity-sized)
    pub is_newborn: GpuBuffer<u32>,
    pub alive_before: GpuBuffer<u32>,
    pub connection_count: GpuBuffer<u32>,
    pub weight_sum_fixed: GpuBuffer<u32>,

    // Statistics
    pub total_born: u64,
    pub total_died: u64,
    pub peak_alive: usize,
}

impl NeurogenesisManager {
    /// Create neurogenesis scratch buffers for a population with given capacity.
    pub fn new(device: &GpuDevice, capacity: usize) -> Self {
        let metal = device.metal_device();
        Self {
            birth_count: GpuBuffer::zeros(metal, 1),
            death_count: GpuBuffer::zeros(metal, 1),
            disconnect_count: GpuBuffer::zeros(metal, 1),
            wire_count: GpuBuffer::zeros(metal, 1),
            alive_count_buf: GpuBuffer::zeros(metal, 1),
            is_newborn: GpuBuffer::zeros(metal, capacity),
            alive_before: GpuBuffer::zeros(metal, capacity),
            connection_count: GpuBuffer::zeros(metal, capacity),
            weight_sum_fixed: GpuBuffer::zeros(metal, capacity),
            total_born: 0,
            total_died: 0,
            peak_alive: 0,
        }
    }

    /// Dispatch `birth_neurons` kernel — activate dead slots in high-pressure regions.
    ///
    /// Dead neuron slots (alive=0) are assigned to random high-pressure grid cells.
    /// Birth probability uses sigmoid mapping (Session Q). New neurons get randomized
    /// positions within the target cell and default Izhikevich state.
    ///
    /// Returns the number of neurons born.
    #[allow(clippy::too_many_arguments)]
    pub fn gpu_birth_neurons(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        pop: &GpuPopulation,
        traces: &GpuBuffer<f32>,
        pressure_threshold: f32,
        max_births: u32,
        v_init: f32,
        u_init: f32,
        seed: u32,
        kernel_params: &KernelParams,
    ) -> Result<u32> {
        let alive = pop.alive.as_ref().expect("neurogenesis not initialized");
        let pos_x = pop.pos_x.as_ref().expect("positions not initialized");
        let pos_y = pop.pos_y.as_ref().expect("positions not initialized");
        let pos_z = pop.pos_z.as_ref().expect("positions not initialized");
        let birth_pressure = pop.ng_birth_pressure.as_ref().expect("birth pressure not initialized");
        let u_buf = pop.u.as_ref().expect("u buffer not initialized");

        self.birth_count.fill(0u32);

        let pipeline = kernels.get("birth_neurons")?;
        let command_buffer = device.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&alive.buffer), 0);
        encoder.set_buffer(1, Some(&pos_x.buffer), 0);
        encoder.set_buffer(2, Some(&pos_y.buffer), 0);
        encoder.set_buffer(3, Some(&pos_z.buffer), 0);
        encoder.set_buffer(4, Some(&pop.v.buffer), 0);
        encoder.set_buffer(5, Some(&u_buf.buffer), 0);
        encoder.set_buffer(6, Some(&traces.buffer), 0);
        encoder.set_buffer(7, Some(&birth_pressure.buffer), 0);
        encoder.set_buffer(8, Some(&self.birth_count.buffer), 0);
        let max_neurons = pop.capacity as u32;
        encoder.set_bytes(9, 4, &max_neurons as *const u32 as *const _);
        encoder.set_bytes(10, 4, &max_births as *const u32 as *const _);
        encoder.set_bytes(11, 4, &pressure_threshold as *const f32 as *const _);
        encoder.set_bytes(12, 4, &v_init as *const f32 as *const _);
        encoder.set_bytes(13, 4, &u_init as *const f32 as *const _);
        encoder.set_bytes(14, 4, &seed as *const u32 as *const _);
        encoder.set_bytes(15, 4, &kernel_params.grid_size as *const u32 as *const _);
        encoder.set_bytes(16, 4, &kernel_params.birth_sigmoid_k as *const f32 as *const _);

        let threads = pipeline.max_total_threads_per_threadgroup().min(pop.capacity as u64);
        let groups = (pop.capacity as u64).div_ceil(threads);
        encoder.dispatch_thread_groups(
            MTLSize::new(groups, 1, 1),
            MTLSize::new(threads, 1, 1),
        );

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        Ok(self.birth_count.get(0))
    }

    /// Dispatch `kill_neurons` kernel — deactivate neurons with high death pressure.
    ///
    /// Neurons with death pressure above threshold are probabilistically killed.
    /// Kill probability scales with pressure. Limited to max_deaths per step.
    ///
    /// Returns the number of neurons killed.
    pub fn gpu_kill_neurons(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        pop: &GpuPopulation,
        pressure_threshold: f32,
        max_deaths: u32,
        seed: u32,
    ) -> Result<u32> {
        let alive = pop.alive.as_ref().expect("neurogenesis not initialized");
        let death_pressure = pop.ng_death_pressure.as_ref().expect("death pressure not initialized");

        self.death_count.fill(0u32);

        let pipeline = kernels.get("kill_neurons")?;
        let command_buffer = device.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&alive.buffer), 0);
        encoder.set_buffer(1, Some(&death_pressure.buffer), 0);
        encoder.set_buffer(2, Some(&self.death_count.buffer), 0);
        let num_neurons = pop.capacity as u32;
        encoder.set_bytes(3, 4, &num_neurons as *const u32 as *const _);
        encoder.set_bytes(4, 4, &max_deaths as *const u32 as *const _);
        encoder.set_bytes(5, 4, &pressure_threshold as *const f32 as *const _);
        encoder.set_bytes(6, 4, &seed as *const u32 as *const _);

        let threads = pipeline.max_total_threads_per_threadgroup().min(pop.capacity as u64);
        let groups = (pop.capacity as u64).div_ceil(threads);
        encoder.dispatch_thread_groups(
            MTLSize::new(groups, 1, 1),
            MTLSize::new(threads, 1, 1),
        );

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        Ok(self.death_count.get(0))
    }

    /// Dispatch `disconnect_dead` kernel — prune synapses to/from dead neurons.
    ///
    /// Any synapse where either pre or post neuron is dead (alive=0) gets deactivated.
    ///
    /// Returns the number of synapses disconnected.
    pub fn gpu_disconnect_dead(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        group: &GpuSynapseGroup,
        pop: &GpuPopulation,
    ) -> Result<u32> {
        let alive = pop.alive.as_ref().expect("neurogenesis not initialized");
        let synapse_active = group.active.as_ref().expect("active buffer not initialized");

        self.disconnect_count.fill(0u32);

        let pipeline = kernels.get("disconnect_dead")?;
        let command_buffer = device.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&synapse_active.buffer), 0);
        encoder.set_buffer(1, Some(&group.pre_indices.buffer), 0);
        encoder.set_buffer(2, Some(&group.post_indices.buffer), 0);
        encoder.set_buffer(3, Some(&alive.buffer), 0);
        encoder.set_buffer(4, Some(&self.disconnect_count.buffer), 0);
        let num_synapses = group.count as u32;
        encoder.set_bytes(5, 4, &num_synapses as *const u32 as *const _);

        let threads = pipeline.max_total_threads_per_threadgroup().min(group.count as u64);
        let groups = (group.count as u64).div_ceil(threads);
        encoder.dispatch_thread_groups(
            MTLSize::new(groups, 1, 1),
            MTLSize::new(threads, 1, 1),
        );

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        Ok(self.disconnect_count.get(0))
    }

    /// Dispatch `wire_newborn` kernel — create initial connections for newborn neurons.
    ///
    /// Inactive synapse slots are randomly assigned to newborn neurons. Each newborn
    /// gets connections to nearby alive neurons with direction controlled by outgoing_ratio.
    /// Distance is checked against max_distance.
    ///
    /// Returns the number of synapses wired.
    #[allow(clippy::too_many_arguments)]
    pub fn gpu_wire_newborn(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        group: &GpuSynapseGroup,
        pop: &GpuPopulation,
        connections_per_newborn: u32,
        max_distance: f32,
        initial_weight: f32,
        seed: u32,
        outgoing_ratio: f32,
    ) -> Result<u32> {
        let alive = pop.alive.as_ref().expect("neurogenesis not initialized");
        let synapse_active = group.active.as_ref().expect("active buffer not initialized");
        let synapse_distance = group.distance.as_ref().expect("distance buffer not initialized");
        let pos_x = pop.pos_x.as_ref().expect("positions not initialized");
        let pos_y = pop.pos_y.as_ref().expect("positions not initialized");
        let pos_z = pop.pos_z.as_ref().expect("positions not initialized");

        self.wire_count.fill(0u32);

        let pipeline = kernels.get("wire_newborn")?;
        let command_buffer = device.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&synapse_active.buffer), 0);
        encoder.set_buffer(1, Some(&group.pre_indices.buffer), 0);
        encoder.set_buffer(2, Some(&group.post_indices.buffer), 0);
        encoder.set_buffer(3, Some(&group.weights.buffer), 0);
        encoder.set_buffer(4, Some(&synapse_distance.buffer), 0);
        encoder.set_buffer(5, Some(&group.eligibility.buffer), 0);
        encoder.set_buffer(6, Some(&alive.buffer), 0);
        encoder.set_buffer(7, Some(&self.is_newborn.buffer), 0);
        encoder.set_buffer(8, Some(&pos_x.buffer), 0);
        encoder.set_buffer(9, Some(&pos_y.buffer), 0);
        encoder.set_buffer(10, Some(&pos_z.buffer), 0);
        encoder.set_buffer(11, Some(&self.wire_count.buffer), 0);
        let num_synapses = group.count as u32;
        encoder.set_bytes(12, 4, &num_synapses as *const u32 as *const _);
        let num_neurons = pop.capacity as u32;
        encoder.set_bytes(13, 4, &num_neurons as *const u32 as *const _);
        encoder.set_bytes(14, 4, &connections_per_newborn as *const u32 as *const _);
        encoder.set_bytes(15, 4, &max_distance as *const f32 as *const _);
        encoder.set_bytes(16, 4, &initial_weight as *const f32 as *const _);
        encoder.set_bytes(17, 4, &seed as *const u32 as *const _);
        encoder.set_bytes(18, 4, &outgoing_ratio as *const f32 as *const _);

        let threads = pipeline.max_total_threads_per_threadgroup().min(group.count as u64);
        let groups = (group.count as u64).div_ceil(threads);
        encoder.dispatch_thread_groups(
            MTLSize::new(groups, 1, 1),
            MTLSize::new(threads, 1, 1),
        );

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        Ok(self.wire_count.get(0))
    }

    /// Dispatch `count_alive` kernel — GPU atomic reduction of alive mask.
    ///
    /// Returns the number of alive neurons.
    pub fn gpu_count_alive(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        pop: &GpuPopulation,
    ) -> Result<u32> {
        let alive = pop.alive.as_ref().expect("neurogenesis not initialized");

        self.alive_count_buf.fill(0u32);

        let pipeline = kernels.get("count_alive")?;
        let command_buffer = device.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&alive.buffer), 0);
        encoder.set_buffer(1, Some(&self.alive_count_buf.buffer), 0);
        let capacity = pop.capacity as u32;
        encoder.set_bytes(2, 4, &capacity as *const u32 as *const _);

        let threads = pipeline.max_total_threads_per_threadgroup().min(pop.capacity as u64);
        let groups = (pop.capacity as u64).div_ceil(threads);
        encoder.dispatch_thread_groups(
            MTLSize::new(groups, 1, 1),
            MTLSize::new(threads, 1, 1),
        );

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        Ok(self.alive_count_buf.get(0))
    }

    /// Dispatch `mark_newborns` kernel — diff alive_before vs alive_after.
    ///
    /// Must be called after snapshotting alive → alive_before and running
    /// birth/kill neurons. Sets is_newborn[i] = 1 where alive changed from 0→1.
    pub fn gpu_mark_newborns(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        pop: &GpuPopulation,
    ) -> Result<()> {
        let alive = pop.alive.as_ref().expect("neurogenesis not initialized");

        let pipeline = kernels.get("mark_newborns")?;
        let command_buffer = device.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&self.alive_before.buffer), 0);
        encoder.set_buffer(1, Some(&alive.buffer), 0);
        encoder.set_buffer(2, Some(&self.is_newborn.buffer), 0);
        let capacity = pop.capacity as u32;
        encoder.set_bytes(3, 4, &capacity as *const u32 as *const _);

        let threads = pipeline.max_total_threads_per_threadgroup().min(pop.capacity as u64);
        let groups = (pop.capacity as u64).div_ceil(threads);
        encoder.dispatch_thread_groups(
            MTLSize::new(groups, 1, 1),
            MTLSize::new(threads, 1, 1),
        );

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        Ok(())
    }

    /// Snapshot the alive buffer for later newborn detection.
    ///
    /// Copies pop.alive → self.alive_before (CPU-side copy of shared memory).
    pub fn snapshot_alive(&self, pop: &GpuPopulation) {
        let alive = pop.alive.as_ref().expect("neurogenesis not initialized");
        let src = alive.as_slice();
        let dst = self.alive_before.as_mut_slice();
        dst[..pop.capacity].copy_from_slice(&src[..pop.capacity]);
    }

    /// Run a full neurogenesis update cycle on a population.
    ///
    /// Full cycle:
    /// 1. Reset grid stats
    /// 2. Compute regional activity from traces
    /// 3. Compute birth pressure
    /// 4. Reset neuron stats (for death pressure)
    /// 5. Compute death pressure (Phase 1: connections, Phase 2: finalize)
    /// 6. Snapshot alive mask
    /// 7. Birth neurons → Kill neurons → Mark newborns
    /// 8. Disconnect dead synapses
    /// 9. Wire newborn neurons
    /// 10. Count alive, update statistics
    ///
    /// Session Q: `kernel_params` controls Metal shader behavior that was previously
    /// hardcoded as #define constants (grid_size, combination_mode, birth_sigmoid_k).
    #[allow(clippy::too_many_arguments)]
    pub fn neurogenesis_update(
        &mut self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        pop: &GpuPopulation,
        group: &GpuSynapseGroup,
        traces: &GpuBuffer<f32>,
        params: &NeurogenesisParams,
        alive_count: usize,
        seed: u32,
        kernel_params: &KernelParams,
    ) -> Result<NeurogenesisResult> {
        let synapse_active = group.active.as_ref().expect("active buffer not initialized");
        let grid_size = kernel_params.grid_size;
        let grid_cells = (grid_size * grid_size * grid_size) as usize;

        // === Phase 1: Compute pressures (single command buffer) ===
        {
            let command_buffer = device.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();

            // Reset grid stats
            let reset_grid = kernels.get("reset_grid_stats")?;
            pop.encode_reset_grid_stats(encoder, reset_grid, grid_size);

            // Compute regional activity
            let regional = kernels.get("compute_regional_activity")?;
            pop.encode_compute_regional_activity(encoder, regional, traces, grid_size);

            // Compute birth pressure
            let birth_p = kernels.get("compute_birth_pressure")?;
            // Scale min_neurons_per_cell with network size and grid resolution
            let min_neurons_per_cell = (alive_count as u32 / grid_cells as u32).max(1);
            pop.encode_compute_birth_pressure(
                encoder,
                birth_p,
                params.birth_threshold,
                min_neurons_per_cell,
                grid_size,
            );

            // Reset neuron stats for death pressure
            let reset_neuron = kernels.get("reset_neuron_stats")?;
            pop.encode_reset_neuron_stats(
                encoder,
                reset_neuron,
                &self.connection_count,
                &self.weight_sum_fixed,
            );

            // Compute death pressure Phase 1 (per-synapse connection counting)
            let death_p = kernels.get("compute_death_pressure")?;
            let death_pressure = pop.ng_death_pressure.as_ref().expect("death pressure not initialized");
            pop.encode_compute_death_pressure(
                encoder,
                death_p,
                traces,
                &group.pre_indices,
                &group.post_indices,
                &group.weights,
                synapse_active,
                death_pressure,
                &self.connection_count,
                &self.weight_sum_fixed,
                group.count as u32,
                params.birth_threshold, // use same activity threshold for consistency
                params.weight_threshold,
            );

            // Compute death pressure Phase 2 (per-neuron finalization)
            let finalize = kernels.get("finalize_death_pressure")?;
            pop.encode_finalize_death_pressure(
                encoder,
                finalize,
                traces,
                &self.connection_count,
                &self.weight_sum_fixed,
                death_pressure,
                params.birth_threshold,
                params.weight_threshold,
                params.min_connection_count,
                kernel_params.combination_mode,
            );

            encoder.end_encoding();
            command_buffer.commit();
            command_buffer.wait_until_completed();
        }

        // === Phase 2: Snapshot alive mask (CPU-side) ===
        self.snapshot_alive(pop);

        // === Phase 3: Birth, Kill, Mark, Disconnect, Wire (single command buffer) ===
        // These are sequential dispatches within one encoder — Metal guarantees ordering.
        let born;
        let died;
        let disconnected;
        let wired;
        {
            let alive = pop.alive.as_ref().expect("neurogenesis not initialized");
            let death_pressure = pop.ng_death_pressure.as_ref().expect("death pressure not initialized");
            let birth_pressure = pop.ng_birth_pressure.as_ref().expect("birth pressure not initialized");
            let pos_x = pop.pos_x.as_ref().expect("positions not initialized");
            let pos_y = pop.pos_y.as_ref().expect("positions not initialized");
            let pos_z = pop.pos_z.as_ref().expect("positions not initialized");
            let u_buf = pop.u.as_ref().expect("u buffer not initialized");
            let synapse_distance = group.distance.as_ref().expect("distance buffer not initialized");

            // Reset counters
            self.birth_count.fill(0u32);
            self.death_count.fill(0u32);
            self.disconnect_count.fill(0u32);
            self.wire_count.fill(0u32);
            self.alive_count_buf.fill(0u32);

            let command_buffer = device.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();

            // Birth neurons
            let birth_pipeline = kernels.get("birth_neurons")?;
            encoder.set_compute_pipeline_state(birth_pipeline);
            encoder.set_buffer(0, Some(&alive.buffer), 0);
            encoder.set_buffer(1, Some(&pos_x.buffer), 0);
            encoder.set_buffer(2, Some(&pos_y.buffer), 0);
            encoder.set_buffer(3, Some(&pos_z.buffer), 0);
            encoder.set_buffer(4, Some(&pop.v.buffer), 0);
            encoder.set_buffer(5, Some(&u_buf.buffer), 0);
            encoder.set_buffer(6, Some(&traces.buffer), 0);
            encoder.set_buffer(7, Some(&birth_pressure.buffer), 0);
            encoder.set_buffer(8, Some(&self.birth_count.buffer), 0);
            let max_neurons = pop.capacity as u32;
            encoder.set_bytes(9, 4, &max_neurons as *const u32 as *const _);
            encoder.set_bytes(10, 4, &params.max_births_per_step as *const u32 as *const _);
            encoder.set_bytes(11, 4, &params.birth_threshold as *const f32 as *const _);
            let v_init = -65.0f32;
            let u_init = -65.0f32 * 0.2; // b * v_init for regular spiking
            encoder.set_bytes(12, 4, &v_init as *const f32 as *const _);
            encoder.set_bytes(13, 4, &u_init as *const f32 as *const _);
            encoder.set_bytes(14, 4, &seed as *const u32 as *const _);
            encoder.set_bytes(15, 4, &grid_size as *const u32 as *const _);
            encoder.set_bytes(16, 4, &kernel_params.birth_sigmoid_k as *const f32 as *const _);
            let threads = birth_pipeline.max_total_threads_per_threadgroup().min(pop.capacity as u64);
            let groups = (pop.capacity as u64).div_ceil(threads);
            encoder.dispatch_thread_groups(
                MTLSize::new(groups, 1, 1),
                MTLSize::new(threads, 1, 1),
            );

            // Kill neurons
            let kill_pipeline = kernels.get("kill_neurons")?;
            encoder.set_compute_pipeline_state(kill_pipeline);
            encoder.set_buffer(0, Some(&alive.buffer), 0);
            encoder.set_buffer(1, Some(&death_pressure.buffer), 0);
            encoder.set_buffer(2, Some(&self.death_count.buffer), 0);
            let num_neurons = pop.capacity as u32;
            encoder.set_bytes(3, 4, &num_neurons as *const u32 as *const _);
            encoder.set_bytes(4, 4, &params.max_deaths_per_step as *const u32 as *const _);
            let death_threshold = params.death_percentile; // use as pressure threshold
            encoder.set_bytes(5, 4, &death_threshold as *const f32 as *const _);
            let kill_seed = seed.wrapping_add(12345);
            encoder.set_bytes(6, 4, &kill_seed as *const u32 as *const _);
            let threads = kill_pipeline.max_total_threads_per_threadgroup().min(pop.capacity as u64);
            let groups = (pop.capacity as u64).div_ceil(threads);
            encoder.dispatch_thread_groups(
                MTLSize::new(groups, 1, 1),
                MTLSize::new(threads, 1, 1),
            );

            // Mark newborns
            let mark_pipeline = kernels.get("mark_newborns")?;
            encoder.set_compute_pipeline_state(mark_pipeline);
            encoder.set_buffer(0, Some(&self.alive_before.buffer), 0);
            encoder.set_buffer(1, Some(&alive.buffer), 0);
            encoder.set_buffer(2, Some(&self.is_newborn.buffer), 0);
            let capacity = pop.capacity as u32;
            encoder.set_bytes(3, 4, &capacity as *const u32 as *const _);
            let threads = mark_pipeline.max_total_threads_per_threadgroup().min(pop.capacity as u64);
            let groups = (pop.capacity as u64).div_ceil(threads);
            encoder.dispatch_thread_groups(
                MTLSize::new(groups, 1, 1),
                MTLSize::new(threads, 1, 1),
            );

            // Disconnect dead
            let disconnect_pipeline = kernels.get("disconnect_dead")?;
            encoder.set_compute_pipeline_state(disconnect_pipeline);
            encoder.set_buffer(0, Some(&synapse_active.buffer), 0);
            encoder.set_buffer(1, Some(&group.pre_indices.buffer), 0);
            encoder.set_buffer(2, Some(&group.post_indices.buffer), 0);
            encoder.set_buffer(3, Some(&alive.buffer), 0);
            encoder.set_buffer(4, Some(&self.disconnect_count.buffer), 0);
            let num_synapses = group.count as u32;
            encoder.set_bytes(5, 4, &num_synapses as *const u32 as *const _);
            let threads = disconnect_pipeline.max_total_threads_per_threadgroup().min(group.count as u64);
            let groups = (group.count as u64).div_ceil(threads);
            encoder.dispatch_thread_groups(
                MTLSize::new(groups, 1, 1),
                MTLSize::new(threads, 1, 1),
            );

            // Wire newborn
            let wire_pipeline = kernels.get("wire_newborn")?;
            encoder.set_compute_pipeline_state(wire_pipeline);
            encoder.set_buffer(0, Some(&synapse_active.buffer), 0);
            encoder.set_buffer(1, Some(&group.pre_indices.buffer), 0);
            encoder.set_buffer(2, Some(&group.post_indices.buffer), 0);
            encoder.set_buffer(3, Some(&group.weights.buffer), 0);
            encoder.set_buffer(4, Some(&synapse_distance.buffer), 0);
            encoder.set_buffer(5, Some(&group.eligibility.buffer), 0);
            encoder.set_buffer(6, Some(&alive.buffer), 0);
            encoder.set_buffer(7, Some(&self.is_newborn.buffer), 0);
            encoder.set_buffer(8, Some(&pos_x.buffer), 0);
            encoder.set_buffer(9, Some(&pos_y.buffer), 0);
            encoder.set_buffer(10, Some(&pos_z.buffer), 0);
            encoder.set_buffer(11, Some(&self.wire_count.buffer), 0);
            let num_synapses = group.count as u32;
            encoder.set_bytes(12, 4, &num_synapses as *const u32 as *const _);
            let num_neurons = pop.capacity as u32;
            encoder.set_bytes(13, 4, &num_neurons as *const u32 as *const _);
            encoder.set_bytes(14, 4, &params.connections_per_newborn as *const u32 as *const _);
            encoder.set_bytes(15, 4, &params.newborn_max_distance as *const f32 as *const _);
            encoder.set_bytes(16, 4, &params.newborn_initial_weight as *const f32 as *const _);
            let wire_seed = seed.wrapping_add(67890);
            encoder.set_bytes(17, 4, &wire_seed as *const u32 as *const _);
            encoder.set_bytes(18, 4, &params.outgoing_ratio as *const f32 as *const _);
            let threads = wire_pipeline.max_total_threads_per_threadgroup().min(group.count as u64);
            let groups = (group.count as u64).div_ceil(threads);
            encoder.dispatch_thread_groups(
                MTLSize::new(groups, 1, 1),
                MTLSize::new(threads, 1, 1),
            );

            // Count alive
            let count_pipeline = kernels.get("count_alive")?;
            encoder.set_compute_pipeline_state(count_pipeline);
            encoder.set_buffer(0, Some(&alive.buffer), 0);
            encoder.set_buffer(1, Some(&self.alive_count_buf.buffer), 0);
            let capacity = pop.capacity as u32;
            encoder.set_bytes(2, 4, &capacity as *const u32 as *const _);
            let threads = count_pipeline.max_total_threads_per_threadgroup().min(pop.capacity as u64);
            let groups = (pop.capacity as u64).div_ceil(threads);
            encoder.dispatch_thread_groups(
                MTLSize::new(groups, 1, 1),
                MTLSize::new(threads, 1, 1),
            );

            encoder.end_encoding();
            command_buffer.commit();
            command_buffer.wait_until_completed();

            born = self.birth_count.get(0);
            died = self.death_count.get(0);
            disconnected = self.disconnect_count.get(0);
            wired = self.wire_count.get(0);
        }

        let alive_count = self.alive_count_buf.get(0);

        // Update statistics
        self.total_born += born as u64;
        self.total_died += died as u64;
        if alive_count as usize > self.peak_alive {
            self.peak_alive = alive_count as usize;
        }

        Ok(NeurogenesisResult {
            born,
            died,
            disconnected,
            wired,
            alive_count,
        })
    }
}
