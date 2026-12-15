//! Structural plasticity — GPU-accelerated synapse pruning and growth
//!
//! Dispatches the structural.metal kernels:
//! - `prune_synapses` — weight-based pruning with distance bias
//! - `build_weight_histogram` + `compute_percentile_from_histogram` — percentile pruning
//! - `count_active` — count surviving synapses
//! - `compute_trace_stats` — parallel trace sum/count for growth threshold
//! - `compute_growth_threshold` — derive activity threshold from trace stats
//! - `grow_synapses` — co-active synapse growth with distance cost
//!
//! Key insight (Session 35): weight-based pruning > activity-based.
//! Cambridge insight: distance = cost, not prohibition. Target ~70% density.

use metal::MTLSize;
use crate::{GpuDevice, GpuBuffer, GpuPopulation, GpuSynapseGroup, KernelRegistry};
use brain_core::{PlasticityParams, Result};

/// Number of bins in the weight histogram (must match HISTOGRAM_BINS in structural.metal)
const HISTOGRAM_BINS: usize = 256;

/// Bind the optional endpoint masks for both forms of the growth kernel.
/// With neurogenesis disabled the population is dense. Bind a dummy word
/// for Metal validation and leave that population's flag clear.
pub(crate) fn bind_growth_masks(
    encoder: &metal::ComputeCommandEncoderRef,
    pre: Option<&GpuBuffer<u32>>,
    post: Option<&GpuBuffer<u32>>,
) {
    let mut flags = 0u32;
    for (bit, mask) in [(0, pre), (1, post)] {
        if let Some(alive) = mask {
            encoder.set_buffer(24 + bit, Some(&alive.buffer), 0);
            flags |= 1 << bit;
        } else {
            encoder.set_bytes(24 + bit, 4, &0u32 as *const u32 as *const _);
        }
    }
    encoder.set_bytes(26, 4, &flags as *const u32 as *const _);
}

/// Structural plasticity operations on a synapse group.
///
/// Holds temporary GPU buffers used across pruning/growth operations.
/// Create one per synapse group that uses structural plasticity.
pub struct StructuralPlasticity {
    /// Atomic counter for prune operations
    pub prune_count: GpuBuffer<u32>,
    /// Weight histogram (256 bins)
    pub histogram: GpuBuffer<u32>,
    /// Result buffer for percentile computation (single f32)
    pub percentile_result: GpuBuffer<f32>,
    /// Atomic counter for active count
    pub active_count: GpuBuffer<u32>,
    /// Fixed-point sum of pre traces (for growth threshold)
    pub pre_sum_fixed: GpuBuffer<u32>,
    /// Count of above-threshold pre traces
    pub pre_count: GpuBuffer<u32>,
    /// Fixed-point sum of post traces (for growth threshold)
    pub post_sum_fixed: GpuBuffer<u32>,
    /// Count of above-threshold post traces
    pub post_count: GpuBuffer<u32>,
    /// Growth threshold result (single f32)
    pub growth_threshold: GpuBuffer<f32>,
    /// Atomic counter for grow operations
    pub grow_count: GpuBuffer<u32>,
}

impl StructuralPlasticity {
    /// Create structural plasticity scratch buffers for a synapse group
    pub fn new(device: &GpuDevice) -> Self {
        let metal = device.metal_device();
        Self {
            prune_count: GpuBuffer::zeros(metal, 1),
            histogram: GpuBuffer::zeros(metal, HISTOGRAM_BINS),
            percentile_result: GpuBuffer::zeros(metal, 1),
            active_count: GpuBuffer::zeros(metal, 1),
            pre_sum_fixed: GpuBuffer::zeros(metal, 1),
            pre_count: GpuBuffer::zeros(metal, 1),
            post_sum_fixed: GpuBuffer::zeros(metal, 1),
            post_count: GpuBuffer::zeros(metal, 1),
            growth_threshold: GpuBuffer::zeros(metal, 1),
            grow_count: GpuBuffer::zeros(metal, 1),
        }
    }

    /// Prune synapses by absolute weight threshold with distance bias.
    ///
    /// Dispatches `prune_synapses` kernel: marks synapses as inactive where
    /// weight < base_threshold * (1 + distance_bias * distance).
    ///
    /// Returns the number of synapses pruned.
    pub fn gpu_prune_weight_based(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        group: &GpuSynapseGroup,
        base_threshold: f32,
        distance_bias: f32,
        max_prune: u32,
    ) -> Result<u32> {
        let active = group.active.as_ref().expect("active buffer not initialized");
        let distance = group.distance.as_ref().expect("distance buffer not initialized");

        // Reset prune counter
        self.prune_count.fill(0u32);

        let pipeline = kernels.get("prune_synapses")?;
        let command_buffer = device.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&active.buffer), 0);
        encoder.set_buffer(1, Some(&group.weights.buffer), 0);
        encoder.set_buffer(2, Some(&distance.buffer), 0);
        encoder.set_buffer(3, Some(&self.prune_count.buffer), 0);
        encoder.set_bytes(4, 4, &base_threshold as *const f32 as *const _);
        encoder.set_bytes(5, 4, &distance_bias as *const f32 as *const _);
        let capacity = group.count as u32;
        encoder.set_bytes(6, 4, &capacity as *const u32 as *const _);
        encoder.set_bytes(7, 4, &max_prune as *const u32 as *const _);

        let threads = pipeline.max_total_threads_per_threadgroup().min(group.count as u64);
        let groups = (group.count as u64).div_ceil(threads);
        encoder.dispatch_thread_groups(
            MTLSize::new(groups, 1, 1),
            MTLSize::new(threads, 1, 1),
        );

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        Ok(self.prune_count.get(0))
    }

    /// Build a 256-bin histogram of active synapse weights.
    ///
    /// Maps weights in [0, 1] to bins. Only includes active synapses.
    /// The histogram is stored in `self.histogram` for subsequent percentile computation.
    pub fn gpu_build_histogram(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        group: &GpuSynapseGroup,
    ) -> Result<()> {
        let active = group.active.as_ref().expect("active buffer not initialized");

        // Reset histogram
        self.histogram.fill(0u32);

        let pipeline = kernels.get("build_weight_histogram")?;
        let command_buffer = device.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&group.weights.buffer), 0);
        encoder.set_buffer(1, Some(&active.buffer), 0);
        encoder.set_buffer(2, Some(&self.histogram.buffer), 0);
        let capacity = group.count as u32;
        encoder.set_bytes(3, 4, &capacity as *const u32 as *const _);

        let threads = pipeline.max_total_threads_per_threadgroup().min(group.count as u64);
        let groups = (group.count as u64).div_ceil(threads);
        encoder.dispatch_thread_groups(
            MTLSize::new(groups, 1, 1),
            MTLSize::new(threads, 1, 1),
        );

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        Ok(())
    }

    /// Prune the bottom N% of synapses by weight using histogram percentile.
    ///
    /// Two-phase operation:
    /// 1. Build weight histogram → compute percentile threshold
    /// 2. Prune all synapses below the computed threshold
    ///
    /// Returns the number of synapses pruned.
    pub fn gpu_prune_percentile(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        group: &GpuSynapseGroup,
        percentile: f32,
        max_prune: u32,
    ) -> Result<u32> {
        // Phase 1: Build histogram
        self.gpu_build_histogram(device, kernels, group)?;

        // Count total active for percentile computation
        let total_active = self.gpu_count_active(device, kernels, group)?;

        // Phase 2: Compute percentile threshold from histogram
        self.percentile_result.fill(0.0f32);

        let percentile_pipeline = kernels.get("compute_percentile_from_histogram")?;
        let command_buffer = device.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(percentile_pipeline);
        encoder.set_buffer(0, Some(&self.histogram.buffer), 0);
        encoder.set_buffer(1, Some(&self.percentile_result.buffer), 0);
        encoder.set_bytes(2, 4, &percentile as *const f32 as *const _);
        encoder.set_bytes(3, 4, &total_active as *const u32 as *const _);

        // Single-thread kernel
        encoder.dispatch_thread_groups(
            MTLSize::new(1, 1, 1),
            MTLSize::new(1, 1, 1),
        );

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        let threshold = self.percentile_result.get(0);

        // Phase 3: Prune using the computed threshold (distance_bias=0 for pure weight-based)
        self.gpu_prune_weight_based(device, kernels, group, threshold, 0.0, max_prune)
    }

    /// Count active (non-pruned) synapses using GPU atomic reduction.
    ///
    /// Returns the count of synapses where active[i] == 1.
    pub fn gpu_count_active(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        group: &GpuSynapseGroup,
    ) -> Result<u32> {
        let active = group.active.as_ref().expect("active buffer not initialized");

        // Reset counter
        self.active_count.fill(0u32);

        let pipeline = kernels.get("count_active")?;
        let command_buffer = device.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&active.buffer), 0);
        encoder.set_buffer(1, Some(&self.active_count.buffer), 0);
        let capacity = group.count as u32;
        encoder.set_bytes(2, 4, &capacity as *const u32 as *const _);

        let threads = pipeline.max_total_threads_per_threadgroup().min(group.count as u64);
        let groups = (group.count as u64).div_ceil(threads);
        encoder.dispatch_thread_groups(
            MTLSize::new(groups, 1, 1),
            MTLSize::new(threads, 1, 1),
        );

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        Ok(self.active_count.get(0))
    }

    /// Compute trace statistics (sum + count above threshold) for a trace buffer.
    #[allow(clippy::too_many_arguments)]
    ///
    /// Dispatches `compute_trace_stats` kernel which uses fixed-point atomic addition
    /// (×1,000,000) to accumulate trace values on GPU.
    ///
    /// Returns (sum_fixed_point, count) — divide sum by 1_000_000 for the actual sum.
    pub fn gpu_compute_trace_stats(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        traces: &GpuBuffer<f32>,
        trace_count: usize,
        min_trace: f32,
        sum_buf: &GpuBuffer<u32>,
        count_buf: &GpuBuffer<u32>,
    ) -> Result<(u32, u32)> {
        // Reset accumulators
        sum_buf.fill(0u32);
        count_buf.fill(0u32);

        let pipeline = kernels.get("compute_trace_stats")?;
        let command_buffer = device.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&traces.buffer), 0);
        encoder.set_buffer(1, Some(&sum_buf.buffer), 0);
        encoder.set_buffer(2, Some(&count_buf.buffer), 0);
        encoder.set_bytes(3, 4, &min_trace as *const f32 as *const _);
        let capacity = trace_count as u32;
        encoder.set_bytes(4, 4, &capacity as *const u32 as *const _);

        let threads = pipeline.max_total_threads_per_threadgroup().min(trace_count as u64);
        let groups = (trace_count as u64).div_ceil(threads);
        encoder.dispatch_thread_groups(
            MTLSize::new(groups, 1, 1),
            MTLSize::new(threads, 1, 1),
        );

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        Ok((sum_buf.get(0), count_buf.get(0)))
    }

    /// Compute growth threshold from pre and post trace statistics.
    ///
    /// Dispatches `compute_growth_threshold` kernel (single-thread) which computes:
    /// threshold = pre_mean * activity_weight + post_mean * (1 - activity_weight)
    ///
    /// Session Q: `activity_weight` controls pre/post balance (0.5 = average, original behavior).
    /// Must be called after `gpu_compute_trace_stats` for both pre and post traces.
    pub fn gpu_compute_growth_threshold(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        activity_weight: f32,
    ) -> Result<f32> {
        self.growth_threshold.fill(0.0f32);

        let pipeline = kernels.get("compute_growth_threshold")?;
        let command_buffer = device.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&self.pre_sum_fixed.buffer), 0);
        encoder.set_buffer(1, Some(&self.pre_count.buffer), 0);
        encoder.set_buffer(2, Some(&self.post_sum_fixed.buffer), 0);
        encoder.set_buffer(3, Some(&self.post_count.buffer), 0);
        encoder.set_buffer(4, Some(&self.growth_threshold.buffer), 0);
        encoder.set_bytes(5, 4, &activity_weight as *const f32 as *const _);

        // Single-thread kernel
        encoder.dispatch_thread_groups(
            MTLSize::new(1, 1, 1),
            MTLSize::new(1, 1, 1),
        );

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        Ok(self.growth_threshold.get(0))
    }

    /// Grow synapses between co-active neurons using GPU-parallel random sampling.
    #[allow(clippy::too_many_arguments)]
    ///
    /// Dispatches `grow_synapses` kernel: each thread tries to grow one synapse
    /// into an inactive slot. Growth requires both pre and post neurons to have
    /// traces above `activity_threshold`, and probability decreases with distance
    /// (Cambridge insight: distance = cost, not prohibition).
    ///
    /// Returns the number of synapses grown.
    pub fn gpu_grow_coactive(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        group: &GpuSynapseGroup,
        pre_pop: &GpuPopulation,
        post_pop: &GpuPopulation,
        activity_threshold: f32,
        distance_cost: f32,
        initial_weight: f32,
        weight_variance: f32,
        max_grow: u32,
        seed: u32,
    ) -> Result<u32> {
        let active = group.active.as_ref().expect("active buffer not initialized");
        let distance = group.distance.as_ref().expect("distance buffer not initialized");
        let pre_x = pre_pop.pos_x.as_ref().expect("pre pop missing pos_x");
        let pre_y = pre_pop.pos_y.as_ref().expect("pre pop missing pos_y");
        let pre_z = pre_pop.pos_z.as_ref().expect("pre pop missing pos_z");
        let post_x = post_pop.pos_x.as_ref().expect("post pop missing pos_x");
        let post_y = post_pop.pos_y.as_ref().expect("post pop missing pos_y");
        let post_z = post_pop.pos_z.as_ref().expect("post pop missing pos_z");

        // Reset grow counter
        self.grow_count.fill(0u32);

        let pipeline = kernels.get("grow_synapses")?;
        let command_buffer = device.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&active.buffer), 0);
        encoder.set_buffer(1, Some(&group.pre_indices.buffer), 0);
        encoder.set_buffer(2, Some(&group.post_indices.buffer), 0);
        encoder.set_buffer(3, Some(&group.weights.buffer), 0);
        encoder.set_buffer(4, Some(&distance.buffer), 0);
        encoder.set_buffer(5, Some(&group.eligibility.buffer), 0);
        encoder.set_buffer(6, Some(&group.pre_trace.buffer), 0);
        encoder.set_buffer(7, Some(&group.post_trace.buffer), 0);
        encoder.set_buffer(8, Some(&pre_x.buffer), 0);
        encoder.set_buffer(9, Some(&pre_y.buffer), 0);
        encoder.set_buffer(10, Some(&pre_z.buffer), 0);
        encoder.set_buffer(11, Some(&post_x.buffer), 0);
        encoder.set_buffer(12, Some(&post_y.buffer), 0);
        encoder.set_buffer(13, Some(&post_z.buffer), 0);
        encoder.set_buffer(14, Some(&self.grow_count.buffer), 0);
        encoder.set_bytes(15, 4, &activity_threshold as *const f32 as *const _);
        encoder.set_bytes(16, 4, &distance_cost as *const f32 as *const _);
        encoder.set_bytes(17, 4, &initial_weight as *const f32 as *const _);
        encoder.set_bytes(18, 4, &weight_variance as *const f32 as *const _);
        let capacity = group.count as u32;
        encoder.set_bytes(19, 4, &capacity as *const u32 as *const _);
        encoder.set_bytes(20, 4, &max_grow as *const u32 as *const _);
        let num_pre = pre_pop.count as u32;
        encoder.set_bytes(21, 4, &num_pre as *const u32 as *const _);
        let num_post = post_pop.count as u32;
        encoder.set_bytes(22, 4, &num_post as *const u32 as *const _);
        encoder.set_bytes(23, 4, &seed as *const u32 as *const _);
        bind_growth_masks(encoder, pre_pop.alive.as_ref(), post_pop.alive.as_ref());

        let threads = pipeline.max_total_threads_per_threadgroup().min(group.count as u64);
        let groups = (group.count as u64).div_ceil(threads);
        encoder.dispatch_thread_groups(
            MTLSize::new(groups, 1, 1),
            MTLSize::new(threads, 1, 1),
        );

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        Ok(self.grow_count.get(0))
    }

    /// Batched prune variant — uses pre-computed threshold buffer to avoid CPU round-trips.
    ///
    /// Dispatches `prune_synapses_batched` kernel. Expects `thresholds` buffer with
    /// [0]=base_threshold, [1]=distance_bias and `limits` buffer with [0]=capacity, [1]=max_prune.
    ///
    /// Returns number of synapses pruned.
    pub fn gpu_prune_batched(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        group: &GpuSynapseGroup,
        thresholds: &GpuBuffer<f32>,
        limits: &GpuBuffer<u32>,
    ) -> Result<u32> {
        let active = group.active.as_ref().expect("active buffer not initialized");
        let distance = group.distance.as_ref().expect("distance buffer not initialized");

        self.prune_count.fill(0u32);

        let pipeline = kernels.get("prune_synapses_batched")?;
        let command_buffer = device.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&active.buffer), 0);
        encoder.set_buffer(1, Some(&group.weights.buffer), 0);
        encoder.set_buffer(2, Some(&distance.buffer), 0);
        encoder.set_buffer(3, Some(&self.prune_count.buffer), 0);
        encoder.set_buffer(4, Some(&thresholds.buffer), 0);
        encoder.set_buffer(5, Some(&limits.buffer), 0);

        let threads = pipeline.max_total_threads_per_threadgroup().min(group.count as u64);
        let groups = (group.count as u64).div_ceil(threads);
        encoder.dispatch_thread_groups(
            MTLSize::new(groups, 1, 1),
            MTLSize::new(threads, 1, 1),
        );

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        Ok(self.prune_count.get(0))
    }

    /// Batched grow variant — uses pre-computed params/limits buffers.
    #[allow(clippy::too_many_arguments)]
    ///
    /// Dispatches `grow_synapses_batched` kernel. Expects `params` buffer with
    /// [0]=threshold, [1]=distance_cost, [2]=initial_weight, [3]=variance
    /// and `limits` buffer with [0]=capacity, [1]=max_grow, [2]=num_pre, [3]=num_post, [4]=seed.
    ///
    /// Returns number of synapses grown.
    pub fn gpu_grow_batched(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        group: &GpuSynapseGroup,
        pre_pop: &GpuPopulation,
        post_pop: &GpuPopulation,
        params_buf: &GpuBuffer<f32>,
        limits_buf: &GpuBuffer<u32>,
    ) -> Result<u32> {
        let active = group.active.as_ref().expect("active buffer not initialized");
        let distance = group.distance.as_ref().expect("distance buffer not initialized");
        let pre_x = pre_pop.pos_x.as_ref().expect("pre pop missing pos_x");
        let pre_y = pre_pop.pos_y.as_ref().expect("pre pop missing pos_y");
        let pre_z = pre_pop.pos_z.as_ref().expect("pre pop missing pos_z");
        let post_x = post_pop.pos_x.as_ref().expect("post pop missing pos_x");
        let post_y = post_pop.pos_y.as_ref().expect("post pop missing pos_y");
        let post_z = post_pop.pos_z.as_ref().expect("post pop missing pos_z");

        self.grow_count.fill(0u32);

        let pipeline = kernels.get("grow_synapses_batched")?;
        let command_buffer = device.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&active.buffer), 0);
        encoder.set_buffer(1, Some(&group.pre_indices.buffer), 0);
        encoder.set_buffer(2, Some(&group.post_indices.buffer), 0);
        encoder.set_buffer(3, Some(&group.weights.buffer), 0);
        encoder.set_buffer(4, Some(&distance.buffer), 0);
        encoder.set_buffer(5, Some(&group.eligibility.buffer), 0);
        encoder.set_buffer(6, Some(&group.pre_trace.buffer), 0);
        encoder.set_buffer(7, Some(&group.post_trace.buffer), 0);
        encoder.set_buffer(8, Some(&pre_x.buffer), 0);
        encoder.set_buffer(9, Some(&pre_y.buffer), 0);
        encoder.set_buffer(10, Some(&pre_z.buffer), 0);
        encoder.set_buffer(11, Some(&post_x.buffer), 0);
        encoder.set_buffer(12, Some(&post_y.buffer), 0);
        encoder.set_buffer(13, Some(&post_z.buffer), 0);
        encoder.set_buffer(14, Some(&self.grow_count.buffer), 0);
        encoder.set_buffer(15, Some(&params_buf.buffer), 0);
        encoder.set_buffer(16, Some(&limits_buf.buffer), 0);
        bind_growth_masks(encoder, pre_pop.alive.as_ref(), post_pop.alive.as_ref());

        let threads = pipeline.max_total_threads_per_threadgroup().min(group.count as u64);
        let groups = (group.count as u64).div_ceil(threads);
        encoder.dispatch_thread_groups(
            MTLSize::new(groups, 1, 1),
            MTLSize::new(threads, 1, 1),
        );

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        Ok(self.grow_count.get(0))
    }

    /// Compute current synapse density and compare against target.
    ///
    /// Returns (current_density, needs_growth, needs_pruning).
    /// Density = active_count / total_capacity.
    pub fn density_check(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        group: &GpuSynapseGroup,
        params: &PlasticityParams,
    ) -> Result<(f32, bool, bool)> {
        let active_count = self.gpu_count_active(device, kernels, group)?;
        let density = active_count as f32 / group.count as f32;

        let needs_growth = density < (params.density_target - params.density_tolerance);
        let needs_pruning = density > (params.density_target + params.density_tolerance);

        Ok((density, needs_growth, needs_pruning))
    }

    /// Run a full structural plasticity update cycle: prune → density check → grow.
    #[allow(clippy::too_many_arguments)]
    ///
    /// 1. Prune weak synapses (weight-based with distance bias)
    /// 2. Zero pruned weights (so transmit kernel skips them)
    /// 3. Check density against target
    /// 4. If below target, grow new synapses between co-active neurons
    ///
    /// Returns (pruned_count, grown_count, final_density).
    pub fn structural_update(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        group: &GpuSynapseGroup,
        pre_pop: &GpuPopulation,
        post_pop: &GpuPopulation,
        params: &PlasticityParams,
        seed: u32,
    ) -> Result<(u32, u32, f32)> {
        self.structural_update_with_overrides(
            device, kernels, group, pre_pop, post_pop, params, seed, None, None, None,
        )
    }

    /// Run a full structural plasticity update with optional adaptive overrides.
    ///
    /// `distance_cost_override`: if Some, uses this distance cost instead of
    ///   deriving from `growth_distance_max`. From Session M: p95 of active distances.
    /// `weight_variance_override`: if Some, uses this weight variance instead of
    ///   the fixed 0.01. From Session M: `std(active_weights) * 0.1`.
    /// `activity_weight`: if Some, uses this for growth threshold pre/post balance.
    ///   From Session Q: `mean_pre / (mean_pre + mean_post)`.
    #[allow(clippy::too_many_arguments)]
    pub fn structural_update_with_overrides(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        group: &GpuSynapseGroup,
        pre_pop: &GpuPopulation,
        post_pop: &GpuPopulation,
        params: &PlasticityParams,
        seed: u32,
        distance_cost_override: Option<f32>,
        weight_variance_override: Option<f32>,
        activity_weight: Option<f32>,
    ) -> Result<(u32, u32, f32)> {
        // Phase 1: Prune weak synapses
        let pruned = self.gpu_prune_weight_based(
            device,
            kernels,
            group,
            params.prune_weight_threshold,
            0.0, // no distance bias for basic pruning
            group.count as u32, // no hard prune limit
        )?;

        // Zero pruned weights so transmit kernel naturally skips them
        group.zero_pruned_weights();

        // Phase 2: Density check
        let (_density, needs_growth, _needs_pruning) =
            self.density_check(device, kernels, group, params)?;

        // Phase 3: Grow if below target density
        let mut grown = 0u32;
        if needs_growth {
            // Compute trace stats for growth threshold
            self.gpu_compute_trace_stats(
                device, kernels,
                &group.pre_trace, pre_pop.count,
                0.0, // min_trace=0 to count all
                &self.pre_sum_fixed, &self.pre_count,
            )?;
            self.gpu_compute_trace_stats(
                device, kernels,
                &group.post_trace, post_pop.count,
                0.0,
                &self.post_sum_fixed, &self.post_count,
            )?;

            let weight = activity_weight.unwrap_or(0.5);
            let activity_threshold = self.gpu_compute_growth_threshold(device, kernels, weight)?;

            // How many synapses to grow to reach target density
            let target_active = (group.count as f32 * params.density_target) as u32;
            let current_active = self.gpu_count_active(device, kernels, group)?;
            let max_grow = target_active.saturating_sub(current_active);

            if max_grow > 0 {
                // Distance cost: use adaptive override (p95) or derive from max
                let distance_cost = if let Some(cost) = distance_cost_override {
                    cost
                } else if params.growth_distance_max > 0.0 {
                    3.0 / params.growth_distance_max // -ln(0.05) ≈ 3.0
                } else {
                    0.0
                };

                // Weight variance: use adaptive override or fixed default
                let weight_variance = weight_variance_override.unwrap_or(0.01);

                grown = self.gpu_grow_coactive(
                    device, kernels, group,
                    pre_pop, post_pop,
                    activity_threshold,
                    distance_cost,
                    params.growth_initial_weight,
                    weight_variance,
                    max_grow,
                    seed,
                )?;
            }
        }

        // Final density
        let final_active = self.gpu_count_active(device, kernels, group)?;
        let final_density = final_active as f32 / group.count as f32;

        Ok((pruned, grown, final_density))
    }
}
