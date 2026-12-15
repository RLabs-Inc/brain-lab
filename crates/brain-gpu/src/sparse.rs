//! Sparse GPU primitives for brain-lab
//!
//! Ported from @rlabs-inc/sparse Metal primitives.
//! Provides: scatter_add, gather, prefix_sum, compact, reduce_sum, count_nonzero.
//! Also provides SparseSynapseIndex for managing compact active synapse indices.

use metal::{ComputeCommandEncoderRef, ComputePipelineState, Device, MTLSize};
use crate::{GpuBuffer, GpuDevice, KernelRegistry};
use crate::synapse::dispatch_1d;
use brain_core::{BrainError, Result};

/// Maximum elements a single threadgroup can prefix-sum (1024 threads, 1 element each).
const PREFIX_SUM_SINGLE_PASS_MAX: usize = 1024;

/// Elements per thread in reduction kernels (matches SPARSE_REDUCE_N_READS in Metal).
const REDUCE_N_READS: usize = 4;

/// Atomic scatter-add: target[indices[i]] += values[i]
pub fn gpu_scatter_add(
    encoder: &ComputeCommandEncoderRef,
    pipeline: &ComputePipelineState,
    target: &GpuBuffer<f32>,
    indices: &GpuBuffer<u32>,
    values: &GpuBuffer<f32>,
    count: usize,
) {
    if count == 0 {
        return;
    }
    encoder.set_compute_pipeline_state(pipeline);
    encoder.set_buffer(0, Some(&target.buffer), 0);
    encoder.set_buffer(1, Some(&indices.buffer), 0);
    encoder.set_buffer(2, Some(&values.buffer), 0);
    let n = count as u32;
    encoder.set_bytes(3, 4, &n as *const u32 as *const _);
    dispatch_1d(encoder, pipeline, count);
}

/// Gather f32: result[i] = source[indices[i]]
pub fn gpu_gather_f32(
    encoder: &ComputeCommandEncoderRef,
    pipeline: &ComputePipelineState,
    source: &GpuBuffer<f32>,
    indices: &GpuBuffer<u32>,
    result: &GpuBuffer<f32>,
    count: usize,
) {
    if count == 0 {
        return;
    }
    encoder.set_compute_pipeline_state(pipeline);
    encoder.set_buffer(0, Some(&source.buffer), 0);
    encoder.set_buffer(1, Some(&indices.buffer), 0);
    encoder.set_buffer(2, Some(&result.buffer), 0);
    let n = count as u32;
    encoder.set_bytes(3, 4, &n as *const u32 as *const _);
    dispatch_1d(encoder, pipeline, count);
}

/// Gather u32: result[i] = source[indices[i]]
pub fn gpu_gather_u32(
    encoder: &ComputeCommandEncoderRef,
    pipeline: &ComputePipelineState,
    source: &GpuBuffer<u32>,
    indices: &GpuBuffer<u32>,
    result: &GpuBuffer<u32>,
    count: usize,
) {
    if count == 0 {
        return;
    }
    encoder.set_compute_pipeline_state(pipeline);
    encoder.set_buffer(0, Some(&source.buffer), 0);
    encoder.set_buffer(1, Some(&indices.buffer), 0);
    encoder.set_buffer(2, Some(&result.buffer), 0);
    let n = count as u32;
    encoder.set_bytes(3, 4, &n as *const u32 as *const _);
    dispatch_1d(encoder, pipeline, count);
}

/// Hierarchical exclusive scan. Each level scans complete threadgroups, then
/// recursively scans their totals. Padding lanes contribute zero on the last tile.
pub fn gpu_prefix_sum_exclusive(
    device: &GpuDevice,
    kernels: &KernelRegistry,
    input: &GpuBuffer<u32>,
    output: &GpuBuffer<u32>,
    count: usize,
) -> Result<()> {
    if count == 0 {
        return Ok(());
    }

    if count > input.count.min(output.count) || count > u32::MAX as usize {
        return Err(BrainError::InvalidConfig("scan exceeds buffer or Metal index range".into()));
    }
    let pipeline = kernels.get("sparse_prefix_sum_exclusive")?;
    let tg_size = pipeline.max_total_threads_per_threadgroup()
        .min(PREFIX_SUM_SINGLE_PASS_MAX as u64);
    if tg_size < 32 || tg_size % 32 != 0 || pipeline.thread_execution_width() != 32 {
        return Err(BrainError::Gpu("prefix scan requires whole 32-lane SIMD groups".into()));
    }
    let num_groups = (count as u64).div_ceil(tg_size);
    let group_totals = GpuBuffer::<u32>::new(device.metal_device(), num_groups as usize);
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    encode_prefix_sum_exclusive(enc, pipeline, input, output, &group_totals, count, tg_size);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    if num_groups > 1 {
        let group_offsets = GpuBuffer::<u32>::new(device.metal_device(), num_groups as usize);
        gpu_prefix_sum_exclusive(device, kernels, &group_totals, &group_offsets, num_groups as usize)?;

        // Pass 2: fixup — add group offsets
        let fixup_pipeline = kernels.get("sparse_prefix_sum_fixup")?;
        let cb3 = device.new_command_buffer();
        let enc3 = cb3.new_compute_command_encoder();
        enc3.set_compute_pipeline_state(fixup_pipeline);
        enc3.set_buffer(0, Some(&output.buffer), 0);
        enc3.set_buffer(1, Some(&group_offsets.buffer), 0);
        let n = count as u32;
        enc3.set_bytes(2, 4, &n as *const u32 as *const _);
        enc3.dispatch_thread_groups(
            MTLSize::new(num_groups, 1, 1),
            MTLSize::new(tg_size, 1, 1),
        );
        enc3.end_encoding();
        cb3.commit();
        cb3.wait_until_completed();
    }

    Ok(())
}

/// Encode a prefix sum dispatch into an existing encoder.
fn encode_prefix_sum_exclusive(
    encoder: &ComputeCommandEncoderRef,
    pipeline: &ComputePipelineState,
    input: &GpuBuffer<u32>,
    output: &GpuBuffer<u32>,
    group_totals: &GpuBuffer<u32>,
    count: usize,
    tg_size: u64,
) {
    encoder.set_compute_pipeline_state(pipeline);
    encoder.set_buffer(0, Some(&input.buffer), 0);
    encoder.set_buffer(1, Some(&output.buffer), 0);
    encoder.set_buffer(2, Some(&group_totals.buffer), 0);
    let n = count as u32;
    encoder.set_bytes(3, 4, &n as *const u32 as *const _);
    let num_groups = (count as u64).div_ceil(tg_size);
    encoder.dispatch_thread_groups(
        MTLSize::new(num_groups, 1, 1),
        MTLSize::new(tg_size, 1, 1),
    );
}

/// Compact: build dense index from sparse active mask.
/// Returns active_count (number of active elements).
///
/// Pipeline: prefix_sum(active) → compact → read last prefix + last active
pub fn gpu_compact(
    device: &GpuDevice,
    kernels: &KernelRegistry,
    active: &GpuBuffer<u32>,
    prefix_scratch: &GpuBuffer<u32>,
    output: &GpuBuffer<u32>,
    count: usize,
) -> Result<usize> {
    if count == 0 {
        return Ok(0);
    }

    if count > output.count {
        return Err(BrainError::InvalidConfig("compact output smaller than mask".into()));
    }
    // Step 1: exclusive prefix sum of the binary active mask
    gpu_prefix_sum_exclusive(device, kernels, active, prefix_scratch, count)?;

    // Step 2: compact using the prefix sum as write positions
    let compact_pipeline = kernels.get("sparse_compact")?;
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    enc.set_compute_pipeline_state(compact_pipeline);
    enc.set_buffer(0, Some(&active.buffer), 0);
    enc.set_buffer(1, Some(&prefix_scratch.buffer), 0);
    enc.set_buffer(2, Some(&output.buffer), 0);
    let n = count as u32;
    enc.set_bytes(3, 4, &n as *const u32 as *const _);
    dispatch_1d(enc, compact_pipeline, count);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    // Read active_count: prefix_sum[last] + active[last]
    Ok(prefix_scratch.get(count - 1) as usize + active.get(count - 1) as usize)
}

/// Count non-zero elements via GPU reduction. Returns the count.
pub fn gpu_count_nonzero(
    device: &GpuDevice,
    kernels: &KernelRegistry,
    input: &GpuBuffer<u32>,
    scratch: &GpuBuffer<u32>,
    count: usize,
) -> Result<u32> {
    if count == 0 {
        return Ok(0);
    }

    let pipeline_single = kernels.get("sparse_count_nonzero")?;
    let tg_size = pipeline_single.max_total_threads_per_threadgroup();
    let threads_needed = count.div_ceil(REDUCE_N_READS);

    if threads_needed as u64 <= tg_size {
        // Single pass: fits in one threadgroup
        let cb = device.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipeline_single);
        enc.set_buffer(0, Some(&input.buffer), 0);
        enc.set_buffer(1, Some(&scratch.buffer), 0);
        let n = count as u32;
        enc.set_bytes(2, 4, &n as *const u32 as *const _);
        enc.dispatch_thread_groups(
            MTLSize::new(1, 1, 1),
            MTLSize::new(tg_size.min(threads_needed as u64), 1, 1),
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();

        let result = scratch.read();
        Ok(result[0])
    } else {
        // Two-pass
        let pipeline = kernels.get("sparse_count_nonzero_pass1")?;
        let num_groups = (threads_needed as u64).div_ceil(tg_size);
        let elements_per_group =
            (count as u64).div_ceil(num_groups) as u32;
        let intermediates =
            GpuBuffer::<u32>::zeros(device.metal_device(), num_groups as usize);

        let cb = device.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipeline);
        enc.set_buffer(0, Some(&input.buffer), 0);
        enc.set_buffer(1, Some(&intermediates.buffer), 0);
        let n = count as u32;
        enc.set_bytes(2, 4, &n as *const u32 as *const _);
        enc.set_bytes(3, 4, &elements_per_group as *const u32 as *const _);
        enc.dispatch_thread_groups(
            MTLSize::new(num_groups, 1, 1),
            MTLSize::new(tg_size, 1, 1),
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();

        let counts = intermediates.read();
        Ok(counts.iter().sum())
    }
}

/// Sum reduction via GPU. Returns the sum.
pub fn gpu_reduce_sum(
    device: &GpuDevice,
    kernels: &KernelRegistry,
    input: &GpuBuffer<f32>,
    scratch: &GpuBuffer<f32>,
    count: usize,
) -> Result<f32> {
    if count == 0 {
        return Ok(0.0);
    }

    let pipeline_single = kernels.get("sparse_reduce_sum")?;
    let tg_size = pipeline_single.max_total_threads_per_threadgroup();
    let threads_needed = count.div_ceil(REDUCE_N_READS);

    if threads_needed as u64 <= tg_size {
        // Single pass: fits in one threadgroup
        let cb = device.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipeline_single);
        enc.set_buffer(0, Some(&input.buffer), 0);
        enc.set_buffer(1, Some(&scratch.buffer), 0);
        let n = count as u32;
        enc.set_bytes(2, 4, &n as *const u32 as *const _);
        enc.dispatch_thread_groups(
            MTLSize::new(1, 1, 1),
            MTLSize::new(tg_size.min(threads_needed as u64), 1, 1),
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();

        let result = scratch.read();
        Ok(result[0])
    } else {
        // Two-pass
        let pipeline = kernels.get("sparse_reduce_sum_pass1")?;
        let num_groups = (threads_needed as u64).div_ceil(tg_size);
        let elements_per_group =
            (count as u64).div_ceil(num_groups) as u32;
        let intermediates =
            GpuBuffer::<f32>::zeros(device.metal_device(), num_groups as usize);

        let cb = device.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipeline);
        enc.set_buffer(0, Some(&input.buffer), 0);
        enc.set_buffer(1, Some(&intermediates.buffer), 0);
        let n = count as u32;
        enc.set_bytes(2, 4, &n as *const u32 as *const _);
        enc.set_bytes(3, 4, &elements_per_group as *const u32 as *const _);
        enc.dispatch_thread_groups(
            MTLSize::new(num_groups, 1, 1),
            MTLSize::new(tg_size, 1, 1),
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();

        // Sum intermediates on CPU
        let sums = intermediates.read();
        Ok(sums.iter().sum())
    }
}

/// One set of flat-network kernels serves both traversal strategies. Dense
/// dispatch visits every allocated slot and checks its mask. Sparse dispatch
/// visits just the compact list. Both must agree even after pruning or growth.
#[derive(Clone, Copy)]
pub enum SynapseMap<'a> {
    Mask(&'a GpuBuffer<u32>),
    Indices(&'a GpuBuffer<u32>),
}

// Preserve the original compact-index encoder API.
impl<'a> From<&'a GpuBuffer<u32>> for SynapseMap<'a> {
    fn from(indices: &'a GpuBuffer<u32>) -> Self {
        Self::Indices(indices)
    }
}

impl SynapseMap<'_> {
    fn bind(self, encoder: &ComputeCommandEncoderRef, slot: u64, count: usize) {
        let (map, masked) = match self {
            Self::Mask(mask) => (mask, 1u32),
            Self::Indices(indices) => (indices, 0u32),
        };
        assert!(count <= map.count && count <= u32::MAX as usize);
        let params = [count as u32, masked]; // Metal SlotRange
        encoder.set_buffer(0, Some(&map.buffer), 0);
        encoder.set_bytes(slot, 8, params.as_ptr().cast());
    }
}

/// Encode a sparse transmit dispatch into an existing command encoder.
///
/// Uses active_indices indirection: gid → sid = active_indices[gid],
/// then reads pre_fired[pre_indices[sid]], weights[sid], and atomically
/// adds to post_current[post_indices[sid]].
#[allow(clippy::too_many_arguments)]
pub fn encode_transmit_sparse<'a>(
    encoder: &ComputeCommandEncoderRef,
    pipeline: &ComputePipelineState,
    slots: impl Into<SynapseMap<'a>>,
    pre_fired: &GpuBuffer<u32>,
    pre_indices: &GpuBuffer<u32>,
    post_indices: &GpuBuffer<u32>,
    weights: &GpuBuffer<f32>,
    post_current: &GpuBuffer<f32>,
    gain: f32,
    active_count: usize,
) {
    if active_count == 0 {
        return;
    }
    encoder.set_compute_pipeline_state(pipeline);
    encoder.set_buffer(1, Some(&pre_fired.buffer), 0);
    encoder.set_buffer(2, Some(&pre_indices.buffer), 0);
    encoder.set_buffer(3, Some(&post_indices.buffer), 0);
    encoder.set_buffer(4, Some(&weights.buffer), 0);
    encoder.set_buffer(5, Some(&post_current.buffer), 0);
    encoder.set_bytes(6, 4, &gain as *const f32 as *const _);
    slots.into().bind(encoder, 7, active_count);
    dispatch_1d(encoder, pipeline, active_count);
}

/// Encode a sparse STDP update dispatch into an existing command encoder.
///
/// Uses active_indices indirection: gid → sid = active_indices[gid],
/// then reads pre/post traces and fired flags via pre_indices[sid]/post_indices[sid].
/// Flat-brain pattern: pass same trace buffer as both pre_trace and post_trace.
#[allow(clippy::too_many_arguments)]
pub fn encode_stdp_update_sparse<'a>(
    encoder: &ComputeCommandEncoderRef,
    pipeline: &ComputePipelineState,
    slots: impl Into<SynapseMap<'a>>,
    weights: &GpuBuffer<f32>,
    pre_trace: &GpuBuffer<f32>,
    post_trace: &GpuBuffer<f32>,
    pre_fired: &GpuBuffer<u32>,
    post_fired: &GpuBuffer<u32>,
    pre_indices: &GpuBuffer<u32>,
    post_indices: &GpuBuffer<u32>,
    a_plus: f32,
    a_minus: f32,
    w_min: f32,
    w_max: f32,
    active_count: usize,
) {
    if active_count == 0 {
        return;
    }
    encoder.set_compute_pipeline_state(pipeline);
    encoder.set_buffer(1, Some(&weights.buffer), 0);
    encoder.set_buffer(2, Some(&pre_trace.buffer), 0);
    encoder.set_buffer(3, Some(&post_trace.buffer), 0);
    encoder.set_buffer(4, Some(&pre_fired.buffer), 0);
    encoder.set_buffer(5, Some(&post_fired.buffer), 0);
    encoder.set_buffer(6, Some(&pre_indices.buffer), 0);
    encoder.set_buffer(7, Some(&post_indices.buffer), 0);
    encoder.set_bytes(8, 4, &a_plus as *const f32 as *const _);
    encoder.set_bytes(9, 4, &a_minus as *const f32 as *const _);
    encoder.set_bytes(10, 4, &w_min as *const f32 as *const _);
    encoder.set_bytes(11, 4, &w_max as *const f32 as *const _);
    slots.into().bind(encoder, 12, active_count);
    dispatch_1d(encoder, pipeline, active_count);
}

/// Encode a sparse eligibility update dispatch into an existing command encoder.
///
/// Uses active_indices indirection: gid → sid = active_indices[gid].
/// Flat-brain pattern: same trace/fired buffers for pre and post.
#[allow(clippy::too_many_arguments)]
pub fn encode_eligibility_update_sparse<'a>(
    encoder: &ComputeCommandEncoderRef,
    pipeline: &ComputePipelineState,
    slots: impl Into<SynapseMap<'a>>,
    eligibility: &GpuBuffer<f32>,
    pre_trace: &GpuBuffer<f32>,
    post_trace: &GpuBuffer<f32>,
    pre_fired: &GpuBuffer<u32>,
    post_fired: &GpuBuffer<u32>,
    pre_indices: &GpuBuffer<u32>,
    post_indices: &GpuBuffer<u32>,
    decay: f32,
    a_plus: f32,
    a_minus: f32,
    active_count: usize,
) {
    if active_count == 0 {
        return;
    }
    encoder.set_compute_pipeline_state(pipeline);
    encoder.set_buffer(1, Some(&eligibility.buffer), 0);
    encoder.set_buffer(2, Some(&pre_trace.buffer), 0);
    encoder.set_buffer(3, Some(&post_trace.buffer), 0);
    encoder.set_buffer(4, Some(&pre_fired.buffer), 0);
    encoder.set_buffer(5, Some(&post_fired.buffer), 0);
    encoder.set_buffer(6, Some(&pre_indices.buffer), 0);
    encoder.set_buffer(7, Some(&post_indices.buffer), 0);
    encoder.set_bytes(8, 4, &decay as *const f32 as *const _);
    encoder.set_bytes(9, 4, &a_plus as *const f32 as *const _);
    encoder.set_bytes(10, 4, &a_minus as *const f32 as *const _);
    slots.into().bind(encoder, 11, active_count);
    dispatch_1d(encoder, pipeline, active_count);
}

/// Encode a sparse reward-modulated STDP dispatch into an existing command encoder.
///
/// Combined single-pass: decay eligibility, STDP update, reward application.
/// Uses active_indices indirection: gid → sid = active_indices[gid].
/// Flat-brain pattern: same trace/fired buffers for pre and post.
#[allow(clippy::too_many_arguments)]
pub fn encode_reward_stdp_update_sparse<'a>(
    encoder: &ComputeCommandEncoderRef,
    pipeline: &ComputePipelineState,
    slots: impl Into<SynapseMap<'a>>,
    weights: &GpuBuffer<f32>,
    eligibility: &GpuBuffer<f32>,
    pre_trace: &GpuBuffer<f32>,
    post_trace: &GpuBuffer<f32>,
    pre_fired: &GpuBuffer<u32>,
    post_fired: &GpuBuffer<u32>,
    pre_indices: &GpuBuffer<u32>,
    post_indices: &GpuBuffer<u32>,
    reward: f32,
    elig_decay: f32,
    a_plus: f32,
    a_minus: f32,
    w_min: f32,
    w_max: f32,
    learning_rate: f32,
    active_count: usize,
) {
    if active_count == 0 {
        return;
    }
    encoder.set_compute_pipeline_state(pipeline);
    encoder.set_buffer(1, Some(&weights.buffer), 0);
    encoder.set_buffer(2, Some(&eligibility.buffer), 0);
    encoder.set_buffer(3, Some(&pre_trace.buffer), 0);
    encoder.set_buffer(4, Some(&post_trace.buffer), 0);
    encoder.set_buffer(5, Some(&pre_fired.buffer), 0);
    encoder.set_buffer(6, Some(&post_fired.buffer), 0);
    encoder.set_buffer(7, Some(&pre_indices.buffer), 0);
    encoder.set_buffer(8, Some(&post_indices.buffer), 0);
    encoder.set_bytes(9, 4, &reward as *const f32 as *const _);
    encoder.set_bytes(10, 4, &elig_decay as *const f32 as *const _);
    encoder.set_bytes(11, 4, &a_plus as *const f32 as *const _);
    encoder.set_bytes(12, 4, &a_minus as *const f32 as *const _);
    encoder.set_bytes(13, 4, &w_min as *const f32 as *const _);
    encoder.set_bytes(14, 4, &w_max as *const f32 as *const _);
    encoder.set_bytes(15, 4, &learning_rate as *const f32 as *const _);
    slots.into().bind(encoder, 16, active_count);
    dispatch_1d(encoder, pipeline, active_count);
}

/// Encode a sparse apply_reward dispatch into an existing command encoder.
///
/// dw = reward * eligibility * learning_rate. Only active synapses processed.
/// Uses active_indices indirection: gid → sid = active_indices[gid].
#[allow(clippy::too_many_arguments)]
pub fn encode_apply_reward_sparse<'a>(
    encoder: &ComputeCommandEncoderRef,
    pipeline: &ComputePipelineState,
    slots: impl Into<SynapseMap<'a>>,
    weights: &GpuBuffer<f32>,
    eligibility: &GpuBuffer<f32>,
    reward: f32,
    w_min: f32,
    w_max: f32,
    learning_rate: f32,
    active_count: usize,
) {
    if active_count == 0 {
        return;
    }
    encoder.set_compute_pipeline_state(pipeline);
    encoder.set_buffer(1, Some(&weights.buffer), 0);
    encoder.set_buffer(2, Some(&eligibility.buffer), 0);
    encoder.set_bytes(3, 4, &reward as *const f32 as *const _);
    encoder.set_bytes(4, 4, &w_min as *const f32 as *const _);
    encoder.set_bytes(5, 4, &w_max as *const f32 as *const _);
    encoder.set_bytes(6, 4, &learning_rate as *const f32 as *const _);
    slots.into().bind(encoder, 7, active_count);
    dispatch_1d(encoder, pipeline, active_count);
}

/// Encode a sparse multi-chemical reward dispatch into an existing command encoder.
///
/// Formula: ach * da * (1 + ne*ne_mult) * (1 - serotonin*5ht_mult)
/// Uses active_indices indirection: gid → sid = active_indices[gid].
#[allow(clippy::too_many_arguments)]
pub fn encode_apply_multi_chemical_reward_sparse<'a>(
    encoder: &ComputeCommandEncoderRef,
    pipeline: &ComputePipelineState,
    slots: impl Into<SynapseMap<'a>>,
    weights: &GpuBuffer<f32>,
    eligibility: &GpuBuffer<f32>,
    dopamine: f32,
    norepinephrine: f32,
    acetylcholine: f32,
    serotonin: f32,
    w_min: f32,
    w_max: f32,
    elig_decay: f32,
    ne_multiplier: f32,
    serotonin_multiplier: f32,
    active_count: usize,
) {
    if active_count == 0 {
        return;
    }
    encoder.set_compute_pipeline_state(pipeline);
    encoder.set_buffer(1, Some(&weights.buffer), 0);
    encoder.set_buffer(2, Some(&eligibility.buffer), 0);
    encoder.set_bytes(3, 4, &dopamine as *const f32 as *const _);
    encoder.set_bytes(4, 4, &norepinephrine as *const f32 as *const _);
    encoder.set_bytes(5, 4, &acetylcholine as *const f32 as *const _);
    encoder.set_bytes(6, 4, &serotonin as *const f32 as *const _);
    encoder.set_bytes(7, 4, &w_min as *const f32 as *const _);
    encoder.set_bytes(8, 4, &w_max as *const f32 as *const _);
    encoder.set_bytes(9, 4, &elig_decay as *const f32 as *const _);
    slots.into().bind(encoder, 10, active_count);
    encoder.set_bytes(11, 4, &ne_multiplier as *const f32 as *const _);
    encoder.set_bytes(12, 4, &serotonin_multiplier as *const f32 as *const _);
    dispatch_1d(encoder, pipeline, active_count);
}

/// Encode a sparse v2 no-delay transmit dispatch (inhibition + STP + indirection).
///
/// Same as encode_transmit_sparse but adds neuron_type for inhibition sign
/// and facilitation/depression for STP modulation.
#[allow(clippy::too_many_arguments)]
pub fn encode_transmit_v2_no_delay_sparse<'a>(
    encoder: &ComputeCommandEncoderRef,
    pipeline: &ComputePipelineState,
    slots: impl Into<SynapseMap<'a>>,
    pre_fired: &GpuBuffer<u32>,
    pre_indices: &GpuBuffer<u32>,
    post_indices: &GpuBuffer<u32>,
    weights: &GpuBuffer<f32>,
    post_current: &GpuBuffer<f32>,
    neuron_type: &GpuBuffer<u32>,
    facilitation: &GpuBuffer<f32>,
    depression: &GpuBuffer<f32>,
    gain: f32,
    active_count: usize,
) {
    if active_count == 0 {
        return;
    }
    encoder.set_compute_pipeline_state(pipeline);
    encoder.set_buffer(1, Some(&pre_fired.buffer), 0);
    encoder.set_buffer(2, Some(&pre_indices.buffer), 0);
    encoder.set_buffer(3, Some(&post_indices.buffer), 0);
    encoder.set_buffer(4, Some(&weights.buffer), 0);
    encoder.set_buffer(5, Some(&post_current.buffer), 0);
    encoder.set_buffer(6, Some(&neuron_type.buffer), 0);
    encoder.set_buffer(7, Some(&facilitation.buffer), 0);
    encoder.set_buffer(8, Some(&depression.buffer), 0);
    encoder.set_bytes(9, 4, &gain as *const f32 as *const _);
    slots.into().bind(encoder, 10, active_count);
    dispatch_1d(encoder, pipeline, active_count);
}

/// Encode a sparse v2 transmit dispatch with delays (delays + inhibition + STP + indirection).
///
/// Reads from spike_history circular buffer using per-synapse delays.
/// The most complex sparse kernel — full v2 feature set.
#[allow(clippy::too_many_arguments)]
pub fn encode_transmit_v2_sparse<'a>(
    encoder: &ComputeCommandEncoderRef,
    pipeline: &ComputePipelineState,
    slots: impl Into<SynapseMap<'a>>,
    pre_indices: &GpuBuffer<u32>,
    post_indices: &GpuBuffer<u32>,
    weights: &GpuBuffer<f32>,
    post_current: &GpuBuffer<f32>,
    neuron_type: &GpuBuffer<u32>,
    facilitation: &GpuBuffer<f32>,
    depression: &GpuBuffer<f32>,
    spike_history: &GpuBuffer<u32>,
    delay_buffer: &GpuBuffer<u32>,
    history_length: u32,
    current_step: u32,
    gain: f32,
    active_count: usize,
) {
    if active_count == 0 {
        return;
    }
    encoder.set_compute_pipeline_state(pipeline);
    encoder.set_buffer(1, Some(&pre_indices.buffer), 0);
    encoder.set_buffer(2, Some(&post_indices.buffer), 0);
    encoder.set_buffer(3, Some(&weights.buffer), 0);
    encoder.set_buffer(4, Some(&post_current.buffer), 0);
    encoder.set_buffer(5, Some(&neuron_type.buffer), 0);
    encoder.set_buffer(6, Some(&facilitation.buffer), 0);
    encoder.set_buffer(7, Some(&depression.buffer), 0);
    encoder.set_buffer(8, Some(&spike_history.buffer), 0);
    encoder.set_buffer(9, Some(&delay_buffer.buffer), 0);
    encoder.set_bytes(10, 4, &history_length as *const u32 as *const _);
    encoder.set_bytes(11, 4, &current_step as *const u32 as *const _);
    encoder.set_bytes(12, 4, &gain as *const f32 as *const _);
    slots.into().bind(encoder, 13, active_count);
    dispatch_1d(encoder, pipeline, active_count);
}

/// Manages a compact index of active synapse IDs for sparse dispatch.
/// Rebuilt after structural changes (prune/grow/neurogenesis).
pub struct SparseSynapseIndex {
    /// Dense array of synapse IDs where active[id] == 1
    pub active_indices: GpuBuffer<u32>,
    /// Current number of active synapses
    pub active_count: usize,
    /// Capacity of the active_indices buffer
    pub capacity: usize,
    /// Whether the index needs rebuilding
    pub needs_rebuild: bool,
    /// Scratch buffer for prefix sum (same size as synapse_capacity)
    prefix_sum_scratch: GpuBuffer<u32>,
}

impl SparseSynapseIndex {
    /// Create with capacity for all synapses. Starts invalidated.
    pub fn new(device: &Device, synapse_capacity: usize) -> Self {
        Self {
            active_indices: GpuBuffer::<u32>::zeros(device, synapse_capacity),
            active_count: 0,
            capacity: synapse_capacity,
            needs_rebuild: true,
            prefix_sum_scratch: GpuBuffer::<u32>::zeros(device, synapse_capacity),
        }
    }

    /// Rebuild active_indices from active mask via GPU compact.
    /// Uses: prefix_sum(active) → compact → read active_count.
    pub fn rebuild(
        &mut self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        active: &GpuBuffer<u32>,
        synapse_count: usize,
    ) -> Result<()> {
        self.active_count = gpu_compact(
            device,
            kernels,
            active,
            &self.prefix_sum_scratch,
            &self.active_indices,
            synapse_count,
        )?;
        self.needs_rebuild = false;
        Ok(())
    }

    /// Mark that structural changes occurred (prune/grow/birth/death).
    pub fn invalidate(&mut self) {
        self.needs_rebuild = true;
    }

    /// Rebuild if invalidated, no-op otherwise.
    pub fn ensure_valid(
        &mut self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        active: &GpuBuffer<u32>,
        synapse_count: usize,
    ) -> Result<()> {
        if self.needs_rebuild {
            self.rebuild(device, kernels, active, synapse_count)?;
        }
        Ok(())
    }
}
