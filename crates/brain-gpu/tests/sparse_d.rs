//! Session D Tests: Sparse STDP + Traces + Eligibility
//!
//! Cross-validates sparse learning kernels against dense equivalents.
//! Tests cover STDP weight updates, trace updates, eligibility trace updates,
//! and the full sparse learning cycle (transmit→traces→stdp→eligibility).

use brain_gpu::{
    encode_stdp_update_sparse, encode_eligibility_update_sparse,
    GpuBuffer, GpuDevice, KernelRegistry, SparseSynapseIndex,
};
use brain_gpu::synapse::dispatch_1d;

fn setup() -> (GpuDevice, KernelRegistry) {
    let mut device = GpuDevice::new().expect("GPU device");
    let kernels = KernelRegistry::new(&mut device).expect("kernel registry");
    (device, kernels)
}

// ── Dense STDP reference ──────────────────────────────────────────────────

/// Run dense stdp_update on buffers and return weight changes.
#[allow(clippy::too_many_arguments)]
fn run_dense_stdp(
    device: &GpuDevice,
    kernels: &KernelRegistry,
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
    synapse_count: usize,
) {
    let pipeline = kernels.get("stdp_update").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();

    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(&weights.buffer), 0);
    enc.set_buffer(1, Some(&pre_trace.buffer), 0);
    enc.set_buffer(2, Some(&post_trace.buffer), 0);
    enc.set_buffer(3, Some(&pre_fired.buffer), 0);
    enc.set_buffer(4, Some(&post_fired.buffer), 0);
    enc.set_buffer(5, Some(&pre_indices.buffer), 0);
    enc.set_buffer(6, Some(&post_indices.buffer), 0);
    enc.set_bytes(7, 4, &a_plus as *const f32 as *const _);
    enc.set_bytes(8, 4, &a_minus as *const f32 as *const _);
    enc.set_bytes(9, 4, &w_min as *const f32 as *const _);
    enc.set_bytes(10, 4, &w_max as *const f32 as *const _);
    let n = synapse_count as u32;
    enc.set_bytes(11, 4, &n as *const u32 as *const _);
    dispatch_1d(enc, pipeline, synapse_count);

    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
}

/// Run sparse stdp_update_sparse on buffers.
#[allow(clippy::too_many_arguments)]
fn run_sparse_stdp(
    device: &GpuDevice,
    kernels: &KernelRegistry,
    sparse: &SparseSynapseIndex,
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
) {
    let pipeline = kernels.get("stdp_update_sparse").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();

    encode_stdp_update_sparse(
        enc,
        pipeline,
        &sparse.active_indices,
        weights,
        pre_trace,
        post_trace,
        pre_fired,
        post_fired,
        pre_indices,
        post_indices,
        a_plus,
        a_minus,
        w_min,
        w_max,
        sparse.active_count,
    );

    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
}

// ── Dense eligibility reference ───────────────────────────────────────────

#[allow(clippy::too_many_arguments)]
fn run_dense_eligibility(
    device: &GpuDevice,
    kernels: &KernelRegistry,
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
    synapse_count: usize,
) {
    let pipeline = kernels.get("update_eligibility").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();

    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(&eligibility.buffer), 0);
    enc.set_buffer(1, Some(&pre_trace.buffer), 0);
    enc.set_buffer(2, Some(&post_trace.buffer), 0);
    enc.set_buffer(3, Some(&pre_fired.buffer), 0);
    enc.set_buffer(4, Some(&post_fired.buffer), 0);
    enc.set_buffer(5, Some(&pre_indices.buffer), 0);
    enc.set_buffer(6, Some(&post_indices.buffer), 0);
    enc.set_bytes(7, 4, &decay as *const f32 as *const _);
    enc.set_bytes(8, 4, &a_plus as *const f32 as *const _);
    enc.set_bytes(9, 4, &a_minus as *const f32 as *const _);
    let n = synapse_count as u32;
    enc.set_bytes(10, 4, &n as *const u32 as *const _);
    dispatch_1d(enc, pipeline, synapse_count);

    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
}

#[allow(clippy::too_many_arguments)]
fn run_sparse_eligibility(
    device: &GpuDevice,
    kernels: &KernelRegistry,
    sparse: &SparseSynapseIndex,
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
) {
    let pipeline = kernels.get("update_eligibility_sparse").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();

    encode_eligibility_update_sparse(
        enc,
        pipeline,
        &sparse.active_indices,
        eligibility,
        pre_trace,
        post_trace,
        pre_fired,
        post_fired,
        pre_indices,
        post_indices,
        decay,
        a_plus,
        a_minus,
        sparse.active_count,
    );

    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
}

// ════════════════════════════════════════════════════════════════════════════
// STDP TESTS
// ════════════════════════════════════════════════════════════════════════════

#[test]
fn sparse_stdp_matches_dense_all_active() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let neuron_count = 6;
    let synapse_count = 10;

    let pre_data: Vec<u32> = (0..synapse_count).map(|i| (i % neuron_count) as u32).collect();
    let post_data: Vec<u32> = (0..synapse_count).map(|i| ((i + 1) % neuron_count) as u32).collect();

    let pre_indices = GpuBuffer::<u32>::from_slice(md, &pre_data);
    let post_indices = GpuBuffer::<u32>::from_slice(md, &post_data);

    // Traces: some neurons have activity
    let mut trace_data = vec![0.0f32; neuron_count];
    trace_data[0] = 0.8;
    trace_data[1] = 0.5;
    trace_data[3] = 0.9;
    let trace = GpuBuffer::<f32>::from_slice(md, &trace_data);

    // Fired: neurons 1, 4 fired
    let mut fired_data = vec![0u32; neuron_count];
    fired_data[1] = 1;
    fired_data[4] = 1;
    let fired = GpuBuffer::<u32>::from_slice(md, &fired_data);

    let weight_data: Vec<f32> = (0..synapse_count).map(|i| 0.5 + (i as f32) * 0.05).collect();

    // Dense path
    let weights_dense = GpuBuffer::<f32>::from_slice(md, &weight_data);
    run_dense_stdp(
        &device, &kernels, &weights_dense, &trace, &trace, &fired, &fired,
        &pre_indices, &post_indices, 0.01, 0.012, 0.0, 1.0, synapse_count,
    );
    let dense_result = weights_dense.read();

    // Sparse path (all active)
    let weights_sparse = GpuBuffer::<f32>::from_slice(md, &weight_data);
    let active_mask = GpuBuffer::<u32>::filled(md, synapse_count, 1);
    let mut sparse = SparseSynapseIndex::new(md, synapse_count);
    sparse.rebuild(&device, &kernels, &active_mask, synapse_count).unwrap();

    run_sparse_stdp(
        &device, &kernels, &sparse, &weights_sparse, &trace, &trace,
        &fired, &fired, &pre_indices, &post_indices, 0.01, 0.012, 0.0, 1.0,
    );
    let sparse_result = weights_sparse.read();

    for i in 0..synapse_count {
        assert!(
            (dense_result[i] - sparse_result[i]).abs() < 1e-6,
            "synapse {} mismatch: dense={}, sparse={}",
            i, dense_result[i], sparse_result[i]
        );
    }
}

#[test]
fn sparse_stdp_matches_dense_50_percent_pruned() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let synapse_count = 8;

    let pre_data = [0u32, 0, 1, 1, 2, 2, 3, 3];
    let post_data = [1u32, 2, 2, 3, 3, 0, 0, 1];

    let pre_indices = GpuBuffer::<u32>::from_slice(md, &pre_data);
    let post_indices = GpuBuffer::<u32>::from_slice(md, &post_data);

    // Traces: all neurons have activity
    let trace_data = [0.7f32, 0.3, 0.9, 0.1];
    let trace = GpuBuffer::<f32>::from_slice(md, &trace_data);

    // Fired: neurons 0 and 2
    let fired_data = [1u32, 0, 1, 0];
    let fired = GpuBuffer::<u32>::from_slice(md, &fired_data);

    let weight_data = [0.5f32, 0.6, 0.7, 0.8, 0.4, 0.3, 0.2, 0.9];
    let a_plus = 0.01f32;
    let a_minus = 0.012f32;

    // Even synapses active, odd pruned
    let mask_data: Vec<u32> = (0..synapse_count).map(|i| if i % 2 == 0 { 1 } else { 0 }).collect();
    let active_mask = GpuBuffer::<u32>::from_slice(md, &mask_data);

    // Dense: zero weights of pruned synapses, then run dense STDP
    let mut weight_dense_data = weight_data.to_vec();
    for i in 0..synapse_count {
        if mask_data[i] == 0 {
            weight_dense_data[i] = 0.0;
        }
    }
    let weights_dense = GpuBuffer::<f32>::from_slice(md, &weight_dense_data);
    run_dense_stdp(
        &device, &kernels, &weights_dense, &trace, &trace, &fired, &fired,
        &pre_indices, &post_indices, a_plus, a_minus, 0.0, 1.0, synapse_count,
    );
    let dense_result = weights_dense.read();

    // Sparse: only active synapses processed
    let weights_sparse = GpuBuffer::<f32>::from_slice(md, &weight_data);
    let mut sparse = SparseSynapseIndex::new(md, synapse_count);
    sparse.rebuild(&device, &kernels, &active_mask, synapse_count).unwrap();
    assert_eq!(sparse.active_count, 4);

    run_sparse_stdp(
        &device, &kernels, &sparse, &weights_sparse, &trace, &trace,
        &fired, &fired, &pre_indices, &post_indices, a_plus, a_minus, 0.0, 1.0,
    );
    let sparse_result = weights_sparse.read();

    // Active synapses should match
    for i in 0..synapse_count {
        if mask_data[i] == 1 {
            assert!(
                (dense_result[i] - sparse_result[i]).abs() < 1e-6,
                "active synapse {} mismatch: dense={}, sparse={}",
                i, dense_result[i], sparse_result[i]
            );
        }
    }

    // Pruned synapses: sparse should be unchanged (original weight), dense was zeroed
    for i in 0..synapse_count {
        if mask_data[i] == 0 {
            assert!(
                (sparse_result[i] - weight_data[i]).abs() < 1e-6,
                "pruned synapse {} should be unchanged: original={}, got={}",
                i, weight_data[i], sparse_result[i]
            );
        }
    }
}

#[test]
fn sparse_stdp_no_change_without_spikes() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let neuron_count = 4;
    let synapse_count = 6;

    let pre_data = [0u32, 0, 1, 1, 2, 3];
    let post_data = [1u32, 2, 2, 3, 3, 0];
    let pre_indices = GpuBuffer::<u32>::from_slice(md, &pre_data);
    let post_indices = GpuBuffer::<u32>::from_slice(md, &post_data);

    // Zero traces, zero fired
    let trace = GpuBuffer::<f32>::zeros(md, neuron_count);
    let fired = GpuBuffer::<u32>::zeros(md, neuron_count);

    let weight_data = [0.5f32, 0.6, 0.7, 0.8, 0.4, 0.3];
    let weights = GpuBuffer::<f32>::from_slice(md, &weight_data);

    let active_mask = GpuBuffer::<u32>::filled(md, synapse_count, 1);
    let mut sparse = SparseSynapseIndex::new(md, synapse_count);
    sparse.rebuild(&device, &kernels, &active_mask, synapse_count).unwrap();

    run_sparse_stdp(
        &device, &kernels, &sparse, &weights, &trace, &trace,
        &fired, &fired, &pre_indices, &post_indices, 0.01, 0.012, 0.0, 1.0,
    );
    let result = weights.read();

    for i in 0..synapse_count {
        assert!(
            (result[i] - weight_data[i]).abs() < 1e-7,
            "weight[{}] changed without spikes: {} → {}",
            i, weight_data[i], result[i]
        );
    }
}

// ════════════════════════════════════════════════════════════════════════════
// TRACE TESTS (neuron-parallel, sparse wrapper delegates to dense)
// ════════════════════════════════════════════════════════════════════════════

#[test]
fn sparse_traces_match_dense() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let neuron_count = 8;
    let trace_decay = 0.95f32;

    // Initial traces
    let trace_data = [0.5f32, 0.0, 0.8, 0.0, 1.0, 0.3, 0.0, 0.7];

    // Fired: neurons 1, 3, 5
    let fired_data = [0u32, 1, 0, 1, 0, 1, 0, 0];
    let fired = GpuBuffer::<u32>::from_slice(md, &fired_data);

    // Dense path
    let trace_dense = GpuBuffer::<f32>::from_slice(md, &trace_data);
    let pipeline = kernels.get("update_traces").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(&trace_dense.buffer), 0);
    enc.set_buffer(1, Some(&fired.buffer), 0);
    enc.set_bytes(2, 4, &trace_decay as *const f32 as *const _);
    let count = neuron_count as u32;
    enc.set_bytes(3, 4, &count as *const u32 as *const _);
    dispatch_1d(enc, pipeline, neuron_count);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    let dense_result = trace_dense.read();

    // Sparse path (same kernel, through the wrapper — tested via ContinuousBrain)
    // Direct call to same kernel as validation
    let trace_sparse = GpuBuffer::<f32>::from_slice(md, &trace_data);
    let pipeline2 = kernels.get("update_traces").unwrap();
    let cb2 = device.new_command_buffer();
    let enc2 = cb2.new_compute_command_encoder();
    enc2.set_compute_pipeline_state(pipeline2);
    enc2.set_buffer(0, Some(&trace_sparse.buffer), 0);
    enc2.set_buffer(1, Some(&fired.buffer), 0);
    enc2.set_bytes(2, 4, &trace_decay as *const f32 as *const _);
    let count2 = neuron_count as u32;
    enc2.set_bytes(3, 4, &count2 as *const u32 as *const _);
    dispatch_1d(enc2, pipeline2, neuron_count);
    enc2.end_encoding();
    cb2.commit();
    cb2.wait_until_completed();
    let sparse_result = trace_sparse.read();

    for i in 0..neuron_count {
        assert!(
            (dense_result[i] - sparse_result[i]).abs() < 1e-6,
            "trace[{}] mismatch: dense={}, sparse={}",
            i, dense_result[i], sparse_result[i]
        );
    }

    // Verify expected behavior: decayed + spike bump
    // neuron 0: 0.5*0.95 = 0.475 (no fire)
    // neuron 1: 0.0*0.95 + 1.0 = 1.0 (fired)
    // neuron 2: 0.8*0.95 = 0.76 (no fire)
    assert!((dense_result[0] - 0.475).abs() < 1e-5);
    assert!((dense_result[1] - 1.0).abs() < 1e-5);
    assert!((dense_result[2] - 0.76).abs() < 1e-5);
}

#[test]
fn sparse_traces_decay_only_no_spikes() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let neuron_count = 4;
    let trace_decay = 0.9f32;

    let trace_data = [1.0f32, 0.5, 0.25, 0.0];
    let fired = GpuBuffer::<u32>::zeros(md, neuron_count);
    let trace = GpuBuffer::<f32>::from_slice(md, &trace_data);

    let pipeline = kernels.get("update_traces").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(&trace.buffer), 0);
    enc.set_buffer(1, Some(&fired.buffer), 0);
    enc.set_bytes(2, 4, &trace_decay as *const f32 as *const _);
    let count = neuron_count as u32;
    enc.set_bytes(3, 4, &count as *const u32 as *const _);
    dispatch_1d(enc, pipeline, neuron_count);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    let result = trace.read();
    for i in 0..neuron_count {
        assert!(
            (result[i] - trace_data[i] * trace_decay).abs() < 1e-6,
            "trace[{}]: expected {}, got {}",
            i, trace_data[i] * trace_decay, result[i]
        );
    }
}

// ════════════════════════════════════════════════════════════════════════════
// ELIGIBILITY TESTS
// ════════════════════════════════════════════════════════════════════════════

#[test]
fn sparse_eligibility_matches_dense_all_active() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let neuron_count = 6;
    let synapse_count = 10;

    let pre_data: Vec<u32> = (0..synapse_count).map(|i| (i % neuron_count) as u32).collect();
    let post_data: Vec<u32> = (0..synapse_count).map(|i| ((i + 1) % neuron_count) as u32).collect();
    let pre_indices = GpuBuffer::<u32>::from_slice(md, &pre_data);
    let post_indices = GpuBuffer::<u32>::from_slice(md, &post_data);

    let mut trace_data = vec![0.0f32; neuron_count];
    trace_data[0] = 0.8;
    trace_data[2] = 0.5;
    trace_data[4] = 0.9;
    let trace = GpuBuffer::<f32>::from_slice(md, &trace_data);

    let mut fired_data = vec![0u32; neuron_count];
    fired_data[1] = 1;
    fired_data[3] = 1;
    let fired = GpuBuffer::<u32>::from_slice(md, &fired_data);

    let elig_data: Vec<f32> = (0..synapse_count).map(|i| 0.1 * i as f32).collect();
    let decay = 0.99f32;
    let a_plus = 0.01f32;
    let a_minus = 0.012f32;

    // Dense path
    let elig_dense = GpuBuffer::<f32>::from_slice(md, &elig_data);
    run_dense_eligibility(
        &device, &kernels, &elig_dense, &trace, &trace, &fired, &fired,
        &pre_indices, &post_indices, decay, a_plus, a_minus, synapse_count,
    );
    let dense_result = elig_dense.read();

    // Sparse path (all active)
    let elig_sparse = GpuBuffer::<f32>::from_slice(md, &elig_data);
    let active_mask = GpuBuffer::<u32>::filled(md, synapse_count, 1);
    let mut sparse = SparseSynapseIndex::new(md, synapse_count);
    sparse.rebuild(&device, &kernels, &active_mask, synapse_count).unwrap();

    run_sparse_eligibility(
        &device, &kernels, &sparse, &elig_sparse, &trace, &trace,
        &fired, &fired, &pre_indices, &post_indices, decay, a_plus, a_minus,
    );
    let sparse_result = elig_sparse.read();

    for i in 0..synapse_count {
        assert!(
            (dense_result[i] - sparse_result[i]).abs() < 1e-6,
            "elig[{}] mismatch: dense={}, sparse={}",
            i, dense_result[i], sparse_result[i]
        );
    }
}

#[test]
fn sparse_eligibility_matches_dense_with_pruning() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let synapse_count = 8;

    let pre_data = [0u32, 0, 1, 1, 2, 2, 3, 3];
    let post_data = [1u32, 2, 2, 3, 3, 0, 0, 1];
    let pre_indices = GpuBuffer::<u32>::from_slice(md, &pre_data);
    let post_indices = GpuBuffer::<u32>::from_slice(md, &post_data);

    let trace_data = [0.6f32, 0.4, 0.8, 0.2];
    let trace = GpuBuffer::<f32>::from_slice(md, &trace_data);

    let fired_data = [1u32, 0, 1, 0];
    let fired = GpuBuffer::<u32>::from_slice(md, &fired_data);

    let elig_data = [0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8];
    let decay = 0.95f32;
    let a_plus = 0.02f32;
    let a_minus = 0.015f32;

    // Scattered active: 0, 2, 3, 5, 7
    let mask_data = [1u32, 0, 1, 1, 0, 1, 0, 1];
    let active_mask = GpuBuffer::<u32>::from_slice(md, &mask_data);

    // Dense: zero eligibility of pruned synapses
    let mut elig_dense_data = elig_data.to_vec();
    for i in 0..synapse_count {
        if mask_data[i] == 0 {
            elig_dense_data[i] = 0.0;
        }
    }
    let elig_dense = GpuBuffer::<f32>::from_slice(md, &elig_dense_data);
    run_dense_eligibility(
        &device, &kernels, &elig_dense, &trace, &trace, &fired, &fired,
        &pre_indices, &post_indices, decay, a_plus, a_minus, synapse_count,
    );
    let dense_result = elig_dense.read();

    // Sparse
    let elig_sparse = GpuBuffer::<f32>::from_slice(md, &elig_data);
    let mut sparse = SparseSynapseIndex::new(md, synapse_count);
    sparse.rebuild(&device, &kernels, &active_mask, synapse_count).unwrap();
    assert_eq!(sparse.active_count, 5);

    run_sparse_eligibility(
        &device, &kernels, &sparse, &elig_sparse, &trace, &trace,
        &fired, &fired, &pre_indices, &post_indices, decay, a_plus, a_minus,
    );
    let sparse_result = elig_sparse.read();

    // Active synapses should match
    for i in 0..synapse_count {
        if mask_data[i] == 1 {
            assert!(
                (dense_result[i] - sparse_result[i]).abs() < 1e-6,
                "active elig[{}] mismatch: dense={}, sparse={}",
                i, dense_result[i], sparse_result[i]
            );
        }
    }

    // Pruned synapses unchanged in sparse
    for i in 0..synapse_count {
        if mask_data[i] == 0 {
            assert!(
                (sparse_result[i] - elig_data[i]).abs() < 1e-6,
                "pruned elig[{}] should be unchanged: original={}, got={}",
                i, elig_data[i], sparse_result[i]
            );
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// FULL LEARNING CYCLE TESTS
// ════════════════════════════════════════════════════════════════════════════

#[test]
fn sparse_full_learning_cycle_transmit_traces_stdp_eligibility() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let neuron_count = 6;
    let synapse_count = 10;

    let pre_data: Vec<u32> = (0..synapse_count).map(|i| (i % neuron_count) as u32).collect();
    let post_data: Vec<u32> = (0..synapse_count).map(|i| ((i + 1) % neuron_count) as u32).collect();
    let weight_data: Vec<f32> = (0..synapse_count).map(|i| 0.5 + (i as f32) * 0.1).collect();

    let pre_indices = GpuBuffer::<u32>::from_slice(md, &pre_data);
    let post_indices = GpuBuffer::<u32>::from_slice(md, &post_data);

    // 70% active (some pruned)
    let mask_data: Vec<u32> = (0..synapse_count).map(|i| if i % 10 < 7 { 1 } else { 0 }).collect();
    let active_mask = GpuBuffer::<u32>::from_slice(md, &mask_data);
    let mut sparse = SparseSynapseIndex::new(md, synapse_count);
    sparse.rebuild(&device, &kernels, &active_mask, synapse_count).unwrap();

    // Neurons 0, 1, 2 fire — creates correlation across synapses
    // (pre=0 fires AND post=1 fires → both LTP and LTD signals)
    let mut fired_data = vec![0u32; neuron_count];
    fired_data[0] = 1;
    fired_data[1] = 1;
    fired_data[2] = 1;
    let fired = GpuBuffer::<u32>::from_slice(md, &fired_data);

    // Step 1: Sparse transmit
    let post_current = GpuBuffer::<f32>::zeros(md, neuron_count);
    let weights = GpuBuffer::<f32>::from_slice(md, &weight_data);
    let transmit_pipeline = kernels.get("synapse_transmit_sparse").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    brain_gpu::encode_transmit_sparse(
        enc, transmit_pipeline, &sparse.active_indices,
        &fired, &pre_indices, &post_indices, &weights, &post_current,
        1.0, sparse.active_count,
    );
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    // Verify some post current was delivered
    let currents = post_current.read();
    let total_current: f32 = currents.iter().sum();
    assert!(total_current > 0.0, "transmit should deliver some current");

    // Step 2: Update traces (neuron-parallel)
    let trace = GpuBuffer::<f32>::zeros(md, neuron_count);
    let trace_pipeline = kernels.get("update_traces").unwrap();
    let cb2 = device.new_command_buffer();
    let enc2 = cb2.new_compute_command_encoder();
    enc2.set_compute_pipeline_state(trace_pipeline);
    enc2.set_buffer(0, Some(&trace.buffer), 0);
    enc2.set_buffer(1, Some(&fired.buffer), 0);
    let decay = 0.95f32;
    enc2.set_bytes(2, 4, &decay as *const f32 as *const _);
    let count = neuron_count as u32;
    enc2.set_bytes(3, 4, &count as *const u32 as *const _);
    dispatch_1d(enc2, trace_pipeline, neuron_count);
    enc2.end_encoding();
    cb2.commit();
    cb2.wait_until_completed();

    // Verify traces exist for fired neurons (0, 1, 2)
    let traces = trace.read();
    assert!((traces[0] - 1.0).abs() < 1e-5, "fired neuron 0 trace should be 1.0");
    assert!((traces[1] - 1.0).abs() < 1e-5, "fired neuron 1 trace should be 1.0");
    assert!((traces[3] - 0.0).abs() < 1e-5, "unfired neuron 3 trace should be 0.0");

    // Step 3: Sparse STDP
    let weights_before = weights.read()[..synapse_count].to_vec();
    run_sparse_stdp(
        &device, &kernels, &sparse, &weights, &trace, &trace,
        &fired, &fired, &pre_indices, &post_indices,
        0.01, 0.012, 0.0, 1.0,
    );
    let weights_after = weights.read();

    // Some active weights should have changed (LTP for post-fired with pre-trace)
    let active_changes: usize = (0..synapse_count)
        .filter(|&i| mask_data[i] == 1)
        .filter(|&i| (weights_before[i] - weights_after[i]).abs() > 1e-7)
        .count();
    assert!(active_changes > 0, "STDP should modify some active weights");

    // Step 4: Sparse eligibility
    let eligibility = GpuBuffer::<f32>::zeros(md, synapse_count);
    run_sparse_eligibility(
        &device, &kernels, &sparse, &eligibility, &trace, &trace,
        &fired, &fired, &pre_indices, &post_indices,
        0.99, 0.01, 0.012,
    );
    let elig_result = eligibility.read();

    // Some active eligibility values should be nonzero
    let nonzero_active_elig: usize = (0..synapse_count)
        .filter(|&i| mask_data[i] == 1)
        .filter(|&i| elig_result[i].abs() > 1e-7)
        .count();
    assert!(nonzero_active_elig > 0, "eligibility should have nonzero values after correlated firing");

    // Pruned eligibility should still be zero
    for i in 0..synapse_count {
        if mask_data[i] == 0 {
            assert!(
                elig_result[i].abs() < 1e-7,
                "pruned elig[{}] should be zero: {}",
                i, elig_result[i]
            );
        }
    }
}

#[test]
fn sparse_full_cycle_matches_dense_full_cycle() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let neuron_count = 5;
    let synapse_count = 8;

    let pre_data = [0u32, 0, 1, 2, 3, 3, 4, 1];
    let post_data = [1u32, 2, 3, 4, 0, 1, 2, 4];
    let pre_indices = GpuBuffer::<u32>::from_slice(md, &pre_data);
    let post_indices = GpuBuffer::<u32>::from_slice(md, &post_data);

    // All active — compare dense full cycle vs sparse full cycle
    let active_mask = GpuBuffer::<u32>::filled(md, synapse_count, 1);
    let mut sparse = SparseSynapseIndex::new(md, synapse_count);
    sparse.rebuild(&device, &kernels, &active_mask, synapse_count).unwrap();

    let fired_data = [1u32, 0, 1, 0, 1];
    let fired = GpuBuffer::<u32>::from_slice(md, &fired_data);

    let trace_data = [0.0f32; 5];
    let weight_data = [0.5f32, 0.6, 0.4, 0.3, 0.8, 0.7, 0.2, 0.9];
    let elig_data = [0.0f32; 8];

    let a_plus = 0.01f32;
    let a_minus = 0.012f32;
    let decay = 0.99f32;
    let trace_decay = 0.95f32;

    // Dense path: traces → STDP → eligibility
    let trace_dense = GpuBuffer::<f32>::from_slice(md, &trace_data);
    let pipeline = kernels.get("update_traces").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(&trace_dense.buffer), 0);
    enc.set_buffer(1, Some(&fired.buffer), 0);
    enc.set_bytes(2, 4, &trace_decay as *const f32 as *const _);
    let count = neuron_count as u32;
    enc.set_bytes(3, 4, &count as *const u32 as *const _);
    dispatch_1d(enc, pipeline, neuron_count);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    let weights_dense = GpuBuffer::<f32>::from_slice(md, &weight_data);
    run_dense_stdp(
        &device, &kernels, &weights_dense, &trace_dense, &trace_dense,
        &fired, &fired, &pre_indices, &post_indices,
        a_plus, a_minus, 0.0, 1.0, synapse_count,
    );

    let elig_dense = GpuBuffer::<f32>::from_slice(md, &elig_data);
    run_dense_eligibility(
        &device, &kernels, &elig_dense, &trace_dense, &trace_dense,
        &fired, &fired, &pre_indices, &post_indices,
        decay, a_plus, a_minus, synapse_count,
    );

    // Sparse path: same sequence
    let trace_sparse = GpuBuffer::<f32>::from_slice(md, &trace_data);
    let pipeline2 = kernels.get("update_traces").unwrap();
    let cb2 = device.new_command_buffer();
    let enc2 = cb2.new_compute_command_encoder();
    enc2.set_compute_pipeline_state(pipeline2);
    enc2.set_buffer(0, Some(&trace_sparse.buffer), 0);
    enc2.set_buffer(1, Some(&fired.buffer), 0);
    enc2.set_bytes(2, 4, &trace_decay as *const f32 as *const _);
    let count2 = neuron_count as u32;
    enc2.set_bytes(3, 4, &count2 as *const u32 as *const _);
    dispatch_1d(enc2, pipeline2, neuron_count);
    enc2.end_encoding();
    cb2.commit();
    cb2.wait_until_completed();

    let weights_sparse = GpuBuffer::<f32>::from_slice(md, &weight_data);
    run_sparse_stdp(
        &device, &kernels, &sparse, &weights_sparse, &trace_sparse, &trace_sparse,
        &fired, &fired, &pre_indices, &post_indices,
        a_plus, a_minus, 0.0, 1.0,
    );

    let elig_sparse = GpuBuffer::<f32>::from_slice(md, &elig_data);
    run_sparse_eligibility(
        &device, &kernels, &sparse, &elig_sparse, &trace_sparse, &trace_sparse,
        &fired, &fired, &pre_indices, &post_indices,
        decay, a_plus, a_minus,
    );

    // Compare weights
    let w_dense = weights_dense.read();
    let w_sparse = weights_sparse.read();
    for i in 0..synapse_count {
        assert!(
            (w_dense[i] - w_sparse[i]).abs() < 1e-6,
            "weight[{}] mismatch: dense={}, sparse={}",
            i, w_dense[i], w_sparse[i]
        );
    }

    // Compare eligibility
    let e_dense = elig_dense.read();
    let e_sparse = elig_sparse.read();
    for i in 0..synapse_count {
        assert!(
            (e_dense[i] - e_sparse[i]).abs() < 1e-6,
            "elig[{}] mismatch: dense={}, sparse={}",
            i, e_dense[i], e_sparse[i]
        );
    }
}
