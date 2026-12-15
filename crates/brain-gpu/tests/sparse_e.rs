//! Session E Tests: Sparse Reward + Chemical Kernels
//!
//! Cross-validates sparse reward kernels against dense equivalents.
//! Tests cover apply_reward_sparse, apply_multi_chemical_reward_sparse,
//! reward_stdp_update_sparse, full reward cycle, and pruned-synapse isolation.

use brain_gpu::{
    encode_apply_reward_sparse, encode_apply_multi_chemical_reward_sparse,
    encode_reward_stdp_update_sparse,
    GpuBuffer, GpuDevice, KernelRegistry, SparseSynapseIndex,
};
use brain_gpu::synapse::dispatch_1d;
fn setup() -> (GpuDevice, KernelRegistry) {
    let mut device = GpuDevice::new().expect("GPU device");
    let kernels = KernelRegistry::new(&mut device).expect("kernel registry");
    (device, kernels)
}

// ── Dense apply_reward reference ─────────────────────────────────────────

#[allow(clippy::too_many_arguments)]
fn run_dense_apply_reward(
    device: &GpuDevice,
    kernels: &KernelRegistry,
    weights: &GpuBuffer<f32>,
    eligibility: &GpuBuffer<f32>,
    reward: f32,
    w_min: f32,
    w_max: f32,
    learning_rate: f32,
    synapse_count: usize,
) {
    let pipeline = kernels.get("apply_reward").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();

    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(&weights.buffer), 0);
    enc.set_buffer(1, Some(&eligibility.buffer), 0);
    enc.set_bytes(2, 4, &reward as *const f32 as *const _);
    enc.set_bytes(3, 4, &w_min as *const f32 as *const _);
    enc.set_bytes(4, 4, &w_max as *const f32 as *const _);
    enc.set_bytes(5, 4, &learning_rate as *const f32 as *const _);
    let n = synapse_count as u32;
    enc.set_bytes(6, 4, &n as *const u32 as *const _);
    dispatch_1d(enc, pipeline, synapse_count);

    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
}

fn run_sparse_apply_reward(
    device: &GpuDevice,
    kernels: &KernelRegistry,
    sparse: &SparseSynapseIndex,
    weights: &GpuBuffer<f32>,
    eligibility: &GpuBuffer<f32>,
    reward: f32,
    w_min: f32,
    w_max: f32,
    learning_rate: f32,
) {
    let pipeline = kernels.get("apply_reward_sparse").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();

    encode_apply_reward_sparse(
        enc,
        pipeline,
        &sparse.active_indices,
        weights,
        eligibility,
        reward,
        w_min,
        w_max,
        learning_rate,
        sparse.active_count,
    );

    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
}

// ── Dense apply_multi_chemical_reward reference ──────────────────────────

#[allow(clippy::too_many_arguments)]
fn run_dense_chemical_reward(
    device: &GpuDevice,
    kernels: &KernelRegistry,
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
    synapse_count: usize,
) {
    let pipeline = kernels.get("apply_multi_chemical_reward").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();

    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(&weights.buffer), 0);
    enc.set_buffer(1, Some(&eligibility.buffer), 0);
    enc.set_bytes(2, 4, &dopamine as *const f32 as *const _);
    enc.set_bytes(3, 4, &norepinephrine as *const f32 as *const _);
    enc.set_bytes(4, 4, &acetylcholine as *const f32 as *const _);
    enc.set_bytes(5, 4, &serotonin as *const f32 as *const _);
    enc.set_bytes(6, 4, &w_min as *const f32 as *const _);
    enc.set_bytes(7, 4, &w_max as *const f32 as *const _);
    enc.set_bytes(8, 4, &elig_decay as *const f32 as *const _);
    let n = synapse_count as u32;
    enc.set_bytes(9, 4, &n as *const u32 as *const _);
    enc.set_bytes(10, 4, &ne_multiplier as *const f32 as *const _);
    enc.set_bytes(11, 4, &serotonin_multiplier as *const f32 as *const _);
    dispatch_1d(enc, pipeline, synapse_count);

    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
}

#[allow(clippy::too_many_arguments)]
fn run_sparse_chemical_reward(
    device: &GpuDevice,
    kernels: &KernelRegistry,
    sparse: &SparseSynapseIndex,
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
) {
    let pipeline = kernels.get("apply_multi_chemical_reward_sparse").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();

    encode_apply_multi_chemical_reward_sparse(
        enc,
        pipeline,
        &sparse.active_indices,
        weights,
        eligibility,
        dopamine,
        norepinephrine,
        acetylcholine,
        serotonin,
        w_min,
        w_max,
        elig_decay,
        ne_multiplier,
        serotonin_multiplier,
        sparse.active_count,
    );

    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
}

// ── Dense reward_stdp_update reference ───────────────────────────────────

#[allow(clippy::too_many_arguments)]
fn run_dense_reward_stdp(
    device: &GpuDevice,
    kernels: &KernelRegistry,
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
    synapse_count: usize,
) {
    let pipeline = kernels.get("reward_stdp_update").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();

    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(&weights.buffer), 0);
    enc.set_buffer(1, Some(&eligibility.buffer), 0);
    enc.set_buffer(2, Some(&pre_trace.buffer), 0);
    enc.set_buffer(3, Some(&post_trace.buffer), 0);
    enc.set_buffer(4, Some(&pre_fired.buffer), 0);
    enc.set_buffer(5, Some(&post_fired.buffer), 0);
    enc.set_buffer(6, Some(&pre_indices.buffer), 0);
    enc.set_buffer(7, Some(&post_indices.buffer), 0);
    enc.set_bytes(8, 4, &reward as *const f32 as *const _);
    enc.set_bytes(9, 4, &elig_decay as *const f32 as *const _);
    enc.set_bytes(10, 4, &a_plus as *const f32 as *const _);
    enc.set_bytes(11, 4, &a_minus as *const f32 as *const _);
    enc.set_bytes(12, 4, &w_min as *const f32 as *const _);
    enc.set_bytes(13, 4, &w_max as *const f32 as *const _);
    enc.set_bytes(14, 4, &learning_rate as *const f32 as *const _);
    let n = synapse_count as u32;
    enc.set_bytes(15, 4, &n as *const u32 as *const _);
    dispatch_1d(enc, pipeline, synapse_count);

    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
}

#[allow(clippy::too_many_arguments)]
fn run_sparse_reward_stdp(
    device: &GpuDevice,
    kernels: &KernelRegistry,
    sparse: &SparseSynapseIndex,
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
) {
    let pipeline = kernels.get("reward_stdp_update_sparse").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();

    encode_reward_stdp_update_sparse(
        enc,
        pipeline,
        &sparse.active_indices,
        weights,
        eligibility,
        pre_trace,
        post_trace,
        pre_fired,
        post_fired,
        pre_indices,
        post_indices,
        reward,
        elig_decay,
        a_plus,
        a_minus,
        w_min,
        w_max,
        learning_rate,
        sparse.active_count,
    );

    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
}

// ═══════════════════════════════════════════════════════════════════════════
// APPLY REWARD TESTS
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn sparse_apply_reward_matches_dense_all_active() {
    let (device, kernels) = setup();
    let md = device.metal_device();
    let n_syn = 100;

    let weight_data: Vec<f32> = (0..n_syn).map(|i| 0.5 + (i as f32 * 0.001)).collect();
    let elig_data: Vec<f32> = (0..n_syn).map(|i| 0.1 * ((i % 5) as f32 - 2.0)).collect();
    let active_mask: Vec<u32> = vec![1; n_syn];

    let weights_dense = GpuBuffer::<f32>::from_slice(md, &weight_data);
    let weights_sparse = GpuBuffer::<f32>::from_slice(md, &weight_data);
    let elig_dense = GpuBuffer::<f32>::from_slice(md, &elig_data);
    let elig_sparse = GpuBuffer::<f32>::from_slice(md, &elig_data);
    let active = GpuBuffer::<u32>::from_slice(md, &active_mask);

    let mut sparse = SparseSynapseIndex::new(md, n_syn);
    sparse.rebuild(&device, &kernels, &active, n_syn).unwrap();
    assert_eq!(sparse.active_count, n_syn);

    let reward = 0.8f32;
    let w_min = 0.0f32;
    let w_max = 1.0f32;
    let lr = 0.01f32;

    run_dense_apply_reward(&device, &kernels, &weights_dense, &elig_dense, reward, w_min, w_max, lr, n_syn);
    run_sparse_apply_reward(&device, &kernels, &sparse, &weights_sparse, &elig_sparse, reward, w_min, w_max, lr);

    let dense_w = weights_dense.read();
    let sparse_w = weights_sparse.read();
    for i in 0..n_syn {
        assert!((dense_w[i] - sparse_w[i]).abs() < 1e-6,
            "weight[{}]: dense={}, sparse={}", i, dense_w[i], sparse_w[i]);
    }
}

#[test]
fn sparse_apply_reward_with_50_percent_pruned() {
    let (device, kernels) = setup();
    let md = device.metal_device();
    let n_syn = 100;

    let weight_data: Vec<f32> = (0..n_syn).map(|i| 0.5 + (i as f32 * 0.001)).collect();
    let elig_data: Vec<f32> = (0..n_syn).map(|i| 0.1 * ((i % 5) as f32 - 2.0)).collect();
    let active_mask: Vec<u32> = (0..n_syn).map(|i| if i % 2 == 0 { 1 } else { 0 }).collect();

    let weights_dense = GpuBuffer::<f32>::from_slice(md, &weight_data);
    let weights_sparse = GpuBuffer::<f32>::from_slice(md, &weight_data);
    let elig_dense = GpuBuffer::<f32>::from_slice(md, &elig_data);
    let elig_sparse = GpuBuffer::<f32>::from_slice(md, &elig_data);
    let active = GpuBuffer::<u32>::from_slice(md, &active_mask);

    let mut sparse = SparseSynapseIndex::new(md, n_syn);
    sparse.rebuild(&device, &kernels, &active, n_syn).unwrap();
    assert_eq!(sparse.active_count, 50);

    let reward = 0.5f32;
    let w_min = 0.0f32;
    let w_max = 2.0f32;
    let lr = 0.05f32;

    run_dense_apply_reward(&device, &kernels, &weights_dense, &elig_dense, reward, w_min, w_max, lr, n_syn);
    run_sparse_apply_reward(&device, &kernels, &sparse, &weights_sparse, &elig_sparse, reward, w_min, w_max, lr);

    let dense_w = weights_dense.read();
    let sparse_w = weights_sparse.read();

    // Active synapses must match dense
    for i in (0..n_syn).step_by(2) {
        assert!((dense_w[i] - sparse_w[i]).abs() < 1e-6,
            "active weight[{}]: dense={}, sparse={}", i, dense_w[i], sparse_w[i]);
    }
    // Pruned synapses must be untouched by sparse (original value)
    for i in (1..n_syn).step_by(2) {
        assert!((sparse_w[i] - weight_data[i]).abs() < 1e-6,
            "pruned weight[{}] should be untouched: got {}, expected {}", i, sparse_w[i], weight_data[i]);
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// CHEMICAL REWARD TESTS
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn sparse_chemical_reward_matches_dense_all_active() {
    let (device, kernels) = setup();
    let md = device.metal_device();
    let n_syn = 100;

    let weight_data: Vec<f32> = (0..n_syn).map(|i| 0.5 + (i as f32 * 0.001)).collect();
    let elig_data: Vec<f32> = (0..n_syn).map(|i| 0.1 * ((i % 5) as f32 - 2.0)).collect();
    let active_mask: Vec<u32> = vec![1; n_syn];

    let weights_dense = GpuBuffer::<f32>::from_slice(md, &weight_data);
    let weights_sparse = GpuBuffer::<f32>::from_slice(md, &weight_data);
    let elig_dense = GpuBuffer::<f32>::from_slice(md, &elig_data);
    let elig_sparse = GpuBuffer::<f32>::from_slice(md, &elig_data);
    let active = GpuBuffer::<u32>::from_slice(md, &active_mask);

    let mut sparse = SparseSynapseIndex::new(md, n_syn);
    sparse.rebuild(&device, &kernels, &active, n_syn).unwrap();

    let da = 0.7f32;
    let ne = 0.3f32;
    let ach = 0.9f32;
    let sht = 0.2f32;
    let w_min = 0.0f32;
    let w_max = 2.0f32;
    let elig_decay = 0.95f32;
    let ne_mult = 2.0f32;
    let sht_mult = 0.7f32;

    run_dense_chemical_reward(&device, &kernels, &weights_dense, &elig_dense,
        da, ne, ach, sht, w_min, w_max, elig_decay, ne_mult, sht_mult, n_syn);
    run_sparse_chemical_reward(&device, &kernels, &sparse, &weights_sparse, &elig_sparse,
        da, ne, ach, sht, w_min, w_max, elig_decay, ne_mult, sht_mult);

    let dense_w = weights_dense.read();
    let sparse_w = weights_sparse.read();
    let dense_e = elig_dense.read();
    let sparse_e = elig_sparse.read();

    for i in 0..n_syn {
        assert!((dense_w[i] - sparse_w[i]).abs() < 1e-5,
            "weight[{}]: dense={}, sparse={}", i, dense_w[i], sparse_w[i]);
        assert!((dense_e[i] - sparse_e[i]).abs() < 1e-5,
            "elig[{}]: dense={}, sparse={}", i, dense_e[i], sparse_e[i]);
    }
}

#[test]
fn sparse_chemical_reward_with_pruning() {
    let (device, kernels) = setup();
    let md = device.metal_device();
    let n_syn = 80;

    let weight_data: Vec<f32> = (0..n_syn).map(|i| 0.5 + (i as f32 * 0.001)).collect();
    let elig_data: Vec<f32> = (0..n_syn).map(|i| 0.1 * ((i % 5) as f32 - 2.0)).collect();
    // 75% active
    let active_mask: Vec<u32> = (0..n_syn).map(|i| if i % 4 != 3 { 1 } else { 0 }).collect();

    let weights_dense = GpuBuffer::<f32>::from_slice(md, &weight_data);
    let weights_sparse = GpuBuffer::<f32>::from_slice(md, &weight_data);
    let elig_dense = GpuBuffer::<f32>::from_slice(md, &elig_data);
    let elig_sparse = GpuBuffer::<f32>::from_slice(md, &elig_data);
    let active = GpuBuffer::<u32>::from_slice(md, &active_mask);

    let mut sparse = SparseSynapseIndex::new(md, n_syn);
    sparse.rebuild(&device, &kernels, &active, n_syn).unwrap();
    assert_eq!(sparse.active_count, 60);

    let da = 0.5f32;
    let ne = 0.4f32;
    let ach = 0.8f32;
    let sht = 0.1f32;
    let w_min = -1.0f32;
    let w_max = 3.0f32;
    let elig_decay = 0.9f32;
    let ne_mult = 1.5f32;
    let sht_mult = 0.5f32;

    run_dense_chemical_reward(&device, &kernels, &weights_dense, &elig_dense,
        da, ne, ach, sht, w_min, w_max, elig_decay, ne_mult, sht_mult, n_syn);
    run_sparse_chemical_reward(&device, &kernels, &sparse, &weights_sparse, &elig_sparse,
        da, ne, ach, sht, w_min, w_max, elig_decay, ne_mult, sht_mult);

    let dense_w = weights_dense.read();
    let sparse_w = weights_sparse.read();

    // Active synapses must match
    for i in 0..n_syn {
        if i % 4 != 3 {
            assert!((dense_w[i] - sparse_w[i]).abs() < 1e-5,
                "active weight[{}]: dense={}, sparse={}", i, dense_w[i], sparse_w[i]);
        }
    }

    // Pruned synapses untouched
    for i in (3..n_syn).step_by(4) {
        assert!((sparse_w[i] - weight_data[i]).abs() < 1e-6,
            "pruned weight[{}] should be untouched", i);
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// REWARD STDP UPDATE TESTS
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn sparse_reward_stdp_matches_dense_all_active() {
    let (device, kernels) = setup();
    let md = device.metal_device();
    let n_syn = 100;
    let n_neu = 10;

    let weight_data: Vec<f32> = (0..n_syn).map(|i| 0.5 + (i as f32 * 0.001)).collect();
    let elig_data: Vec<f32> = (0..n_syn).map(|i| 0.1 * ((i % 5) as f32 - 2.0)).collect();
    let pre_idx: Vec<u32> = (0..n_syn).map(|i| (i % n_neu) as u32).collect();
    let post_idx: Vec<u32> = (0..n_syn).map(|i| ((i + 1) % n_neu) as u32).collect();
    let trace_data: Vec<f32> = (0..n_neu).map(|i| 0.3 + (i as f32 * 0.01)).collect();
    let fired_data: Vec<u32> = (0..n_neu).map(|i| if i % 3 == 0 { 1 } else { 0 }).collect();
    let active_mask: Vec<u32> = vec![1; n_syn];

    let weights_dense = GpuBuffer::<f32>::from_slice(md, &weight_data);
    let weights_sparse = GpuBuffer::<f32>::from_slice(md, &weight_data);
    let elig_dense = GpuBuffer::<f32>::from_slice(md, &elig_data);
    let elig_sparse = GpuBuffer::<f32>::from_slice(md, &elig_data);
    let trace = GpuBuffer::<f32>::from_slice(md, &trace_data);
    let fired = GpuBuffer::<u32>::from_slice(md, &fired_data);
    let pre_indices = GpuBuffer::<u32>::from_slice(md, &pre_idx);
    let post_indices = GpuBuffer::<u32>::from_slice(md, &post_idx);
    let active = GpuBuffer::<u32>::from_slice(md, &active_mask);

    let mut sparse = SparseSynapseIndex::new(md, n_syn);
    sparse.rebuild(&device, &kernels, &active, n_syn).unwrap();

    let reward = 0.6f32;
    let elig_decay = 0.95f32;
    let a_plus = 0.01f32;
    let a_minus = 0.012f32;
    let w_min = 0.0f32;
    let w_max = 1.0f32;
    let lr = 0.005f32;

    run_dense_reward_stdp(&device, &kernels, &weights_dense, &elig_dense,
        &trace, &trace, &fired, &fired, &pre_indices, &post_indices,
        reward, elig_decay, a_plus, a_minus, w_min, w_max, lr, n_syn);

    run_sparse_reward_stdp(&device, &kernels, &sparse, &weights_sparse, &elig_sparse,
        &trace, &trace, &fired, &fired, &pre_indices, &post_indices,
        reward, elig_decay, a_plus, a_minus, w_min, w_max, lr);

    let dense_w = weights_dense.read();
    let sparse_w = weights_sparse.read();
    let dense_e = elig_dense.read();
    let sparse_e = elig_sparse.read();

    for i in 0..n_syn {
        assert!((dense_w[i] - sparse_w[i]).abs() < 1e-5,
            "weight[{}]: dense={}, sparse={}", i, dense_w[i], sparse_w[i]);
        assert!((dense_e[i] - sparse_e[i]).abs() < 1e-5,
            "elig[{}]: dense={}, sparse={}", i, dense_e[i], sparse_e[i]);
    }
}

#[test]
fn sparse_reward_stdp_with_50_percent_pruned() {
    let (device, kernels) = setup();
    let md = device.metal_device();
    let n_syn = 100;
    let n_neu = 10;

    let weight_data: Vec<f32> = (0..n_syn).map(|i| 0.5 + (i as f32 * 0.001)).collect();
    let elig_data: Vec<f32> = (0..n_syn).map(|i| 0.1 * ((i % 5) as f32 - 2.0)).collect();
    let pre_idx: Vec<u32> = (0..n_syn).map(|i| (i % n_neu) as u32).collect();
    let post_idx: Vec<u32> = (0..n_syn).map(|i| ((i + 1) % n_neu) as u32).collect();
    let trace_data: Vec<f32> = (0..n_neu).map(|i| 0.3 + (i as f32 * 0.01)).collect();
    let fired_data: Vec<u32> = (0..n_neu).map(|i| if i % 3 == 0 { 1 } else { 0 }).collect();
    let active_mask: Vec<u32> = (0..n_syn).map(|i| if i % 2 == 0 { 1 } else { 0 }).collect();

    let weights_dense = GpuBuffer::<f32>::from_slice(md, &weight_data);
    let weights_sparse = GpuBuffer::<f32>::from_slice(md, &weight_data);
    let elig_dense = GpuBuffer::<f32>::from_slice(md, &elig_data);
    let elig_sparse = GpuBuffer::<f32>::from_slice(md, &elig_data);
    let trace = GpuBuffer::<f32>::from_slice(md, &trace_data);
    let fired = GpuBuffer::<u32>::from_slice(md, &fired_data);
    let pre_indices = GpuBuffer::<u32>::from_slice(md, &pre_idx);
    let post_indices = GpuBuffer::<u32>::from_slice(md, &post_idx);
    let active = GpuBuffer::<u32>::from_slice(md, &active_mask);

    let mut sparse = SparseSynapseIndex::new(md, n_syn);
    sparse.rebuild(&device, &kernels, &active, n_syn).unwrap();
    assert_eq!(sparse.active_count, 50);

    let reward = -0.3f32;
    let elig_decay = 0.9f32;
    let a_plus = 0.02f32;
    let a_minus = 0.025f32;
    let w_min = -0.5f32;
    let w_max = 1.5f32;
    let lr = 0.01f32;

    run_dense_reward_stdp(&device, &kernels, &weights_dense, &elig_dense,
        &trace, &trace, &fired, &fired, &pre_indices, &post_indices,
        reward, elig_decay, a_plus, a_minus, w_min, w_max, lr, n_syn);

    run_sparse_reward_stdp(&device, &kernels, &sparse, &weights_sparse, &elig_sparse,
        &trace, &trace, &fired, &fired, &pre_indices, &post_indices,
        reward, elig_decay, a_plus, a_minus, w_min, w_max, lr);

    let dense_w = weights_dense.read();
    let sparse_w = weights_sparse.read();

    // Active synapses match
    for i in (0..n_syn).step_by(2) {
        assert!((dense_w[i] - sparse_w[i]).abs() < 1e-5,
            "active weight[{}]: dense={}, sparse={}", i, dense_w[i], sparse_w[i]);
    }

    // Pruned untouched
    for i in (1..n_syn).step_by(2) {
        assert!((sparse_w[i] - weight_data[i]).abs() < 1e-6,
            "pruned weight[{}] should be untouched", i);
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// FULL REWARD CYCLE TEST
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn sparse_full_reward_cycle_apply_then_chemical() {
    let (device, kernels) = setup();
    let md = device.metal_device();
    let n_syn = 64;

    let weight_data: Vec<f32> = (0..n_syn).map(|i| 0.5 + (i as f32 * 0.002)).collect();
    let elig_data: Vec<f32> = (0..n_syn).map(|i| 0.15 * ((i % 4) as f32 - 1.5)).collect();
    let active_mask: Vec<u32> = (0..n_syn).map(|i| if i % 3 != 0 { 1 } else { 0 }).collect();

    let weights_dense = GpuBuffer::<f32>::from_slice(md, &weight_data);
    let weights_sparse = GpuBuffer::<f32>::from_slice(md, &weight_data);
    let elig_dense = GpuBuffer::<f32>::from_slice(md, &elig_data);
    let elig_sparse = GpuBuffer::<f32>::from_slice(md, &elig_data);
    let active = GpuBuffer::<u32>::from_slice(md, &active_mask);

    let mut sparse = SparseSynapseIndex::new(md, n_syn);
    sparse.rebuild(&device, &kernels, &active, n_syn).unwrap();

    // Step 1: apply simple reward
    let reward = 0.4f32;
    let w_min = 0.0f32;
    let w_max = 2.0f32;
    let lr = 0.02f32;

    run_dense_apply_reward(&device, &kernels, &weights_dense, &elig_dense, reward, w_min, w_max, lr, n_syn);
    run_sparse_apply_reward(&device, &kernels, &sparse, &weights_sparse, &elig_sparse, reward, w_min, w_max, lr);

    // Step 2: apply chemical reward on top
    let da = 0.6f32;
    let ne = 0.2f32;
    let ach = 0.85f32;
    let sht = 0.15f32;
    let elig_decay = 0.92f32;
    let ne_mult = 2.0f32;
    let sht_mult = 0.7f32;

    run_dense_chemical_reward(&device, &kernels, &weights_dense, &elig_dense,
        da, ne, ach, sht, w_min, w_max, elig_decay, ne_mult, sht_mult, n_syn);
    run_sparse_chemical_reward(&device, &kernels, &sparse, &weights_sparse, &elig_sparse,
        da, ne, ach, sht, w_min, w_max, elig_decay, ne_mult, sht_mult);

    let dense_w = weights_dense.read();
    let sparse_w = weights_sparse.read();

    // Active synapses match after both steps
    for i in 0..n_syn {
        if active_mask[i] == 1 {
            assert!((dense_w[i] - sparse_w[i]).abs() < 1e-5,
                "active weight[{}]: dense={}, sparse={}", i, dense_w[i], sparse_w[i]);
        }
    }

    // Pruned synapses untouched by sparse
    for i in (0..n_syn).step_by(3) {
        assert!((sparse_w[i] - weight_data[i]).abs() < 1e-6,
            "pruned weight[{}] should be untouched", i);
    }
}
