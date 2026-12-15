//! Session C Tests: Sparse Transmit Kernels
//!
//! Cross-validates sparse transmit against dense transmit at various sparsity levels.

use brain_gpu::{
    encode_transmit_sparse, GpuBuffer, GpuDevice, KernelRegistry, SparseSynapseIndex,
};
use brain_gpu::synapse::dispatch_1d;

fn setup() -> (GpuDevice, KernelRegistry) {
    let mut device = GpuDevice::new().expect("GPU device");
    let kernels = KernelRegistry::new(&mut device).expect("kernel registry");
    (device, kernels)
}

/// Run dense synapse_transmit on buffers and return post_current values.
fn run_dense_transmit(
    device: &GpuDevice,
    kernels: &KernelRegistry,
    pre_fired: &GpuBuffer<u32>,
    pre_indices: &GpuBuffer<u32>,
    post_indices: &GpuBuffer<u32>,
    weights: &GpuBuffer<f32>,
    neuron_count: usize,
    synapse_count: usize,
    gain: f32,
) -> Vec<f32> {
    let post_current = GpuBuffer::<f32>::zeros(device.metal_device(), neuron_count);
    let pipeline = kernels.get("synapse_transmit").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();

    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(&pre_fired.buffer), 0);
    enc.set_buffer(1, Some(&pre_indices.buffer), 0);
    enc.set_buffer(2, Some(&post_indices.buffer), 0);
    enc.set_buffer(3, Some(&weights.buffer), 0);
    enc.set_buffer(4, Some(&post_current.buffer), 0);
    enc.set_bytes(5, 4, &gain as *const f32 as *const _);
    let n = synapse_count as u32;
    enc.set_bytes(6, 4, &n as *const u32 as *const _);
    dispatch_1d(enc, pipeline, synapse_count);

    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    post_current.read()
}

/// Run sparse synapse_transmit on buffers and return post_current values.
fn run_sparse_transmit(
    device: &GpuDevice,
    kernels: &KernelRegistry,
    sparse: &SparseSynapseIndex,
    pre_fired: &GpuBuffer<u32>,
    pre_indices: &GpuBuffer<u32>,
    post_indices: &GpuBuffer<u32>,
    weights: &GpuBuffer<f32>,
    neuron_count: usize,
    gain: f32,
) -> Vec<f32> {
    let post_current = GpuBuffer::<f32>::zeros(device.metal_device(), neuron_count);
    let pipeline = kernels.get("synapse_transmit_sparse").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();

    encode_transmit_sparse(
        enc,
        pipeline,
        &sparse.active_indices,
        pre_fired,
        pre_indices,
        post_indices,
        weights,
        &post_current,
        gain,
        sparse.active_count,
    );

    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    post_current.read()
}

// ────────────────────────────────────────────────────────────────
// Cross-validation: sparse matches dense
// ────────────────────────────────────────────────────────────────

#[test]
fn sparse_transmit_matches_dense_all_active() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    // 10 neurons, 20 synapses, all active
    let neuron_count = 10;
    let synapse_count = 20;

    // Synapses: 0→1, 0→2, 1→3, 1→4, 2→5, ... (cycling through neurons)
    let pre_data: Vec<u32> = (0..synapse_count).map(|i| (i % neuron_count) as u32).collect();
    let post_data: Vec<u32> = (0..synapse_count).map(|i| ((i + 1) % neuron_count) as u32).collect();
    let weight_data: Vec<f32> = (0..synapse_count).map(|i| 0.5 + (i as f32) * 0.1).collect();

    let pre_indices = GpuBuffer::<u32>::from_slice(md, &pre_data);
    let post_indices = GpuBuffer::<u32>::from_slice(md, &post_data);
    let weights = GpuBuffer::<f32>::from_slice(md, &weight_data);

    // Neurons 0, 2, 4 fire
    let mut fired_data = vec![0u32; neuron_count];
    fired_data[0] = 1;
    fired_data[2] = 1;
    fired_data[4] = 1;
    let pre_fired = GpuBuffer::<u32>::from_slice(md, &fired_data);

    // All synapses active
    let active_mask = GpuBuffer::<u32>::filled(md, synapse_count, 1);
    let mut sparse = SparseSynapseIndex::new(md, synapse_count);
    sparse.rebuild(&device, &kernels, &active_mask, synapse_count).unwrap();
    assert_eq!(sparse.active_count, synapse_count);

    let gain = 1.0f32;
    let dense_result = run_dense_transmit(
        &device, &kernels, &pre_fired, &pre_indices, &post_indices, &weights,
        neuron_count, synapse_count, gain,
    );
    let sparse_result = run_sparse_transmit(
        &device, &kernels, &sparse, &pre_fired, &pre_indices, &post_indices, &weights,
        neuron_count, gain,
    );

    for i in 0..neuron_count {
        assert!(
            (dense_result[i] - sparse_result[i]).abs() < 1e-5,
            "neuron {} mismatch: dense={}, sparse={}",
            i, dense_result[i], sparse_result[i]
        );
    }
}

#[test]
fn sparse_transmit_matches_dense_simple() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    // 4 neurons, 6 synapses
    let neuron_count = 4;
    let synapse_count = 6;

    // Known connectivity:
    // syn0: 0→1 w=1.0  (active)
    // syn1: 0→2 w=2.0  (active)
    // syn2: 1→3 w=0.5  (active)
    // syn3: 2→0 w=1.5  (active)
    // syn4: 3→1 w=0.8  (active)
    // syn5: 3→2 w=0.3  (active)
    let pre_data = [0u32, 0, 1, 2, 3, 3];
    let post_data = [1u32, 2, 3, 0, 1, 2];
    let weight_data = [1.0f32, 2.0, 0.5, 1.5, 0.8, 0.3];

    let pre_indices = GpuBuffer::<u32>::from_slice(md, &pre_data);
    let post_indices = GpuBuffer::<u32>::from_slice(md, &post_data);
    let weights = GpuBuffer::<f32>::from_slice(md, &weight_data);

    // Neurons 0 and 3 fire
    let fired_data = [1u32, 0, 0, 1];
    let pre_fired = GpuBuffer::<u32>::from_slice(md, &fired_data);

    let active_mask = GpuBuffer::<u32>::filled(md, synapse_count, 1);
    let mut sparse = SparseSynapseIndex::new(md, synapse_count);
    sparse.rebuild(&device, &kernels, &active_mask, synapse_count).unwrap();

    let gain = 1.0f32;
    let dense_result = run_dense_transmit(
        &device, &kernels, &pre_fired, &pre_indices, &post_indices, &weights,
        neuron_count, synapse_count, gain,
    );
    let sparse_result = run_sparse_transmit(
        &device, &kernels, &sparse, &pre_fired, &pre_indices, &post_indices, &weights,
        neuron_count, gain,
    );

    // Fired: 0 and 3. syn0: 0→1 w=1.0, syn1: 0→2 w=2.0, syn4: 3→1 w=0.8, syn5: 3→2 w=0.3
    // neuron0: 0 (syn3: pre=2, not fired), neuron1: 1.0+0.8=1.8, neuron2: 2.0+0.3=2.3, neuron3: 0
    for i in 0..neuron_count {
        assert!(
            (dense_result[i] - sparse_result[i]).abs() < 1e-5,
            "neuron {} mismatch: dense={}, sparse={}",
            i, dense_result[i], sparse_result[i]
        );
    }
    // Also check absolute values
    assert!((sparse_result[0] - 0.0).abs() < 1e-5);
    assert!((sparse_result[1] - 1.8).abs() < 1e-5);
    assert!((sparse_result[2] - 2.3).abs() < 1e-5);
    assert!((sparse_result[3] - 0.0).abs() < 1e-5);
}

#[test]
fn sparse_transmit_matches_dense_with_gain() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let neuron_count = 4;
    let synapse_count = 4;

    let pre_data = [0u32, 0, 1, 2];
    let post_data = [1u32, 2, 3, 3];
    let weight_data = [1.0f32, 2.0, 0.5, 1.5];

    let pre_indices = GpuBuffer::<u32>::from_slice(md, &pre_data);
    let post_indices = GpuBuffer::<u32>::from_slice(md, &post_data);
    let weights = GpuBuffer::<f32>::from_slice(md, &weight_data);

    let fired_data = [1u32, 1, 1, 0];
    let pre_fired = GpuBuffer::<u32>::from_slice(md, &fired_data);

    let active_mask = GpuBuffer::<u32>::filled(md, synapse_count, 1);
    let mut sparse = SparseSynapseIndex::new(md, synapse_count);
    sparse.rebuild(&device, &kernels, &active_mask, synapse_count).unwrap();

    let gain = 2.5f32;
    let dense_result = run_dense_transmit(
        &device, &kernels, &pre_fired, &pre_indices, &post_indices, &weights,
        neuron_count, synapse_count, gain,
    );
    let sparse_result = run_sparse_transmit(
        &device, &kernels, &sparse, &pre_fired, &pre_indices, &post_indices, &weights,
        neuron_count, gain,
    );

    for i in 0..neuron_count {
        assert!(
            (dense_result[i] - sparse_result[i]).abs() < 1e-5,
            "neuron {} mismatch: dense={}, sparse={}",
            i, dense_result[i], sparse_result[i]
        );
    }
}

// ────────────────────────────────────────────────────────────────
// 50% pruned synapses
// ────────────────────────────────────────────────────────────────

#[test]
fn sparse_transmit_50_percent_pruned() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let neuron_count = 4;
    let synapse_count = 8;

    // 8 synapses, half pruned (even indices active, odd pruned)
    let pre_data = [0u32, 0, 1, 1, 2, 2, 3, 3];
    let post_data = [1u32, 2, 2, 3, 3, 0, 0, 1];
    let weight_data = [1.0f32, 2.0, 0.5, 1.5, 0.8, 0.3, 1.2, 0.7];

    let pre_indices = GpuBuffer::<u32>::from_slice(md, &pre_data);
    let post_indices = GpuBuffer::<u32>::from_slice(md, &post_data);
    let weights = GpuBuffer::<f32>::from_slice(md, &weight_data);

    // All neurons fire
    let fired_data = [1u32, 1, 1, 1];
    let pre_fired = GpuBuffer::<u32>::from_slice(md, &fired_data);

    // Only even synapses active
    let mask_data: Vec<u32> = (0..synapse_count).map(|i| if i % 2 == 0 { 1 } else { 0 }).collect();
    let active_mask = GpuBuffer::<u32>::from_slice(md, &mask_data);

    let mut sparse = SparseSynapseIndex::new(md, synapse_count);
    sparse.rebuild(&device, &kernels, &active_mask, synapse_count).unwrap();
    assert_eq!(sparse.active_count, 4);

    // Dense transmit with pruned weights zeroed (simulating what active mask does)
    let mut weights_zeroed = weight_data.to_vec();
    for i in 0..synapse_count {
        if mask_data[i] == 0 {
            weights_zeroed[i] = 0.0;
        }
    }
    let weights_dense = GpuBuffer::<f32>::from_slice(md, &weights_zeroed);

    let gain = 1.0f32;
    let dense_result = run_dense_transmit(
        &device, &kernels, &pre_fired, &pre_indices, &post_indices, &weights_dense,
        neuron_count, synapse_count, gain,
    );
    let sparse_result = run_sparse_transmit(
        &device, &kernels, &sparse, &pre_fired, &pre_indices, &post_indices, &weights,
        neuron_count, gain,
    );

    for i in 0..neuron_count {
        assert!(
            (dense_result[i] - sparse_result[i]).abs() < 1e-5,
            "neuron {} mismatch: dense={}, sparse={}",
            i, dense_result[i], sparse_result[i]
        );
    }
}

#[test]
fn sparse_transmit_50_percent_scattered() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let neuron_count = 6;
    let synapse_count = 10;

    let pre_data: Vec<u32> = (0..synapse_count).map(|i| (i % neuron_count) as u32).collect();
    let post_data: Vec<u32> = (0..synapse_count).map(|i| ((i + 1) % neuron_count) as u32).collect();
    let weight_data: Vec<f32> = (0..synapse_count).map(|i| 1.0 + (i as f32) * 0.5).collect();

    let pre_indices = GpuBuffer::<u32>::from_slice(md, &pre_data);
    let post_indices = GpuBuffer::<u32>::from_slice(md, &post_data);
    let weights = GpuBuffer::<f32>::from_slice(md, &weight_data);

    // Neurons 0, 2, 4 fire
    let mut fired_data = vec![0u32; neuron_count];
    fired_data[0] = 1;
    fired_data[2] = 1;
    fired_data[4] = 1;
    let pre_fired = GpuBuffer::<u32>::from_slice(md, &fired_data);

    // Scattered active: 0,2,5,7,9
    let mut mask_data = vec![0u32; synapse_count];
    for &i in &[0, 2, 5, 7, 9] {
        mask_data[i] = 1;
    }
    let active_mask = GpuBuffer::<u32>::from_slice(md, &mask_data);

    let mut sparse = SparseSynapseIndex::new(md, synapse_count);
    sparse.rebuild(&device, &kernels, &active_mask, synapse_count).unwrap();
    assert_eq!(sparse.active_count, 5);

    // Dense with zeroed pruned weights
    let mut weights_zeroed = weight_data.clone();
    for i in 0..synapse_count {
        if mask_data[i] == 0 {
            weights_zeroed[i] = 0.0;
        }
    }
    let weights_dense = GpuBuffer::<f32>::from_slice(md, &weights_zeroed);

    let gain = 1.0f32;
    let dense_result = run_dense_transmit(
        &device, &kernels, &pre_fired, &pre_indices, &post_indices, &weights_dense,
        neuron_count, synapse_count, gain,
    );
    let sparse_result = run_sparse_transmit(
        &device, &kernels, &sparse, &pre_fired, &pre_indices, &post_indices, &weights,
        neuron_count, gain,
    );

    for i in 0..neuron_count {
        assert!(
            (dense_result[i] - sparse_result[i]).abs() < 1e-5,
            "neuron {} mismatch: dense={}, sparse={}",
            i, dense_result[i], sparse_result[i]
        );
    }
}

// ────────────────────────────────────────────────────────────────
// 90% pruned synapses
// ────────────────────────────────────────────────────────────────

#[test]
fn sparse_transmit_90_percent_pruned() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let neuron_count = 10;
    let synapse_count = 100;

    let pre_data: Vec<u32> = (0..synapse_count).map(|i| (i % neuron_count) as u32).collect();
    let post_data: Vec<u32> = (0..synapse_count).map(|i| ((i * 3 + 1) % neuron_count) as u32).collect();
    let weight_data: Vec<f32> = (0..synapse_count).map(|i| 0.1 + (i as f32) * 0.01).collect();

    let pre_indices = GpuBuffer::<u32>::from_slice(md, &pre_data);
    let post_indices = GpuBuffer::<u32>::from_slice(md, &post_data);
    let weights = GpuBuffer::<f32>::from_slice(md, &weight_data);

    // All neurons fire
    let fired_data = vec![1u32; neuron_count];
    let pre_fired = GpuBuffer::<u32>::from_slice(md, &fired_data);

    // Only 10% active: every 10th synapse
    let mask_data: Vec<u32> = (0..synapse_count).map(|i| if i % 10 == 0 { 1 } else { 0 }).collect();
    let active_mask = GpuBuffer::<u32>::from_slice(md, &mask_data);

    let mut sparse = SparseSynapseIndex::new(md, synapse_count);
    sparse.rebuild(&device, &kernels, &active_mask, synapse_count).unwrap();
    assert_eq!(sparse.active_count, 10);

    let mut weights_zeroed = weight_data.clone();
    for i in 0..synapse_count {
        if mask_data[i] == 0 {
            weights_zeroed[i] = 0.0;
        }
    }
    let weights_dense = GpuBuffer::<f32>::from_slice(md, &weights_zeroed);

    let gain = 1.0f32;
    let dense_result = run_dense_transmit(
        &device, &kernels, &pre_fired, &pre_indices, &post_indices, &weights_dense,
        neuron_count, synapse_count, gain,
    );
    let sparse_result = run_sparse_transmit(
        &device, &kernels, &sparse, &pre_fired, &pre_indices, &post_indices, &weights,
        neuron_count, gain,
    );

    for i in 0..neuron_count {
        assert!(
            (dense_result[i] - sparse_result[i]).abs() < 1e-4,
            "neuron {} mismatch: dense={}, sparse={}",
            i, dense_result[i], sparse_result[i]
        );
    }
}

// ────────────────────────────────────────────────────────────────
// Known firing pattern correctness
// ────────────────────────────────────────────────────────────────

#[test]
fn sparse_transmit_known_firing_pattern() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    // 5 neurons, 5 synapses, specific connectivity
    let neuron_count = 5;
    let synapse_count = 5;

    // syn0: 0→1 w=10.0  active
    // syn1: 0→2 w=20.0  active
    // syn2: 1→3 w=5.0   pruned
    // syn3: 2→4 w=15.0  active
    // syn4: 4→0 w=3.0   active
    let pre_data = [0u32, 0, 1, 2, 4];
    let post_data = [1u32, 2, 3, 4, 0];
    let weight_data = [10.0f32, 20.0, 5.0, 15.0, 3.0];

    let pre_indices = GpuBuffer::<u32>::from_slice(md, &pre_data);
    let post_indices = GpuBuffer::<u32>::from_slice(md, &post_data);
    let weights = GpuBuffer::<f32>::from_slice(md, &weight_data);

    // Only neuron 0 and 4 fire
    let fired_data = [1u32, 0, 0, 0, 1];
    let pre_fired = GpuBuffer::<u32>::from_slice(md, &fired_data);

    // syn2 pruned (index 2)
    let mask_data = [1u32, 1, 0, 1, 1];
    let active_mask = GpuBuffer::<u32>::from_slice(md, &mask_data);

    let mut sparse = SparseSynapseIndex::new(md, synapse_count);
    sparse.rebuild(&device, &kernels, &active_mask, synapse_count).unwrap();
    assert_eq!(sparse.active_count, 4);

    let gain = 1.0f32;
    let result = run_sparse_transmit(
        &device, &kernels, &sparse, &pre_fired, &pre_indices, &post_indices, &weights,
        neuron_count, gain,
    );

    // neuron0: 4→0 fires, w=3.0 → 3.0
    // neuron1: 0→1 fires, w=10.0 → 10.0
    // neuron2: 0→2 fires, w=20.0 → 20.0
    // neuron3: 1→3 pruned, and neuron1 didn't fire anyway → 0.0
    // neuron4: 2→4, but neuron2 didn't fire → 0.0
    assert!((result[0] - 3.0).abs() < 1e-5, "n0: {}", result[0]);
    assert!((result[1] - 10.0).abs() < 1e-5, "n1: {}", result[1]);
    assert!((result[2] - 20.0).abs() < 1e-5, "n2: {}", result[2]);
    assert!((result[3] - 0.0).abs() < 1e-5, "n3: {}", result[3]);
    assert!((result[4] - 0.0).abs() < 1e-5, "n4: {}", result[4]);
}

#[test]
fn sparse_transmit_no_firing_zero_current() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let neuron_count = 4;
    let synapse_count = 6;

    let pre_data = [0u32, 0, 1, 1, 2, 3];
    let post_data = [1u32, 2, 2, 3, 3, 0];
    let weight_data = [1.0f32; 6];

    let pre_indices = GpuBuffer::<u32>::from_slice(md, &pre_data);
    let post_indices = GpuBuffer::<u32>::from_slice(md, &post_data);
    let weights = GpuBuffer::<f32>::from_slice(md, &weight_data);

    // No neurons fire
    let fired_data = [0u32; 4];
    let pre_fired = GpuBuffer::<u32>::from_slice(md, &fired_data);

    let active_mask = GpuBuffer::<u32>::filled(md, synapse_count, 1);
    let mut sparse = SparseSynapseIndex::new(md, synapse_count);
    sparse.rebuild(&device, &kernels, &active_mask, synapse_count).unwrap();

    let result = run_sparse_transmit(
        &device, &kernels, &sparse, &pre_fired, &pre_indices, &post_indices, &weights,
        neuron_count, 1.0,
    );

    for i in 0..neuron_count {
        assert!((result[i] - 0.0).abs() < 1e-5, "neuron {} not zero: {}", i, result[i]);
    }
}

// ────────────────────────────────────────────────────────────────
// Atomic accumulation: multiple pre → same post
// ────────────────────────────────────────────────────────────────

#[test]
fn sparse_transmit_atomic_accumulation() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    // 4 neurons, 4 synapses all targeting neuron 0
    let neuron_count = 4;
    let synapse_count = 4;

    let pre_data = [1u32, 2, 3, 1];
    let post_data = [0u32, 0, 0, 0]; // all → neuron 0
    let weight_data = [1.0f32, 2.0, 3.0, 4.0];

    let pre_indices = GpuBuffer::<u32>::from_slice(md, &pre_data);
    let post_indices = GpuBuffer::<u32>::from_slice(md, &post_data);
    let weights = GpuBuffer::<f32>::from_slice(md, &weight_data);

    // All pre-neurons fire
    let fired_data = [0u32, 1, 1, 1]; // neuron 0 doesn't fire, 1-3 fire
    let pre_fired = GpuBuffer::<u32>::from_slice(md, &fired_data);

    let active_mask = GpuBuffer::<u32>::filled(md, synapse_count, 1);
    let mut sparse = SparseSynapseIndex::new(md, synapse_count);
    sparse.rebuild(&device, &kernels, &active_mask, synapse_count).unwrap();

    let gain = 1.0f32;
    let result = run_sparse_transmit(
        &device, &kernels, &sparse, &pre_fired, &pre_indices, &post_indices, &weights,
        neuron_count, gain,
    );

    // neuron 0 should receive: 1.0 + 2.0 + 3.0 + 4.0 = 10.0
    assert!(
        (result[0] - 10.0).abs() < 1e-4,
        "atomic accumulation failed: expected 10.0, got {}",
        result[0]
    );
    // Other neurons should have zero
    for i in 1..neuron_count {
        assert!((result[i] - 0.0).abs() < 1e-5, "neuron {} not zero", i);
    }
}
