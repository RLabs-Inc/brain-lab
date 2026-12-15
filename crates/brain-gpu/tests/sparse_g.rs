//! Session G Tests: Sparse v2 Transmit (Delays, STP, Inhibition)
//!
//! Tests sparse variants of v2 transmit kernels against their dense counterparts.
//! Each mechanism (inhibition, STP, delays) tested independently and combined.

use brain_gpu::{
    encode_transmit_v2_no_delay_sparse, encode_transmit_v2_sparse,
    GpuBuffer, GpuDevice, KernelRegistry, SparseSynapseIndex,
};
use brain_gpu::synapse::dispatch_1d;

fn setup() -> (GpuDevice, KernelRegistry) {
    let mut device = GpuDevice::new().expect("GPU device");
    let kernels = KernelRegistry::new(&mut device).expect("kernel registry");
    (device, kernels)
}

/// Run dense synapse_transmit_v2_no_delay and return post_current values.
fn run_dense_v2_no_delay(
    device: &GpuDevice,
    kernels: &KernelRegistry,
    pre_fired: &GpuBuffer<u32>,
    pre_indices: &GpuBuffer<u32>,
    post_indices: &GpuBuffer<u32>,
    weights: &GpuBuffer<f32>,
    neuron_type: &GpuBuffer<u32>,
    facilitation: &GpuBuffer<f32>,
    depression: &GpuBuffer<f32>,
    neuron_count: usize,
    synapse_count: usize,
    gain: f32,
) -> Vec<f32> {
    let post_current = GpuBuffer::<f32>::zeros(device.metal_device(), neuron_count);
    let pipeline = kernels.get("synapse_transmit_v2_no_delay").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();

    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(&pre_fired.buffer), 0);
    enc.set_buffer(1, Some(&pre_indices.buffer), 0);
    enc.set_buffer(2, Some(&post_indices.buffer), 0);
    enc.set_buffer(3, Some(&weights.buffer), 0);
    enc.set_buffer(4, Some(&post_current.buffer), 0);
    enc.set_buffer(5, Some(&neuron_type.buffer), 0);
    enc.set_buffer(6, Some(&facilitation.buffer), 0);
    enc.set_buffer(7, Some(&depression.buffer), 0);
    enc.set_bytes(8, 4, &gain as *const f32 as *const _);
    let n = synapse_count as u32;
    enc.set_bytes(9, 4, &n as *const u32 as *const _);
    dispatch_1d(enc, pipeline, synapse_count);

    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    post_current.read()
}

/// Run sparse synapse_transmit_v2_no_delay and return post_current values.
fn run_sparse_v2_no_delay(
    device: &GpuDevice,
    kernels: &KernelRegistry,
    sparse: &SparseSynapseIndex,
    pre_fired: &GpuBuffer<u32>,
    pre_indices: &GpuBuffer<u32>,
    post_indices: &GpuBuffer<u32>,
    weights: &GpuBuffer<f32>,
    neuron_type: &GpuBuffer<u32>,
    facilitation: &GpuBuffer<f32>,
    depression: &GpuBuffer<f32>,
    neuron_count: usize,
    gain: f32,
) -> Vec<f32> {
    let post_current = GpuBuffer::<f32>::zeros(device.metal_device(), neuron_count);
    let pipeline = kernels.get("synapse_transmit_v2_no_delay_sparse").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();

    encode_transmit_v2_no_delay_sparse(
        enc,
        pipeline,
        &sparse.active_indices,
        pre_fired,
        pre_indices,
        post_indices,
        weights,
        &post_current,
        neuron_type,
        facilitation,
        depression,
        gain,
        sparse.active_count,
    );

    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    post_current.read()
}

/// Run dense synapse_transmit_v2 (with delays) and return post_current values.
fn run_dense_v2(
    device: &GpuDevice,
    kernels: &KernelRegistry,
    pre_indices: &GpuBuffer<u32>,
    post_indices: &GpuBuffer<u32>,
    weights: &GpuBuffer<f32>,
    neuron_type: &GpuBuffer<u32>,
    facilitation: &GpuBuffer<f32>,
    depression: &GpuBuffer<f32>,
    spike_history: &GpuBuffer<u32>,
    delay_buffer: &GpuBuffer<u32>,
    history_length: u32,
    current_step: u32,
    neuron_count: usize,
    synapse_count: usize,
    gain: f32,
) -> Vec<f32> {
    let post_current = GpuBuffer::<f32>::zeros(device.metal_device(), neuron_count);
    let pipeline = kernels.get("synapse_transmit_v2").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();

    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(&pre_indices.buffer), 0);
    enc.set_buffer(1, Some(&post_indices.buffer), 0);
    enc.set_buffer(2, Some(&weights.buffer), 0);
    enc.set_buffer(3, Some(&post_current.buffer), 0);
    enc.set_buffer(4, Some(&neuron_type.buffer), 0);
    enc.set_buffer(5, Some(&facilitation.buffer), 0);
    enc.set_buffer(6, Some(&depression.buffer), 0);
    enc.set_buffer(7, Some(&spike_history.buffer), 0);
    enc.set_buffer(8, Some(&delay_buffer.buffer), 0);
    enc.set_bytes(9, 4, &history_length as *const u32 as *const _);
    enc.set_bytes(10, 4, &current_step as *const u32 as *const _);
    enc.set_bytes(11, 4, &gain as *const f32 as *const _);
    let n = synapse_count as u32;
    enc.set_bytes(12, 4, &n as *const u32 as *const _);
    let pop_size = neuron_count as u32;
    enc.set_bytes(13, 4, &pop_size as *const u32 as *const _);
    dispatch_1d(enc, pipeline, synapse_count);

    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    post_current.read()
}

/// Run sparse synapse_transmit_v2 (with delays) and return post_current values.
fn run_sparse_v2(
    device: &GpuDevice,
    kernels: &KernelRegistry,
    sparse: &SparseSynapseIndex,
    pre_indices: &GpuBuffer<u32>,
    post_indices: &GpuBuffer<u32>,
    weights: &GpuBuffer<f32>,
    neuron_type: &GpuBuffer<u32>,
    facilitation: &GpuBuffer<f32>,
    depression: &GpuBuffer<f32>,
    spike_history: &GpuBuffer<u32>,
    delay_buffer: &GpuBuffer<u32>,
    history_length: u32,
    current_step: u32,
    neuron_count: usize,
    gain: f32,
) -> Vec<f32> {
    let post_current = GpuBuffer::<f32>::zeros(device.metal_device(), neuron_count);
    let pipeline = kernels.get("synapse_transmit_v2_sparse").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();

    encode_transmit_v2_sparse(
        enc,
        pipeline,
        &sparse.active_indices,
        pre_indices,
        post_indices,
        weights,
        &post_current,
        neuron_type,
        facilitation,
        depression,
        spike_history,
        delay_buffer,
        history_length,
        current_step,
        gain,
        sparse.active_count,
    );

    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    post_current.read()
}

fn build_sparse_index(
    device: &GpuDevice,
    kernels: &KernelRegistry,
    active: &GpuBuffer<u32>,
    synapse_count: usize,
) -> SparseSynapseIndex {
    let mut sparse = SparseSynapseIndex::new(device.metal_device(), synapse_count);
    sparse.rebuild(device, kernels, active, synapse_count).unwrap();
    sparse
}

// ──────────────────────────────────────────────────────────────────
// Test 1: v2 no-delay sparse matches dense (all active, all excitatory)
// ──────────────────────────────────────────────────────────────────

#[test]
fn v2_no_delay_sparse_matches_dense_all_active() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let neuron_count = 8;
    let synapse_count = 16;

    // Connectivity: i→(i+1)%8
    let pre_data: Vec<u32> = (0..synapse_count).map(|i| (i % neuron_count) as u32).collect();
    let post_data: Vec<u32> = (0..synapse_count).map(|i| ((i + 1) % neuron_count) as u32).collect();
    let weight_data: Vec<f32> = (0..synapse_count).map(|i| 0.1 * (i as f32 + 1.0)).collect();
    let fired_data: Vec<u32> = vec![1, 0, 1, 0, 1, 0, 1, 0]; // even neurons fire
    let neuron_types: Vec<u32> = vec![0; neuron_count]; // all excitatory
    let facil_data: Vec<f32> = vec![0.5; synapse_count]; // neutral STP
    let depress_data: Vec<f32> = vec![1.0; synapse_count]; // no depression
    let active_data: Vec<u32> = vec![1; synapse_count]; // all active

    let pre_indices = GpuBuffer::from_slice(md, &pre_data);
    let post_indices = GpuBuffer::from_slice(md, &post_data);
    let weights = GpuBuffer::from_slice(md, &weight_data);
    let pre_fired = GpuBuffer::from_slice(md, &fired_data);
    let neuron_type = GpuBuffer::from_slice(md, &neuron_types);
    let facilitation = GpuBuffer::from_slice(md, &facil_data);
    let depression = GpuBuffer::from_slice(md, &depress_data);
    let active = GpuBuffer::from_slice(md, &active_data);
    let gain: f32 = 1.0;

    let sparse = build_sparse_index(&device, &kernels, &active, synapse_count);
    assert_eq!(sparse.active_count, synapse_count);

    let dense_result = run_dense_v2_no_delay(
        &device, &kernels, &pre_fired, &pre_indices, &post_indices, &weights,
        &neuron_type, &facilitation, &depression, neuron_count, synapse_count, gain,
    );
    let sparse_result = run_sparse_v2_no_delay(
        &device, &kernels, &sparse, &pre_fired, &pre_indices, &post_indices, &weights,
        &neuron_type, &facilitation, &depression, neuron_count, gain,
    );

    for i in 0..neuron_count {
        assert!(
            (dense_result[i] - sparse_result[i]).abs() < 1e-6,
            "Mismatch at neuron {}: dense={}, sparse={}",
            i, dense_result[i], sparse_result[i]
        );
    }
}

// ──────────────────────────────────────────────────────────────────
// Test 2: v2 no-delay sparse matches dense (50% pruned)
// ──────────────────────────────────────────────────────────────────

#[test]
fn v2_no_delay_sparse_matches_dense_50_percent_pruned() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let neuron_count = 8;
    let synapse_count = 16;

    let pre_data: Vec<u32> = (0..synapse_count).map(|i| (i % neuron_count) as u32).collect();
    let post_data: Vec<u32> = (0..synapse_count).map(|i| ((i + 1) % neuron_count) as u32).collect();
    let weight_data: Vec<f32> = (0..synapse_count).map(|i| 0.1 * (i as f32 + 1.0)).collect();
    let fired_data: Vec<u32> = vec![1, 1, 1, 1, 0, 0, 0, 0]; // first 4 fire
    let neuron_types: Vec<u32> = vec![0; neuron_count]; // all excitatory
    let facil_data: Vec<f32> = vec![0.5; synapse_count];
    let depress_data: Vec<f32> = vec![1.0; synapse_count];
    // 50% pruned: even synapses active, odd pruned
    let active_data: Vec<u32> = (0..synapse_count).map(|i| if i % 2 == 0 { 1 } else { 0 }).collect();
    // Zero weights for pruned synapses (dense behavior)
    let mut dense_weights = weight_data.clone();
    for i in 0..synapse_count {
        if active_data[i] == 0 {
            dense_weights[i] = 0.0;
        }
    }

    let pre_indices = GpuBuffer::from_slice(md, &pre_data);
    let post_indices = GpuBuffer::from_slice(md, &post_data);
    let weights = GpuBuffer::from_slice(md, &weight_data);
    let dense_weight_buf = GpuBuffer::from_slice(md, &dense_weights);
    let pre_fired = GpuBuffer::from_slice(md, &fired_data);
    let neuron_type = GpuBuffer::from_slice(md, &neuron_types);
    let facilitation = GpuBuffer::from_slice(md, &facil_data);
    let depression = GpuBuffer::from_slice(md, &depress_data);
    let active = GpuBuffer::from_slice(md, &active_data);
    let gain: f32 = 1.0;

    let sparse = build_sparse_index(&device, &kernels, &active, synapse_count);
    assert_eq!(sparse.active_count, synapse_count / 2);

    let dense_result = run_dense_v2_no_delay(
        &device, &kernels, &pre_fired, &pre_indices, &post_indices, &dense_weight_buf,
        &neuron_type, &facilitation, &depression, neuron_count, synapse_count, gain,
    );
    let sparse_result = run_sparse_v2_no_delay(
        &device, &kernels, &sparse, &pre_fired, &pre_indices, &post_indices, &weights,
        &neuron_type, &facilitation, &depression, neuron_count, gain,
    );

    for i in 0..neuron_count {
        assert!(
            (dense_result[i] - sparse_result[i]).abs() < 1e-6,
            "Mismatch at neuron {}: dense={}, sparse={}",
            i, dense_result[i], sparse_result[i]
        );
    }
}

// ──────────────────────────────────────────────────────────────────
// Test 3: v2 no-delay sparse with inhibitory neurons
// ──────────────────────────────────────────────────────────────────

#[test]
fn v2_no_delay_sparse_inhibitory_neurons() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let neuron_count = 4;
    let synapse_count = 4;

    // 4 synapses: 0→1, 1→2, 2→3, 3→0
    let pre_data: Vec<u32> = vec![0, 1, 2, 3];
    let post_data: Vec<u32> = vec![1, 2, 3, 0];
    let weight_data: Vec<f32> = vec![1.0; 4];
    let fired_data: Vec<u32> = vec![1, 1, 1, 1]; // all fire
    // Neuron 0, 1 excitatory; neuron 2, 3 inhibitory
    let neuron_types: Vec<u32> = vec![0, 0, 1, 1];
    let facil_data: Vec<f32> = vec![0.5; 4];
    let depress_data: Vec<f32> = vec![1.0; 4];
    let active_data: Vec<u32> = vec![1; 4];

    let pre_indices = GpuBuffer::from_slice(md, &pre_data);
    let post_indices = GpuBuffer::from_slice(md, &post_data);
    let weights = GpuBuffer::from_slice(md, &weight_data);
    let pre_fired = GpuBuffer::from_slice(md, &fired_data);
    let neuron_type = GpuBuffer::from_slice(md, &neuron_types);
    let facilitation = GpuBuffer::from_slice(md, &facil_data);
    let depression = GpuBuffer::from_slice(md, &depress_data);
    let active = GpuBuffer::from_slice(md, &active_data);
    let gain: f32 = 1.0;

    let sparse = build_sparse_index(&device, &kernels, &active, synapse_count);

    let sparse_result = run_sparse_v2_no_delay(
        &device, &kernels, &sparse, &pre_fired, &pre_indices, &post_indices, &weights,
        &neuron_type, &facilitation, &depression, neuron_count, gain,
    );

    // Synapse 0→1: excitatory, w=1.0 * facil=0.5 * depress=1.0 * gain=1.0 * sign=+1 = 0.5
    assert!((sparse_result[1] - 0.5).abs() < 1e-6, "neuron 1: {}", sparse_result[1]);
    // Synapse 1→2: excitatory, same = 0.5
    assert!((sparse_result[2] - 0.5).abs() < 1e-6, "neuron 2: {}", sparse_result[2]);
    // Synapse 2→3: INHIBITORY, w=1.0 * 0.5 * 1.0 * 1.0 * (-1) = -0.5
    assert!((sparse_result[3] - (-0.5)).abs() < 1e-6, "neuron 3: {}", sparse_result[3]);
    // Synapse 3→0: INHIBITORY, same = -0.5
    assert!((sparse_result[0] - (-0.5)).abs() < 1e-6, "neuron 0: {}", sparse_result[0]);

    // Cross-validate with dense
    let dense_result = run_dense_v2_no_delay(
        &device, &kernels, &pre_fired, &pre_indices, &post_indices, &weights,
        &neuron_type, &facilitation, &depression, neuron_count, synapse_count, gain,
    );
    for i in 0..neuron_count {
        assert!(
            (dense_result[i] - sparse_result[i]).abs() < 1e-6,
            "Dense/sparse mismatch at neuron {}: dense={}, sparse={}",
            i, dense_result[i], sparse_result[i]
        );
    }
}

// ──────────────────────────────────────────────────────────────────
// Test 4: v2 no-delay sparse with STP facilitation/depression
// ──────────────────────────────────────────────────────────────────

#[test]
fn v2_no_delay_sparse_stp_modulation() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let neuron_count = 4;
    let synapse_count = 4;

    let pre_data: Vec<u32> = vec![0, 1, 2, 3];
    let post_data: Vec<u32> = vec![1, 2, 3, 0];
    let weight_data: Vec<f32> = vec![1.0; 4];
    let fired_data: Vec<u32> = vec![1, 1, 1, 1];
    let neuron_types: Vec<u32> = vec![0; 4]; // all excitatory
    // Varying STP states
    let facil_data: Vec<f32> = vec![0.2, 0.5, 0.8, 1.0];
    let depress_data: Vec<f32> = vec![1.0, 0.8, 0.5, 0.3];
    let active_data: Vec<u32> = vec![1; 4];

    let pre_indices = GpuBuffer::from_slice(md, &pre_data);
    let post_indices = GpuBuffer::from_slice(md, &post_data);
    let weights = GpuBuffer::from_slice(md, &weight_data);
    let pre_fired = GpuBuffer::from_slice(md, &fired_data);
    let neuron_type = GpuBuffer::from_slice(md, &neuron_types);
    let facilitation = GpuBuffer::from_slice(md, &facil_data);
    let depression = GpuBuffer::from_slice(md, &depress_data);
    let active = GpuBuffer::from_slice(md, &active_data);
    let gain: f32 = 1.0;

    let sparse = build_sparse_index(&device, &kernels, &active, synapse_count);

    let sparse_result = run_sparse_v2_no_delay(
        &device, &kernels, &sparse, &pre_fired, &pre_indices, &post_indices, &weights,
        &neuron_type, &facilitation, &depression, neuron_count, gain,
    );

    // w_eff = weight * facilitation * depression * gain * sign(+1)
    // Synapse 0→1: 1.0 * 0.2 * 1.0 = 0.2
    assert!((sparse_result[1] - 0.2).abs() < 1e-6, "neuron 1: {}", sparse_result[1]);
    // Synapse 1→2: 1.0 * 0.5 * 0.8 = 0.4
    assert!((sparse_result[2] - 0.4).abs() < 1e-6, "neuron 2: {}", sparse_result[2]);
    // Synapse 2→3: 1.0 * 0.8 * 0.5 = 0.4
    assert!((sparse_result[3] - 0.4).abs() < 1e-6, "neuron 3: {}", sparse_result[3]);
    // Synapse 3→0: 1.0 * 1.0 * 0.3 = 0.3
    assert!((sparse_result[0] - 0.3).abs() < 1e-6, "neuron 0: {}", sparse_result[0]);

    // Cross-validate with dense
    let dense_result = run_dense_v2_no_delay(
        &device, &kernels, &pre_fired, &pre_indices, &post_indices, &weights,
        &neuron_type, &facilitation, &depression, neuron_count, synapse_count, gain,
    );
    for i in 0..neuron_count {
        assert!(
            (dense_result[i] - sparse_result[i]).abs() < 1e-6,
            "Dense/sparse mismatch at neuron {}", i
        );
    }
}

// ──────────────────────────────────────────────────────────────────
// Test 5: v2 full sparse matches dense (delays via spike_history)
// ──────────────────────────────────────────────────────────────────

#[test]
fn v2_full_sparse_matches_dense_with_delays() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let neuron_count = 4;
    let synapse_count = 4;
    let history_length: u32 = 4;

    // Connectivity: ring 0→1, 1→2, 2→3, 3→0
    let pre_data: Vec<u32> = vec![0, 1, 2, 3];
    let post_data: Vec<u32> = vec![1, 2, 3, 0];
    let weight_data: Vec<f32> = vec![1.0; 4];
    let neuron_types: Vec<u32> = vec![0; 4]; // all excitatory
    let facil_data: Vec<f32> = vec![0.5; 4];
    let depress_data: Vec<f32> = vec![1.0; 4];
    let active_data: Vec<u32> = vec![1; 4];

    // Delays: synapse 0 has delay=1, synapse 1 has delay=2, etc.
    let delay_data: Vec<u32> = vec![1, 2, 1, 3];

    // Spike history: neuron_idx * history_length + step_idx
    // Current step = 5, so:
    //   delay=1 → look at step (5-1+4)%4 = 0, neuron 0: history[0*4+0]
    //   delay=2 → look at step (5-2+4)%4 = 3, neuron 1: history[1*4+3]
    //   delay=1 → step 0, neuron 2: history[2*4+0]
    //   delay=3 → step (5-3+4)%4 = 2, neuron 3: history[3*4+2]
    let mut spike_data: Vec<u32> = vec![0; neuron_count * history_length as usize];
    // Set up history so we get known firing patterns:
    // Neuron 0 at step 0 (slot 0): fired
    spike_data[0 * 4 + 0] = 1;
    // Neuron 1 at step 3 (slot 3): fired
    spike_data[1 * 4 + 3] = 1;
    // Neuron 2 at step 0 (slot 0): NOT fired
    spike_data[2 * 4 + 0] = 0;
    // Neuron 3 at step 2 (slot 2): fired
    spike_data[3 * 4 + 2] = 1;

    let pre_indices = GpuBuffer::from_slice(md, &pre_data);
    let post_indices = GpuBuffer::from_slice(md, &post_data);
    let weights = GpuBuffer::from_slice(md, &weight_data);
    let neuron_type = GpuBuffer::from_slice(md, &neuron_types);
    let facilitation = GpuBuffer::from_slice(md, &facil_data);
    let depression = GpuBuffer::from_slice(md, &depress_data);
    let spike_history = GpuBuffer::from_slice(md, &spike_data);
    let delay_buffer = GpuBuffer::from_slice(md, &delay_data);
    let active = GpuBuffer::from_slice(md, &active_data);
    let gain: f32 = 1.0;
    let current_step: u32 = 5;

    let sparse = build_sparse_index(&device, &kernels, &active, synapse_count);

    let dense_result = run_dense_v2(
        &device, &kernels, &pre_indices, &post_indices, &weights,
        &neuron_type, &facilitation, &depression, &spike_history, &delay_buffer,
        history_length, current_step, neuron_count, synapse_count, gain,
    );
    let sparse_result = run_sparse_v2(
        &device, &kernels, &sparse, &pre_indices, &post_indices, &weights,
        &neuron_type, &facilitation, &depression, &spike_history, &delay_buffer,
        history_length, current_step, neuron_count, gain,
    );

    for i in 0..neuron_count {
        assert!(
            (dense_result[i] - sparse_result[i]).abs() < 1e-6,
            "Mismatch at neuron {}: dense={}, sparse={}",
            i, dense_result[i], sparse_result[i]
        );
    }

    // Verify expected values:
    // Synapse 0: pre=0, delay=1 → neuron 0 at step 0 → fired → current = 0.5
    assert!((sparse_result[1] - 0.5).abs() < 1e-6, "neuron 1 = {}", sparse_result[1]);
    // Synapse 1: pre=1, delay=2 → neuron 1 at step 3 → fired → current = 0.5
    assert!((sparse_result[2] - 0.5).abs() < 1e-6, "neuron 2 = {}", sparse_result[2]);
    // Synapse 2: pre=2, delay=1 → neuron 2 at step 0 → NOT fired → current = 0.0
    assert!((sparse_result[3]).abs() < 1e-6, "neuron 3 = {}", sparse_result[3]);
    // Synapse 3: pre=3, delay=3 → neuron 3 at step 2 → fired → current = 0.5
    assert!((sparse_result[0] - 0.5).abs() < 1e-6, "neuron 0 = {}", sparse_result[0]);
}

// ──────────────────────────────────────────────────────────────────
// Test 6: v2 full sparse with delays + 50% pruned
// ──────────────────────────────────────────────────────────────────

#[test]
fn v2_full_sparse_with_delays_50_percent_pruned() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let neuron_count = 4;
    let synapse_count = 4;
    let history_length: u32 = 4;

    let pre_data: Vec<u32> = vec![0, 1, 2, 3];
    let post_data: Vec<u32> = vec![1, 2, 3, 0];
    let weight_data: Vec<f32> = vec![1.0; 4];
    let neuron_types: Vec<u32> = vec![0; 4];
    let facil_data: Vec<f32> = vec![0.5; 4];
    let depress_data: Vec<f32> = vec![1.0; 4];
    let delay_data: Vec<u32> = vec![1, 1, 1, 1]; // uniform delay=1

    // All neurons fired at step 0 (delay=1, current_step=1 → look at step 0)
    let mut spike_data: Vec<u32> = vec![0; neuron_count * history_length as usize];
    for n in 0..neuron_count {
        spike_data[n * 4 + 0] = 1; // all fired at step 0
    }

    // Prune synapses 1 and 3 (keep 0 and 2)
    let active_data: Vec<u32> = vec![1, 0, 1, 0];
    let mut dense_weights = weight_data.clone();
    dense_weights[1] = 0.0;
    dense_weights[3] = 0.0;

    let pre_indices = GpuBuffer::from_slice(md, &pre_data);
    let post_indices = GpuBuffer::from_slice(md, &post_data);
    let weights = GpuBuffer::from_slice(md, &weight_data);
    let dense_weight_buf = GpuBuffer::from_slice(md, &dense_weights);
    let neuron_type = GpuBuffer::from_slice(md, &neuron_types);
    let facilitation = GpuBuffer::from_slice(md, &facil_data);
    let depression = GpuBuffer::from_slice(md, &depress_data);
    let spike_history = GpuBuffer::from_slice(md, &spike_data);
    let delay_buffer = GpuBuffer::from_slice(md, &delay_data);
    let active = GpuBuffer::from_slice(md, &active_data);
    let gain: f32 = 1.0;
    let current_step: u32 = 1;

    let sparse = build_sparse_index(&device, &kernels, &active, synapse_count);
    assert_eq!(sparse.active_count, 2);

    let dense_result = run_dense_v2(
        &device, &kernels, &pre_indices, &post_indices, &dense_weight_buf,
        &neuron_type, &facilitation, &depression, &spike_history, &delay_buffer,
        history_length, current_step, neuron_count, synapse_count, gain,
    );
    let sparse_result = run_sparse_v2(
        &device, &kernels, &sparse, &pre_indices, &post_indices, &weights,
        &neuron_type, &facilitation, &depression, &spike_history, &delay_buffer,
        history_length, current_step, neuron_count, gain,
    );

    for i in 0..neuron_count {
        assert!(
            (dense_result[i] - sparse_result[i]).abs() < 1e-6,
            "Mismatch at neuron {}: dense={}, sparse={}",
            i, dense_result[i], sparse_result[i]
        );
    }

    // Synapse 0 (active): pre=0 fired → post=1 gets 0.5
    assert!((sparse_result[1] - 0.5).abs() < 1e-6);
    // Synapse 1 (pruned): no contribution
    assert!(sparse_result[2].abs() < 1e-6);
    // Synapse 2 (active): pre=2 fired → post=3 gets 0.5
    assert!((sparse_result[3] - 0.5).abs() < 1e-6);
    // Synapse 3 (pruned): no contribution
    assert!(sparse_result[0].abs() < 1e-6);
}

// ──────────────────────────────────────────────────────────────────
// Test 7: v2 full sparse with delays + inhibition + STP combined
// ──────────────────────────────────────────────────────────────────

#[test]
fn v2_full_sparse_all_features_combined() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let neuron_count = 4;
    let synapse_count = 4;
    let history_length: u32 = 4;

    let pre_data: Vec<u32> = vec![0, 1, 2, 3];
    let post_data: Vec<u32> = vec![1, 2, 3, 0];
    let weight_data: Vec<f32> = vec![2.0; 4];
    // Neuron 0,1 excitatory, 2,3 inhibitory
    let neuron_types: Vec<u32> = vec![0, 0, 1, 1];
    // Varying STP
    let facil_data: Vec<f32> = vec![0.3, 0.6, 0.9, 0.4];
    let depress_data: Vec<f32> = vec![0.8, 0.5, 1.0, 0.7];
    // Mixed delays
    let delay_data: Vec<u32> = vec![1, 2, 1, 1];

    // Set up spike history: current_step=3
    // delay=1 → step 2, delay=2 → step 1
    let mut spike_data: Vec<u32> = vec![0; neuron_count * history_length as usize];
    // Neuron 0 at step 2: fired
    spike_data[0 * 4 + 2] = 1;
    // Neuron 1 at step 1: fired
    spike_data[1 * 4 + 1] = 1;
    // Neuron 2 at step 2: fired (inhibitory)
    spike_data[2 * 4 + 2] = 1;
    // Neuron 3 at step 2: NOT fired
    spike_data[3 * 4 + 2] = 0;

    let active_data: Vec<u32> = vec![1; 4];

    let pre_indices = GpuBuffer::from_slice(md, &pre_data);
    let post_indices = GpuBuffer::from_slice(md, &post_data);
    let weights = GpuBuffer::from_slice(md, &weight_data);
    let neuron_type = GpuBuffer::from_slice(md, &neuron_types);
    let facilitation = GpuBuffer::from_slice(md, &facil_data);
    let depression = GpuBuffer::from_slice(md, &depress_data);
    let spike_history = GpuBuffer::from_slice(md, &spike_data);
    let delay_buffer = GpuBuffer::from_slice(md, &delay_data);
    let active = GpuBuffer::from_slice(md, &active_data);
    let gain: f32 = 1.0;
    let current_step: u32 = 3;

    let sparse = build_sparse_index(&device, &kernels, &active, synapse_count);

    let dense_result = run_dense_v2(
        &device, &kernels, &pre_indices, &post_indices, &weights,
        &neuron_type, &facilitation, &depression, &spike_history, &delay_buffer,
        history_length, current_step, neuron_count, synapse_count, gain,
    );
    let sparse_result = run_sparse_v2(
        &device, &kernels, &sparse, &pre_indices, &post_indices, &weights,
        &neuron_type, &facilitation, &depression, &spike_history, &delay_buffer,
        history_length, current_step, neuron_count, gain,
    );

    // Cross-validate dense vs sparse
    for i in 0..neuron_count {
        assert!(
            (dense_result[i] - sparse_result[i]).abs() < 1e-6,
            "Dense/sparse mismatch at neuron {}: dense={}, sparse={}",
            i, dense_result[i], sparse_result[i]
        );
    }

    // Verify expected values:
    // Synapse 0: pre=0(exc), delay=1, step 2 → fired, w=2.0*0.3*0.8*1.0*(+1) = 0.48
    assert!((sparse_result[1] - 0.48).abs() < 1e-5, "neuron 1 = {}", sparse_result[1]);
    // Synapse 1: pre=1(exc), delay=2, step 1 → fired, w=2.0*0.6*0.5*1.0*(+1) = 0.6
    assert!((sparse_result[2] - 0.6).abs() < 1e-5, "neuron 2 = {}", sparse_result[2]);
    // Synapse 2: pre=2(inh), delay=1, step 2 → fired, w=2.0*0.9*1.0*1.0*(-1) = -1.8
    assert!((sparse_result[3] - (-1.8)).abs() < 1e-5, "neuron 3 = {}", sparse_result[3]);
    // Synapse 3: pre=3(inh), delay=1, step 2 → NOT fired → 0.0
    assert!(sparse_result[0].abs() < 1e-6, "neuron 0 = {}", sparse_result[0]);
}

// ──────────────────────────────────────────────────────────────────
// Test 8: ContinuousBrain v2 enable + transmit_dispatch integration
// ──────────────────────────────────────────────────────────────────

#[test]
fn continuous_brain_v2_dispatch_integration() {
    use brain_gpu::continuous::{
        ContinuousBrain, ZoneConfig, FlatSynapseConfig, StdpConfig, EligibilityConfig,
    };

    let mut device = GpuDevice::new().expect("GPU device");
    let kernels = KernelRegistry::new(&mut device).expect("kernel registry");

    let zone = ZoneConfig { input_size: 10, network_size: 80, output_size: 10 };
    let syn = FlatSynapseConfig { connections_per_neuron: 10, ..Default::default() };
    let stdp = StdpConfig::default();
    let elig = EligibilityConfig::default();

    let mut brain = ContinuousBrain::new(
        &device, &kernels, &zone, &syn, stdp, elig, 42, None,
    ).unwrap();

    // Enable v2 (80% excitatory)
    brain.enable_v2(&device, &kernels, 0.8).unwrap();
    assert!(brain.v2_enabled);
    assert!(brain.neuron_type.is_some());
    assert!(brain.facilitation.is_some());
    assert!(brain.depression.is_some());

    // Verify neuron types: 80 excitatory, 20 inhibitory
    let types = brain.neuron_type.as_ref().unwrap().read();
    let exc_count = types[..100].iter().filter(|&&t| t == 0).count();
    let inh_count = types[..100].iter().filter(|&&t| t == 1).count();
    assert_eq!(exc_count, 80);
    assert_eq!(inh_count, 20);

    // Transmit dispatch should use v2 no-delay path
    brain.ensure_sparse_valid(&device, &kernels).unwrap();
    brain.transmit_dispatch(&device, &kernels, true).unwrap();

    // Enable delays
    brain.enable_delays(&device, &kernels, 8).unwrap();
    assert!(brain.delays_enabled);
    assert!(brain.spike_history.is_some());
    assert!(brain.delay.is_some());
    assert_eq!(brain.history_length, 8);

    // Transmit dispatch should use v2 full path with delays
    brain.ensure_sparse_valid(&device, &kernels).unwrap();
    brain.transmit_dispatch(&device, &kernels, true).unwrap();

    // Update spike history should work
    brain.update_spike_history(&device, &kernels).unwrap();
}

// ──────────────────────────────────────────────────────────────────
// Test 9: ContinuousBrain v2 sparse vs dense cross-validation
// ──────────────────────────────────────────────────────────────────

#[test]
fn continuous_brain_v2_sparse_vs_dense_cross_validation() {
    use brain_gpu::continuous::{
        ContinuousBrain, ZoneConfig, FlatSynapseConfig, StdpConfig, EligibilityConfig,
    };

    let mut device = GpuDevice::new().expect("GPU device");
    let kernels = KernelRegistry::new(&mut device).expect("kernel registry");

    let zone = ZoneConfig { input_size: 5, network_size: 40, output_size: 5 };
    let syn = FlatSynapseConfig { connections_per_neuron: 8, ..Default::default() };
    let stdp = StdpConfig::default();
    let elig = EligibilityConfig::default();

    // Build two identical brains: one sparse, one dense
    let mut brain_sparse = ContinuousBrain::new(
        &device, &kernels, &zone, &syn, stdp.clone(), elig.clone(), 42, None,
    ).unwrap();
    let mut brain_dense = ContinuousBrain::new(
        &device, &kernels, &zone, &syn, stdp, elig, 42, None,
    ).unwrap();

    // Enable v2 on both
    brain_sparse.enable_v2(&device, &kernels, 0.8).unwrap();
    brain_dense.enable_v2(&device, &kernels, 0.8).unwrap();

    // Inject current to input neurons to make some fire
    let n = brain_sparse.neuron_count;
    {
        let slice = brain_sparse.i_ext.as_mut_slice();
        for i in 0..5 {
            slice[i] = 250.0; // critical firing current
        }
    }
    {
        let slice = brain_dense.i_ext.as_mut_slice();
        for i in 0..5 {
            slice[i] = 250.0;
        }
    }

    // Tick neurons on both to get some firing
    brain_sparse.tick_neurons(&device, &kernels).unwrap();
    brain_dense.tick_neurons(&device, &kernels).unwrap();

    // Reset currents
    brain_sparse.reset_currents(&device, &kernels).unwrap();
    brain_dense.reset_currents(&device, &kernels).unwrap();

    // Transmit: sparse path vs dense path
    brain_sparse.ensure_sparse_valid(&device, &kernels).unwrap();
    brain_sparse.transmit_dispatch(&device, &kernels, true).unwrap();
    brain_dense.transmit_dispatch(&device, &kernels, false).unwrap();

    // Compare currents
    let sparse_currents = brain_sparse.i_ext.read();
    let dense_currents = brain_dense.i_ext.read();
    for i in 0..n {
        assert!(
            (sparse_currents[i] - dense_currents[i]).abs() < 1e-5,
            "Mismatch at neuron {}: sparse={}, dense={}",
            i, sparse_currents[i], dense_currents[i]
        );
    }
}
