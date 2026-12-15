//! Session H Tests: Measurement — GPU Kernels + State
//!
//! Tests MeasurementState construction from TokenEncoder, prepare_target buffer
//! setup, and all four measurement GPU kernel dispatches: find_max_trace,
//! sum_target_traces, sum_other_traces, and compute_differential_score.

use brain_core::TokenEncoding;
use brain_gpu::{GpuBuffer, GpuDevice, KernelRegistry, MeasurementState, TokenEncoder};
const TEST_TEXT: &str = "the cat";
const IO_SIZE: usize = 200;
const SEED: u64 = 42;

fn setup() -> (GpuDevice, KernelRegistry) {
    let mut device = GpuDevice::new().expect("GPU device");
    let kernels = KernelRegistry::new(&mut device).expect("kernel registry");
    (device, kernels)
}

// ── MeasurementState::from_encoder ──────────────────────────────

#[test]
fn from_encoder_maps_all_vocab_chars() {
    let (device, _kernels) = setup();
    let encoder = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Contiguous, SEED);
    let state = MeasurementState::from_encoder(&device, &encoder);

    // Should have an entry for every character in the vocabulary
    let vocab = encoder.vocabulary();
    assert_eq!(state.vocabulary().len(), vocab.len());
    for &ch in &vocab {
        assert!(
            state.get_indices(ch).is_some(),
            "missing indices for '{ch}'"
        );
    }
}

#[test]
fn from_encoder_indices_match_encoder_base() {
    let (device, _kernels) = setup();
    let encoder = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Contiguous, SEED);
    let state = MeasurementState::from_encoder(&device, &encoder);

    // Each char's indices should exactly match the encoder's base pattern
    for &ch in &encoder.vocabulary() {
        let encoder_base = encoder.get_base(ch).unwrap();
        let state_indices = state.get_indices(ch).unwrap();
        assert_eq!(
            encoder_base, state_indices,
            "indices mismatch for '{ch}'"
        );
    }
}

// ── prepare_target ──────────────────────────────────────────────

#[test]
fn prepare_target_returns_true_for_known_char() {
    let (device, _kernels) = setup();
    let encoder = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Contiguous, SEED);
    let mut state = MeasurementState::from_encoder(&device, &encoder);

    assert!(state.prepare_target('t'), "prepare_target should succeed for known char");
}

#[test]
fn prepare_target_returns_false_for_unknown_char() {
    let (device, _kernels) = setup();
    let encoder = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Contiguous, SEED);
    let mut state = MeasurementState::from_encoder(&device, &encoder);

    assert!(!state.prepare_target('z'), "prepare_target should fail for unknown char");
}

// ── find_max_trace ──────────────────────────────────────────────

#[test]
fn find_max_trace_finds_correct_maximum() {
    let (device, kernels) = setup();
    let encoder = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Contiguous, SEED);
    let state = MeasurementState::from_encoder(&device, &encoder);

    // Create traces with known maximum
    let mut trace_data = vec![0.1f32; IO_SIZE];
    trace_data[42] = 0.9;
    trace_data[100] = 0.5;
    let traces = GpuBuffer::from_slice(device.metal_device(), &trace_data);

    let max_val = state.gpu_find_max_trace(&device, &kernels, &traces).unwrap();

    // Fixed-point conversion has ~1e-6 precision
    assert!(
        (max_val - 0.9).abs() < 0.001,
        "expected max ~0.9, got {max_val}"
    );
}

#[test]
fn find_max_trace_handles_all_zeros() {
    let (device, kernels) = setup();
    let encoder = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Contiguous, SEED);
    let state = MeasurementState::from_encoder(&device, &encoder);

    let traces = GpuBuffer::zeros(device.metal_device(), IO_SIZE);

    let max_val = state.gpu_find_max_trace(&device, &kernels, &traces).unwrap();

    assert!(
        max_val.abs() < 0.001,
        "expected max ~0.0 for zero traces, got {max_val}"
    );
}

// ── sum_target_traces ───────────────────────────────────────────

#[test]
fn sum_target_traces_sums_correct_neurons() {
    let (device, kernels) = setup();
    let encoder = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Contiguous, SEED);
    let mut state = MeasurementState::from_encoder(&device, &encoder);

    // Set target char 't' neurons to 0.8, everything else to 0.1
    let target_indices = encoder.get_base('t').unwrap().clone();
    let mut trace_data = vec![0.1f32; IO_SIZE];
    for &idx in &target_indices {
        trace_data[idx as usize] = 0.8;
    }
    let traces = GpuBuffer::from_slice(device.metal_device(), &trace_data);

    state.prepare_target('t');
    state.gpu_find_max_trace(&device, &kernels, &traces).unwrap();
    let (sum, count) = state.gpu_sum_target_traces(&device, &kernels, &traces).unwrap();

    // Count should equal neurons_per_token
    assert_eq!(count as usize, encoder.neurons_per_token());

    // Sum should be neurons_per_token * normalized(0.8)
    // max = 0.8, so normalized = 0.8/0.8 = 1.0, sum = npt * 1.0
    let npt = encoder.neurons_per_token() as f32;
    assert!(
        (sum - npt).abs() < 0.1,
        "expected target sum ~{npt}, got {sum}"
    );
}

#[test]
fn sum_target_traces_zero_for_inactive_neurons() {
    let (device, kernels) = setup();
    let encoder = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Contiguous, SEED);
    let mut state = MeasurementState::from_encoder(&device, &encoder);

    // Traces are zero at target neurons, high elsewhere
    let target_indices = encoder.get_base('t').unwrap().clone();

    let mut trace_data = vec![0.5f32; IO_SIZE];
    for &idx in &target_indices {
        trace_data[idx as usize] = 0.0;
    }
    let traces = GpuBuffer::from_slice(device.metal_device(), &trace_data);

    state.prepare_target('t');
    state.gpu_find_max_trace(&device, &kernels, &traces).unwrap();
    let (sum, count) = state.gpu_sum_target_traces(&device, &kernels, &traces).unwrap();

    assert_eq!(count as usize, encoder.neurons_per_token());
    assert!(
        sum.abs() < 0.01,
        "expected target sum ~0.0 for inactive neurons, got {sum}"
    );
}

// ── sum_other_traces ────────────────────────────────────────────

#[test]
fn sum_other_traces_excludes_target() {
    let (device, kernels) = setup();
    let encoder = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Contiguous, SEED);
    let mut state = MeasurementState::from_encoder(&device, &encoder);

    // Only target neurons have high traces, everything else is zero
    let target_indices = encoder.get_base('t').unwrap().clone();

    let mut trace_data = vec![0.0f32; IO_SIZE];
    for &idx in &target_indices {
        trace_data[idx as usize] = 1.0;
    }
    let traces = GpuBuffer::from_slice(device.metal_device(), &trace_data);

    state.prepare_target('t');
    state.gpu_find_max_trace(&device, &kernels, &traces).unwrap();
    let (sum, count) = state.gpu_sum_other_traces(&device, &kernels, &traces).unwrap();

    // Other neurons are all zero, so sum should be ~0
    assert!(
        sum.abs() < 0.01,
        "expected other sum ~0.0, got {sum}"
    );
    // Count should be IO_SIZE - neurons_per_token (non-target neurons)
    let expected_count = IO_SIZE - encoder.neurons_per_token();
    assert_eq!(
        count as usize, expected_count,
        "expected {expected_count} non-target neurons, got {count}"
    );
}

#[test]
fn sum_other_traces_sums_non_target_neurons() {
    let (device, kernels) = setup();
    let encoder = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Contiguous, SEED);
    let mut state = MeasurementState::from_encoder(&device, &encoder);

    // All neurons at uniform value
    let trace_data = vec![0.5f32; IO_SIZE];
    let traces = GpuBuffer::from_slice(device.metal_device(), &trace_data);

    state.prepare_target('t');
    state.gpu_find_max_trace(&device, &kernels, &traces).unwrap();
    let (sum, count) = state.gpu_sum_other_traces(&device, &kernels, &traces).unwrap();

    // All non-target neurons have 0.5, max=0.5, normalized=1.0
    // sum should be ~(IO_SIZE - npt) * 1.0
    let expected_count = IO_SIZE - encoder.neurons_per_token();
    assert_eq!(count as usize, expected_count);
    assert!(
        (sum - expected_count as f32).abs() < 1.0,
        "expected other sum ~{expected_count}, got {sum}"
    );
}

// ── compute_differential_score ──────────────────────────────────

#[test]
fn differential_score_positive_when_target_stronger() {
    let (device, kernels) = setup();
    let encoder = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Contiguous, SEED);
    let mut state = MeasurementState::from_encoder(&device, &encoder);

    // Target 't' neurons = 1.0, everything else = 0.1
    let target_indices = encoder.get_base('t').unwrap().clone();

    let mut trace_data = vec![0.1f32; IO_SIZE];
    for &idx in &target_indices {
        trace_data[idx as usize] = 1.0;
    }
    let traces = GpuBuffer::from_slice(device.metal_device(), &trace_data);

    state.prepare_target('t');
    let score = state.gpu_compute_differential_score(&device, &kernels, &traces).unwrap();

    assert!(
        score > 0.0,
        "differential should be positive when target is stronger, got {score}"
    );
}

#[test]
fn differential_score_negative_when_target_weaker() {
    let (device, kernels) = setup();
    let encoder = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Contiguous, SEED);
    let mut state = MeasurementState::from_encoder(&device, &encoder);

    // Target 't' neurons = 0.01, everything else = 1.0
    let target_indices = encoder.get_base('t').unwrap().clone();

    let mut trace_data = vec![1.0f32; IO_SIZE];
    for &idx in &target_indices {
        trace_data[idx as usize] = 0.01;
    }
    let traces = GpuBuffer::from_slice(device.metal_device(), &trace_data);

    state.prepare_target('t');
    let score = state.gpu_compute_differential_score(&device, &kernels, &traces).unwrap();

    assert!(
        score < 0.0,
        "differential should be negative when target is weaker, got {score}"
    );
}

// ── anticipation_score (4-step pipeline) ────────────────────────

#[test]
fn anticipation_score_agrees_with_differential() {
    let (device, kernels) = setup();
    let encoder = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Contiguous, SEED);
    let mut state = MeasurementState::from_encoder(&device, &encoder);

    // Target 't' neurons = 0.8, everything else = 0.2
    let target_indices = encoder.get_base('t').unwrap().clone();

    let mut trace_data = vec![0.2f32; IO_SIZE];
    for &idx in &target_indices {
        trace_data[idx as usize] = 0.8;
    }
    let traces = GpuBuffer::from_slice(device.metal_device(), &trace_data);

    state.prepare_target('t');

    // 4-step pipeline
    let antic_score = state.gpu_anticipation_score(&device, &kernels, &traces).unwrap();

    // Single-dispatch differential
    let diff_score = state.gpu_compute_differential_score(&device, &kernels, &traces).unwrap();

    // Both should be positive and agree in sign
    assert!(
        antic_score > 0.0,
        "anticipation score should be positive, got {antic_score}"
    );
    assert!(
        diff_score > 0.0,
        "differential score should be positive, got {diff_score}"
    );
    // Both measure same thing — they should agree in sign
    assert_eq!(
        antic_score > 0.0,
        diff_score > 0.0,
        "anticipation ({antic_score}) and differential ({diff_score}) should agree in sign"
    );
}
