//! Session I Tests: Measurement — Differentials + Validation
//!
//! Tests C_diff (measure_char_differential), D_diff (measure_disambiguation),
//! CPU cross-validation (cpu_char_differential, cross_validate), and test phase
//! protocol enforcement (zero traces, no reward).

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

// ── C_diff: ~0 for untrained network ────────────────────────────

#[test]
fn cdiff_near_zero_for_uniform_traces() {
    let (device, kernels) = setup();
    let encoder = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Contiguous, SEED);
    let mut state = MeasurementState::from_encoder(&device, &encoder);

    // Uniform traces: all neurons have the same value → C_diff ≈ 0
    let traces = GpuBuffer::from_slice(device.metal_device(), &vec![0.5f32; IO_SIZE]);

    let cdiff = state
        .measure_char_differential(&device, &kernels, &traces, 't')
        .unwrap();

    assert!(
        cdiff.abs() < 0.05,
        "C_diff should be ~0 for uniform traces (untrained), got {cdiff}"
    );
}

#[test]
fn cdiff_near_zero_for_zero_traces() {
    let (device, kernels) = setup();
    let encoder = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Contiguous, SEED);
    let mut state = MeasurementState::from_encoder(&device, &encoder);

    // Zero traces: everything is 0 → C_diff = 0
    let traces = GpuBuffer::zeros(device.metal_device(), IO_SIZE);

    let cdiff = state
        .measure_char_differential(&device, &kernels, &traces, 'e')
        .unwrap();

    assert!(
        cdiff.abs() < 0.001,
        "C_diff should be 0 for zero traces, got {cdiff}"
    );
}

// ── C_diff: correct vs ALL others ───────────────────────────────

#[test]
fn cdiff_positive_when_target_dominant() {
    let (device, kernels) = setup();
    let encoder = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Contiguous, SEED);
    let mut state = MeasurementState::from_encoder(&device, &encoder);

    // Target 'h' neurons high, everything else low
    let target_indices = encoder.get_base('h').unwrap().clone();
    let mut trace_data = vec![0.1f32; IO_SIZE];
    for &idx in &target_indices {
        trace_data[idx as usize] = 0.9;
    }
    let traces = GpuBuffer::from_slice(device.metal_device(), &trace_data);

    let cdiff = state
        .measure_char_differential(&device, &kernels, &traces, 'h')
        .unwrap();

    assert!(
        cdiff > 0.0,
        "C_diff should be positive when target is dominant, got {cdiff}"
    );
}

#[test]
fn cdiff_negative_when_target_suppressed() {
    let (device, kernels) = setup();
    let encoder = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Contiguous, SEED);
    let mut state = MeasurementState::from_encoder(&device, &encoder);

    // Target 'h' neurons low, everything else high
    let target_indices = encoder.get_base('h').unwrap().clone();
    let mut trace_data = vec![0.9f32; IO_SIZE];
    for &idx in &target_indices {
        trace_data[idx as usize] = 0.05;
    }
    let traces = GpuBuffer::from_slice(device.metal_device(), &trace_data);

    let cdiff = state
        .measure_char_differential(&device, &kernels, &traces, 'h')
        .unwrap();

    assert!(
        cdiff < 0.0,
        "C_diff should be negative when target is suppressed, got {cdiff}"
    );
}

// ── D_diff: disambiguation ──────────────────────────────────────

#[test]
fn ddiff_positive_when_expected_stronger() {
    let (device, kernels) = setup();
    let encoder = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Contiguous, SEED);
    let mut state = MeasurementState::from_encoder(&device, &encoder);

    // After "th": expected 'e' stronger than alternative 'a'
    let e_indices = encoder.get_base('e').unwrap().clone();
    let a_indices = encoder.get_base('a').unwrap().clone();
    let mut trace_data = vec![0.0f32; IO_SIZE];
    for &idx in &e_indices {
        trace_data[idx as usize] = 0.8;
    }
    for &idx in &a_indices {
        trace_data[idx as usize] = 0.2;
    }
    let traces = GpuBuffer::from_slice(device.metal_device(), &trace_data);

    let ddiff = state
        .measure_disambiguation(&device, &kernels, &traces, 'e', 'a')
        .unwrap();

    assert!(
        ddiff > 0.0,
        "D_diff should be positive when expected 'e' > alternative 'a', got {ddiff}"
    );
}

#[test]
fn ddiff_flips_sign_when_reversed() {
    let (device, kernels) = setup();
    let encoder = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Contiguous, SEED);
    let mut state = MeasurementState::from_encoder(&device, &encoder);

    // Same trace pattern but flip expected/alternative
    let e_indices = encoder.get_base('e').unwrap().clone();
    let a_indices = encoder.get_base('a').unwrap().clone();
    let mut trace_data = vec![0.0f32; IO_SIZE];
    for &idx in &e_indices {
        trace_data[idx as usize] = 0.8;
    }
    for &idx in &a_indices {
        trace_data[idx as usize] = 0.2;
    }
    let traces = GpuBuffer::from_slice(device.metal_device(), &trace_data);

    let ddiff_forward = state
        .measure_disambiguation(&device, &kernels, &traces, 'e', 'a')
        .unwrap();
    let ddiff_reverse = state
        .measure_disambiguation(&device, &kernels, &traces, 'a', 'e')
        .unwrap();

    // Should flip sign
    assert!(
        ddiff_forward > 0.0 && ddiff_reverse < 0.0,
        "D_diff should flip sign: forward={ddiff_forward}, reverse={ddiff_reverse}"
    );
}

// ── Cross-validation: GPU vs CPU sign agreement ─────────────────

#[test]
fn cross_validate_agrees_for_dominant_target() {
    let (device, kernels) = setup();
    let encoder = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Contiguous, SEED);
    let mut state = MeasurementState::from_encoder(&device, &encoder);

    let target_indices = encoder.get_base('c').unwrap().clone();
    let mut trace_data = vec![0.1f32; IO_SIZE];
    for &idx in &target_indices {
        trace_data[idx as usize] = 0.9;
    }
    let traces = GpuBuffer::from_slice(device.metal_device(), &trace_data);

    let agrees = state
        .cross_validate(&device, &kernels, &traces, 'c')
        .unwrap();

    assert!(agrees, "GPU and CPU should agree in sign for dominant target");
}

#[test]
fn cross_validate_agrees_for_suppressed_target() {
    let (device, kernels) = setup();
    let encoder = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Contiguous, SEED);
    let mut state = MeasurementState::from_encoder(&device, &encoder);

    let target_indices = encoder.get_base('c').unwrap().clone();
    let mut trace_data = vec![0.9f32; IO_SIZE];
    for &idx in &target_indices {
        trace_data[idx as usize] = 0.05;
    }
    let traces = GpuBuffer::from_slice(device.metal_device(), &trace_data);

    let agrees = state
        .cross_validate(&device, &kernels, &traces, 'c')
        .unwrap();

    assert!(
        agrees,
        "GPU and CPU should agree in sign for suppressed target"
    );
}

// ── Test phase protocol: traces zeroed ──────────────────────────

#[test]
fn zero_traces_clears_all_values() {
    let (device, _kernels) = setup();

    // Create traces with non-zero values
    let trace_data = vec![0.7f32; IO_SIZE];
    let traces = GpuBuffer::from_slice(device.metal_device(), &trace_data);

    // Verify non-zero
    assert!(traces.as_slice().iter().any(|&v| v > 0.0), "precondition: traces non-zero");

    // Zero them
    MeasurementState::zero_traces(&traces);

    // Verify all zero
    for (i, &v) in traces.as_slice().iter().enumerate() {
        assert!(
            v.abs() < 1e-10,
            "trace[{i}] should be zero after zero_traces, got {v}"
        );
    }
}

// ── Test phase protocol: no reward ──────────────────────────────

#[test]
fn measurement_does_not_modify_traces() {
    let (device, kernels) = setup();
    let encoder = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Contiguous, SEED);
    let mut state = MeasurementState::from_encoder(&device, &encoder);

    let trace_data = vec![0.3f32; IO_SIZE];
    let traces = GpuBuffer::from_slice(device.metal_device(), &trace_data);

    // Snapshot before measurement
    let before: Vec<f32> = traces.read();

    // Run measurement
    let _cdiff = state
        .measure_char_differential(&device, &kernels, &traces, 't')
        .unwrap();

    // Verify traces untouched (measurement is read-only)
    let after: Vec<f32> = traces.read();
    assert_eq!(
        before, after,
        "Measurement should not modify the trace buffer"
    );
}
