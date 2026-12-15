//! Session A Tests: Sparse GPU Primitives
//!
//! Tests for scatter_add, gather, prefix_sum, compact, reduce_sum, count_nonzero.

use brain_gpu::{
    GpuBuffer, GpuDevice, KernelRegistry,
    gpu_scatter_add, gpu_gather_f32, gpu_gather_u32,
    gpu_prefix_sum_exclusive, gpu_compact, gpu_count_nonzero, gpu_reduce_sum,
};

fn setup() -> (GpuDevice, KernelRegistry) {
    let mut device = GpuDevice::new().expect("GPU device");
    let kernels = KernelRegistry::new(&mut device).expect("kernel registry");
    (device, kernels)
}

// ────────────────────────────────────────────────────────────────
// scatter_add tests
// ────────────────────────────────────────────────────────────────

#[test]
fn scatter_add_basic() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    // target: 5 elements, all zero
    let target = GpuBuffer::<f32>::zeros(md, 5);
    // scatter: indices [0, 2, 4], values [1.0, 2.0, 3.0]
    let indices = GpuBuffer::<u32>::from_slice(md, &[0, 2, 4]);
    let values = GpuBuffer::<f32>::from_slice(md, &[1.0, 2.0, 3.0]);

    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    let pipeline = kernels.get("sparse_scatter_add_f32").unwrap();
    gpu_scatter_add(enc, pipeline, &target, &indices, &values, 3);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    let result = target.read();
    assert_eq!(result, vec![1.0, 0.0, 2.0, 0.0, 3.0]);
}

#[test]
fn scatter_add_overlapping_indices() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let target = GpuBuffer::<f32>::zeros(md, 3);
    // Multiple adds to same index
    let indices = GpuBuffer::<u32>::from_slice(md, &[0, 0, 1, 1, 2]);
    let values = GpuBuffer::<f32>::from_slice(md, &[1.0, 2.0, 3.0, 4.0, 5.0]);

    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    let pipeline = kernels.get("sparse_scatter_add_f32").unwrap();
    gpu_scatter_add(enc, pipeline, &target, &indices, &values, 5);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    let result = target.read();
    assert!((result[0] - 3.0).abs() < 1e-6); // 1.0 + 2.0
    assert!((result[1] - 7.0).abs() < 1e-6); // 3.0 + 4.0
    assert!((result[2] - 5.0).abs() < 1e-6);
}

#[test]
fn scatter_add_large() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let n = 10_000;
    let target = GpuBuffer::<f32>::zeros(md, n);
    // Every thread writes 1.0 to its own index
    let indices: Vec<u32> = (0..n as u32).collect();
    let values: Vec<f32> = vec![1.0; n];
    let idx_buf = GpuBuffer::<u32>::from_slice(md, &indices);
    let val_buf = GpuBuffer::<f32>::from_slice(md, &values);

    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    let pipeline = kernels.get("sparse_scatter_add_f32").unwrap();
    gpu_scatter_add(enc, pipeline, &target, &idx_buf, &val_buf, n);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    let result = target.read();
    for (i, &v) in result.iter().enumerate() {
        assert!((v - 1.0).abs() < 1e-6, "index {} was {}", i, v);
    }
}

// ────────────────────────────────────────────────────────────────
// gather tests
// ────────────────────────────────────────────────────────────────

#[test]
fn gather_f32_basic() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let source = GpuBuffer::<f32>::from_slice(md, &[10.0, 20.0, 30.0, 40.0, 50.0]);
    let indices = GpuBuffer::<u32>::from_slice(md, &[4, 2, 0]);
    let result = GpuBuffer::<f32>::zeros(md, 3);

    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    let pipeline = kernels.get("sparse_gather_f32").unwrap();
    gpu_gather_f32(enc, pipeline, &source, &indices, &result, 3);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    let data = result.read();
    assert_eq!(data, vec![50.0, 30.0, 10.0]);
}

#[test]
fn gather_u32_basic() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let source = GpuBuffer::<u32>::from_slice(md, &[100, 200, 300, 400]);
    let indices = GpuBuffer::<u32>::from_slice(md, &[3, 1, 0, 2]);
    let result = GpuBuffer::<u32>::zeros(md, 4);

    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    let pipeline = kernels.get("sparse_gather_u32").unwrap();
    gpu_gather_u32(enc, pipeline, &source, &indices, &result, 4);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    let data = result.read();
    assert_eq!(data, vec![400, 200, 100, 300]);
}

#[test]
fn gather_f32_large() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let n = 5_000;
    let source_data: Vec<f32> = (0..n).map(|i| i as f32 * 0.1).collect();
    let source = GpuBuffer::<f32>::from_slice(md, &source_data);
    // Reverse indices
    let idx_data: Vec<u32> = (0..n as u32).rev().collect();
    let indices = GpuBuffer::<u32>::from_slice(md, &idx_data);
    let result = GpuBuffer::<f32>::zeros(md, n);

    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    let pipeline = kernels.get("sparse_gather_f32").unwrap();
    gpu_gather_f32(enc, pipeline, &source, &indices, &result, n);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    let data = result.read();
    for i in 0..n {
        let expected = (n - 1 - i) as f32 * 0.1;
        assert!(
            (data[i] - expected).abs() < 1e-4,
            "index {} got {} expected {}",
            i, data[i], expected,
        );
    }
}

// ────────────────────────────────────────────────────────────────
// prefix_sum tests
// ────────────────────────────────────────────────────────────────

#[test]
fn prefix_sum_small() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let input = GpuBuffer::<u32>::from_slice(md, &[1, 0, 1, 1, 0, 1]);
    let output = GpuBuffer::<u32>::zeros(md, 6);

    gpu_prefix_sum_exclusive(&device, &kernels, &input, &output, 6).unwrap();

    let data = output.read();
    // exclusive prefix sum: [0, 1, 1, 2, 3, 3]
    assert_eq!(data, vec![0, 1, 1, 2, 3, 3]);
}

#[test]
fn prefix_sum_exact_threadgroup() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    // Exactly 1024 elements (single-pass boundary)
    let n = 1024;
    let input_data: Vec<u32> = vec![1; n];
    let input = GpuBuffer::<u32>::from_slice(md, &input_data);
    let output = GpuBuffer::<u32>::zeros(md, n);

    gpu_prefix_sum_exclusive(&device, &kernels, &input, &output, n).unwrap();

    let data = output.read();
    for i in 0..n {
        assert_eq!(data[i], i as u32, "prefix_sum[{}] = {} expected {}", i, data[i], i);
    }
}

#[test]
fn prefix_sum_large_two_pass() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    // 4096 elements — requires two-pass
    let n = 4096;
    let input_data: Vec<u32> = vec![1; n];
    let input = GpuBuffer::<u32>::from_slice(md, &input_data);
    let output = GpuBuffer::<u32>::zeros(md, n);

    gpu_prefix_sum_exclusive(&device, &kernels, &input, &output, n).unwrap();

    let data = output.read();
    for i in 0..n {
        assert_eq!(data[i], i as u32, "prefix_sum[{}] = {} expected {}", i, data[i], i);
    }
}

// ────────────────────────────────────────────────────────────────
// compact tests
// ────────────────────────────────────────────────────────────────

#[test]
fn compact_known_pattern() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    // active: [1, 0, 1, 0, 0, 1, 1, 0]
    let active = GpuBuffer::<u32>::from_slice(md, &[1, 0, 1, 0, 0, 1, 1, 0]);
    let prefix = GpuBuffer::<u32>::zeros(md, 8);
    let output = GpuBuffer::<u32>::zeros(md, 8);

    let count = gpu_compact(&device, &kernels, &active, &prefix, &output, 8).unwrap();

    assert_eq!(count, 4);
    let data = output.read();
    assert_eq!(&data[..4], &[0, 2, 5, 6]);
}

#[test]
fn compact_all_active() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let n = 100;
    let active = GpuBuffer::<u32>::filled(md, n, 1);
    let prefix = GpuBuffer::<u32>::zeros(md, n);
    let output = GpuBuffer::<u32>::zeros(md, n);

    let count = gpu_compact(&device, &kernels, &active, &prefix, &output, n).unwrap();

    assert_eq!(count, n);
    let data = output.read();
    for i in 0..n {
        assert_eq!(data[i], i as u32);
    }
}

#[test]
fn compact_none_active() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let n = 50;
    let active = GpuBuffer::<u32>::zeros(md, n);
    let prefix = GpuBuffer::<u32>::zeros(md, n);
    let output = GpuBuffer::<u32>::zeros(md, n);

    let count = gpu_compact(&device, &kernels, &active, &prefix, &output, n).unwrap();

    assert_eq!(count, 0);
}

// ────────────────────────────────────────────────────────────────
// count_nonzero tests
// ────────────────────────────────────────────────────────────────

#[test]
fn count_nonzero_basic() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let input = GpuBuffer::<u32>::from_slice(md, &[1, 0, 5, 0, 0, 3, 1, 0, 2, 0]);
    let scratch = GpuBuffer::<u32>::zeros(md, 1);

    let count = gpu_count_nonzero(&device, &kernels, &input, &scratch, 10).unwrap();
    assert_eq!(count, 5);
}

#[test]
fn count_nonzero_all_zero() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let input = GpuBuffer::<u32>::zeros(md, 100);
    let scratch = GpuBuffer::<u32>::zeros(md, 1);

    let count = gpu_count_nonzero(&device, &kernels, &input, &scratch, 100).unwrap();
    assert_eq!(count, 0);
}

#[test]
fn count_nonzero_large() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    // 10K elements, alternating 0/1
    let n = 10_000;
    let data: Vec<u32> = (0..n as u32).map(|i| i % 2).collect();
    let input = GpuBuffer::<u32>::from_slice(md, &data);
    let scratch = GpuBuffer::<u32>::zeros(md, 256);

    let count = gpu_count_nonzero(&device, &kernels, &input, &scratch, n).unwrap();
    assert_eq!(count, 5000);
}

// ────────────────────────────────────────────────────────────────
// reduce_sum tests
// ────────────────────────────────────────────────────────────────

#[test]
fn reduce_sum_basic() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let input = GpuBuffer::<f32>::from_slice(md, &[1.0, 2.0, 3.0, 4.0, 5.0]);
    let scratch = GpuBuffer::<f32>::zeros(md, 1);

    let sum = gpu_reduce_sum(&device, &kernels, &input, &scratch, 5).unwrap();
    assert!((sum - 15.0).abs() < 1e-4);
}

#[test]
fn reduce_sum_large() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    // 10K elements all = 1.0
    let n = 10_000;
    let input = GpuBuffer::<f32>::filled(md, n, 1.0);
    let scratch = GpuBuffer::<f32>::zeros(md, 256);

    let sum = gpu_reduce_sum(&device, &kernels, &input, &scratch, n).unwrap();
    assert!((sum - n as f32).abs() < 1.0, "sum = {} expected {}", sum, n);
}

// ────────────────────────────────────────────────────────────────
// round-trip tests (scatter then gather)
// ────────────────────────────────────────────────────────────────

#[test]
fn scatter_then_gather_roundtrip() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    // Scatter values to sparse positions, then gather them back
    let n = 100;
    let target = GpuBuffer::<f32>::zeros(md, n);
    let scatter_indices = GpuBuffer::<u32>::from_slice(md, &[10, 20, 30, 40, 50]);
    let scatter_values = GpuBuffer::<f32>::from_slice(md, &[1.0, 2.0, 3.0, 4.0, 5.0]);

    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    let scatter_p = kernels.get("sparse_scatter_add_f32").unwrap();
    gpu_scatter_add(enc, scatter_p, &target, &scatter_indices, &scatter_values, 5);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    // Now gather those same positions
    let gather_result = GpuBuffer::<f32>::zeros(md, 5);
    let cb2 = device.new_command_buffer();
    let enc2 = cb2.new_compute_command_encoder();
    let gather_p = kernels.get("sparse_gather_f32").unwrap();
    gpu_gather_f32(enc2, gather_p, &target, &scatter_indices, &gather_result, 5);
    enc2.end_encoding();
    cb2.commit();
    cb2.wait_until_completed();

    let data = gather_result.read();
    assert_eq!(data, vec![1.0, 2.0, 3.0, 4.0, 5.0]);
}

#[test]
fn compact_then_gather_roundtrip() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    // Create active mask, compact to get indices, then use them to gather weights
    let active = GpuBuffer::<u32>::from_slice(md, &[1, 0, 0, 1, 1, 0, 0, 1, 0, 1]);
    let weights = GpuBuffer::<f32>::from_slice(
        md,
        &[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    );
    let prefix = GpuBuffer::<u32>::zeros(md, 10);
    let indices = GpuBuffer::<u32>::zeros(md, 10);

    let count = gpu_compact(&device, &kernels, &active, &prefix, &indices, 10).unwrap();
    assert_eq!(count, 5);

    // Gather active weights
    let result = GpuBuffer::<f32>::zeros(md, count);
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    let gather_p = kernels.get("sparse_gather_f32").unwrap();
    gpu_gather_f32(enc, gather_p, &weights, &indices, &result, count);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    let data = result.read();
    assert_eq!(data, vec![0.1, 0.4, 0.5, 0.8, 1.0]);
}

#[test]
fn compact_matches_cpu_across_scan_levels() {
    let (device, kernels) = setup();
    let md = device.metal_device();
    let tile = kernels.get("sparse_prefix_sum_exclusive").unwrap()
        .max_total_threads_per_threadgroup().min(1024) as usize;
    let boundary = tile * tile;
    let n = 14_000_000;
    let mask = GpuBuffer::filled(md, n, 1u32);
    let prefix = GpuBuffer::new(md, n);
    let output = GpuBuffer::new(md, n);

    for size in [boundary - 1, boundary, boundary + 1, n] {
        let count = gpu_compact(&device, &kernels, &mask, &prefix, &output, size).unwrap();
        assert_eq!(count, size);
        assert!(output.as_slice()[..count].iter().copied().eq(0..size as u32));
    }

    // Scattered holes and an entirely empty tile of tiles in the middle.
    for (i, x) in mask.as_mut_slice().iter_mut().enumerate() {
        *x = u32::from(i % 7 < 3 && !(boundary..2 * boundary).contains(&i));
    }
    let count = gpu_compact(&device, &kernels, &mask, &prefix, &output, n).unwrap();
    let expected = mask.as_slice().iter().enumerate()
        .filter_map(|(i, &x)| (x != 0).then_some(i as u32));
    assert!(output.as_slice()[..count].iter().copied().eq(expected));
}
