//! Session B Tests: SparseSynapseIndex + Compact/Rebuild
//!
//! Tests for SparseSynapseIndex: new, rebuild, invalidate, ensure_valid.

use brain_gpu::{GpuBuffer, GpuDevice, KernelRegistry, SparseSynapseIndex};

fn setup() -> (GpuDevice, KernelRegistry) {
    let mut device = GpuDevice::new().expect("GPU device");
    let kernels = KernelRegistry::new(&mut device).expect("kernel registry");
    (device, kernels)
}

// ────────────────────────────────────────────────────────────────
// new() tests
// ────────────────────────────────────────────────────────────────

#[test]
fn new_creates_valid_empty_index() {
    let (device, _kernels) = setup();
    let md = device.metal_device();

    let idx = SparseSynapseIndex::new(md, 100);
    assert_eq!(idx.active_count, 0);
    assert_eq!(idx.capacity, 100);
    assert!(idx.needs_rebuild);
}

// ────────────────────────────────────────────────────────────────
// rebuild() tests
// ────────────────────────────────────────────────────────────────

#[test]
fn rebuild_known_mask_10_of_100() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    // 100 synapses, first 10 active
    let mut mask_data = vec![0u32; 100];
    for i in 0..10 {
        mask_data[i] = 1;
    }
    let active = GpuBuffer::<u32>::from_slice(md, &mask_data);

    let mut idx = SparseSynapseIndex::new(md, 100);
    idx.rebuild(&device, &kernels, &active, 100).unwrap();

    assert_eq!(idx.active_count, 10);
    assert!(!idx.needs_rebuild);

    let indices = idx.active_indices.read();
    for i in 0..10 {
        assert_eq!(indices[i], i as u32);
    }
}

#[test]
fn rebuild_scattered_mask() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    // Active at positions: 5, 15, 25, 50, 75, 99
    let mut mask_data = vec![0u32; 100];
    let active_positions = [5, 15, 25, 50, 75, 99];
    for &pos in &active_positions {
        mask_data[pos] = 1;
    }
    let active = GpuBuffer::<u32>::from_slice(md, &mask_data);

    let mut idx = SparseSynapseIndex::new(md, 100);
    idx.rebuild(&device, &kernels, &active, 100).unwrap();

    assert_eq!(idx.active_count, 6);
    let indices = idx.active_indices.read();
    for (i, &pos) in active_positions.iter().enumerate() {
        assert_eq!(indices[i], pos as u32);
    }
}

#[test]
fn rebuild_all_active() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let n = 200;
    let active = GpuBuffer::<u32>::filled(md, n, 1);

    let mut idx = SparseSynapseIndex::new(md, n);
    idx.rebuild(&device, &kernels, &active, n).unwrap();

    assert_eq!(idx.active_count, n);
    let indices = idx.active_indices.read();
    for i in 0..n {
        assert_eq!(indices[i], i as u32);
    }
}

#[test]
fn rebuild_none_active() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let n = 50;
    let active = GpuBuffer::<u32>::zeros(md, n);

    let mut idx = SparseSynapseIndex::new(md, n);
    idx.rebuild(&device, &kernels, &active, n).unwrap();

    assert_eq!(idx.active_count, 0);
    assert!(!idx.needs_rebuild);
}

// ────────────────────────────────────────────────────────────────
// invalidate() + ensure_valid() tests
// ────────────────────────────────────────────────────────────────

#[test]
fn invalidate_sets_needs_rebuild() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let active = GpuBuffer::<u32>::filled(md, 50, 1);
    let mut idx = SparseSynapseIndex::new(md, 50);
    idx.rebuild(&device, &kernels, &active, 50).unwrap();
    assert!(!idx.needs_rebuild);

    idx.invalidate();
    assert!(idx.needs_rebuild);
}

#[test]
fn ensure_valid_rebuilds_when_invalidated() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    // Start with 20 active
    let mut mask_data = vec![0u32; 100];
    for i in 0..20 {
        mask_data[i] = 1;
    }
    let active = GpuBuffer::<u32>::from_slice(md, &mask_data);

    let mut idx = SparseSynapseIndex::new(md, 100);
    // First build
    idx.ensure_valid(&device, &kernels, &active, 100).unwrap();
    assert_eq!(idx.active_count, 20);
    assert!(!idx.needs_rebuild);

    // Simulate prune: deactivate first 10
    let mask_ptr = active.buffer.contents() as *mut u32;
    for i in 0..10 {
        unsafe { *mask_ptr.add(i) = 0; }
    }

    idx.invalidate();
    idx.ensure_valid(&device, &kernels, &active, 100).unwrap();
    assert_eq!(idx.active_count, 10);
    assert!(!idx.needs_rebuild);
}

#[test]
fn ensure_valid_after_grow() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    // Start with 5 active
    let mut mask_data = vec![0u32; 100];
    for i in 0..5 {
        mask_data[i] = 1;
    }
    let active = GpuBuffer::<u32>::from_slice(md, &mask_data);

    let mut idx = SparseSynapseIndex::new(md, 100);
    idx.ensure_valid(&device, &kernels, &active, 100).unwrap();
    assert_eq!(idx.active_count, 5);

    // Simulate grow: activate 5 more
    let mask_ptr = active.buffer.contents() as *mut u32;
    for i in 50..55 {
        unsafe { *mask_ptr.add(i) = 1; }
    }

    idx.invalidate();
    idx.ensure_valid(&device, &kernels, &active, 100).unwrap();
    assert_eq!(idx.active_count, 10);

    let indices = idx.active_indices.read();
    assert_eq!(&indices[..5], &[0, 1, 2, 3, 4]);
    assert_eq!(&indices[5..10], &[50, 51, 52, 53, 54]);
}

#[test]
fn ensure_valid_noop_when_valid() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let active = GpuBuffer::<u32>::filled(md, 30, 1);
    let mut idx = SparseSynapseIndex::new(md, 30);
    idx.ensure_valid(&device, &kernels, &active, 30).unwrap();
    assert_eq!(idx.active_count, 30);

    // Mutate the mask but DON'T invalidate — ensure_valid should be a no-op
    let mask_ptr = active.buffer.contents() as *mut u32;
    for i in 0..30 {
        unsafe { *mask_ptr.add(i) = 0; }
    }

    // No invalidate, so ensure_valid is a no-op
    idx.ensure_valid(&device, &kernels, &active, 30).unwrap();
    // Still reports old count since we didn't rebuild
    assert_eq!(idx.active_count, 30);
}

// ────────────────────────────────────────────────────────────────
// scale tests
// ────────────────────────────────────────────────────────────────

#[test]
fn rebuild_10k_random_30_percent() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let n = 10_000;
    // Deterministic "random" 30% active: every position where i*7 % 10 < 3
    let mask_data: Vec<u32> = (0..n)
        .map(|i| if (i * 7) % 10 < 3 { 1 } else { 0 })
        .collect();
    let cpu_count = mask_data.iter().filter(|&&v| v == 1).count();
    let active = GpuBuffer::<u32>::from_slice(md, &mask_data);

    let mut idx = SparseSynapseIndex::new(md, n);
    idx.rebuild(&device, &kernels, &active, n).unwrap();

    assert_eq!(idx.active_count, cpu_count);

    // Verify indices are correct and sorted
    let indices = idx.active_indices.read();
    let mut expected: Vec<u32> = (0..n as u32)
        .filter(|&i| mask_data[i as usize] == 1)
        .collect();
    expected.sort();
    assert_eq!(&indices[..cpu_count], &expected[..]);
}

#[test]
fn rebuild_10k_alternating() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    let n = 10_000;
    let mask_data: Vec<u32> = (0..n).map(|i| (i % 2) as u32).collect();
    let active = GpuBuffer::<u32>::from_slice(md, &mask_data);

    let mut idx = SparseSynapseIndex::new(md, n);
    idx.rebuild(&device, &kernels, &active, n).unwrap();

    assert_eq!(idx.active_count, 5000);

    let indices = idx.active_indices.read();
    for (i, &idx_val) in indices[..5000].iter().enumerate() {
        assert_eq!(idx_val, (i * 2 + 1) as u32, "odd index {} wrong", i);
    }
}

// ────────────────────────────────────────────────────────────────
// active_count matches CPU count
// ────────────────────────────────────────────────────────────────

#[test]
fn active_count_matches_cpu_count() {
    let (device, kernels) = setup();
    let md = device.metal_device();

    // Use a non-trivial pattern: every 3rd element active
    let n = 999;
    let mask_data: Vec<u32> = (0..n).map(|i| if i % 3 == 0 { 1 } else { 0 }).collect();
    let cpu_count = mask_data.iter().filter(|&&v| v == 1).count();
    let active = GpuBuffer::<u32>::from_slice(md, &mask_data);

    let mut idx = SparseSynapseIndex::new(md, n);
    idx.rebuild(&device, &kernels, &active, n).unwrap();

    assert_eq!(idx.active_count, cpu_count);
    assert_eq!(cpu_count, 333); // 0, 3, 6, ..., 996
}
