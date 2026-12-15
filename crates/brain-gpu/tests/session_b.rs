//! Session B Tests: Structural Plasticity — Buffers + Pruning
//!
//! Tests the plasticity infrastructure: active/activity/distance buffers,
//! weight-based pruning, histogram percentile pruning, active counting,
//! distance computation, and pruned synapse transmission exclusion.

use brain_gpu::{GpuDevice, KernelRegistry, GpuPopulation, GpuSynapseGroup, StructuralPlasticity};
use brain_core::{
    PopulationConfig, NeuronModelType, NeuronSubtype,
    SynapseConfig, Connectivity,
};

fn make_device_and_kernels() -> (GpuDevice, KernelRegistry) {
    let mut device = GpuDevice::new().expect("Metal GPU required");
    let kernels = KernelRegistry::new(&mut device).expect("Shader compilation failed");
    (device, kernels)
}

fn make_pop_config(name: &str, count: usize) -> PopulationConfig {
    PopulationConfig {
        name: name.to_string(),
        count,
        model: NeuronModelType::Izhikevich,
        subtype: NeuronSubtype::RegularSpiking,
        noise: 0.0, capacity: None,
    }
}

fn make_synapse_config(name: &str, pre: &str, post: &str) -> SynapseConfig {
    SynapseConfig {
        name: name.to_string(),
        pre_population: pre.to_string(),
        post_population: post.to_string(),
        connectivity: Connectivity::AllToAll,
        synapse_type: brain_core::SynapseType::Current,
        initial_weight: 0.5,
        weight_bounds: None,
        delay: 0,
        gain: 50.0,
        plastic: true,
    }
}

/// Helper: create populations with positions + synapse group with plasticity buffers
fn make_plasticity_setup(
    pre_count: usize,
    post_count: usize,
) -> (GpuDevice, KernelRegistry, GpuPopulation, GpuPopulation, GpuSynapseGroup) {
    let (device, kernels) = make_device_and_kernels();
    let pre_pop = GpuPopulation::new_with_positions(&device, &make_pop_config("pre", pre_count));
    let post_pop = GpuPopulation::new_with_positions(&device, &make_pop_config("post", post_count));
    let syn_config = make_synapse_config("syn", "pre", "post");
    let group = GpuSynapseGroup::with_plasticity(&device, &syn_config, &pre_pop, &post_pop);
    (device, kernels, pre_pop, post_pop, group)
}

// ============================================================================
// Active buffer initialization
// ============================================================================

#[test]
fn active_buffer_initialized_to_all_ones() {
    let (_device, _kernels, _pre_pop, _post_pop, group) = make_plasticity_setup(10, 10);

    let active = group.active.as_ref().expect("active buffer should exist");
    let active_slice = active.as_slice();

    // All synapses start active
    assert_eq!(active_slice.len(), group.count);
    assert!(
        active_slice.iter().all(|&a| a == 1),
        "All synapses should be active (1) after with_plasticity"
    );
}

// ============================================================================
// Weight-based pruning
// ============================================================================

#[test]
fn weight_based_pruning_zeroes_weak_synapses() {
    let (device, kernels, _pre_pop, _post_pop, group) = make_plasticity_setup(10, 10);
    let sp = StructuralPlasticity::new(&device);

    // Set some weights below threshold (initial_weight=0.5, threshold=0.4 should keep all)
    // But let's set some weights very low manually
    let weights = group.weights.as_mut_slice();
    let low_count = 20;
    for i in 0..low_count {
        weights[i] = 0.05; // Below any reasonable threshold
    }

    // Prune with threshold=0.1 (should prune the 20 synapses at 0.05)
    let pruned = sp.gpu_prune_weight_based(
        &device, &kernels, &group,
        0.1,   // base_threshold
        0.0,   // no distance bias
        group.count as u32,
    ).unwrap();

    assert_eq!(pruned, low_count as u32, "Should prune exactly {} synapses", low_count);

    // Verify active buffer reflects the pruning
    let active = group.active.as_ref().unwrap().as_slice();
    let inactive_count = active.iter().filter(|&&a| a == 0).count();
    assert_eq!(inactive_count, low_count, "Should have {} inactive synapses", low_count);
}

#[test]
fn weight_based_pruning_respects_max_prune_limit() {
    let (device, kernels, _pre_pop, _post_pop, group) = make_plasticity_setup(10, 10);
    let sp = StructuralPlasticity::new(&device);

    // Set ALL weights below threshold
    let weights = group.weights.as_mut_slice();
    for w in weights.iter_mut() {
        *w = 0.01;
    }

    // Prune with max_prune=5 (should stop at 5 even though all qualify)
    let pruned = sp.gpu_prune_weight_based(
        &device, &kernels, &group,
        0.5,   // high threshold — all qualify
        0.0,
        5,     // max_prune limit
    ).unwrap();

    assert!(pruned <= 5, "Should prune at most 5, got {}", pruned);
}

// ============================================================================
// Pruned synapses excluded from transmission
// ============================================================================

#[test]
fn pruned_synapses_produce_zero_current() {
    let (device, kernels) = make_device_and_kernels();
    let pre_config = make_pop_config("pre", 10);
    let post_config = make_pop_config("post", 10);
    let pre_pop = GpuPopulation::new_with_positions(&device, &pre_config);
    let post_pop = GpuPopulation::new_with_positions(&device, &post_config);
    let syn_config = make_synapse_config("syn", "pre", "post");
    let group = GpuSynapseGroup::with_plasticity(&device, &syn_config, &pre_pop, &post_pop);
    let sp = StructuralPlasticity::new(&device);

    // Set half the weights very low, prune them
    let weights = group.weights.as_mut_slice();
    let half = group.count / 2;
    for i in 0..half {
        weights[i] = 0.01;
    }

    sp.gpu_prune_weight_based(&device, &kernels, &group, 0.1, 0.0, group.count as u32).unwrap();

    // Zero pruned weights so transmit kernel produces no current
    group.zero_pruned_weights();

    // Verify: pruned synapses have weight=0
    let weights = group.weights.as_slice();
    let active = group.active.as_ref().unwrap().as_slice();
    for i in 0..group.count {
        if active[i] == 0 {
            assert_eq!(weights[i], 0.0, "Pruned synapse {} should have weight 0", i);
        }
    }
}

#[test]
fn active_synapses_retain_nonzero_weights() {
    let (device, kernels, _pre_pop, _post_pop, group) = make_plasticity_setup(10, 10);
    let sp = StructuralPlasticity::new(&device);

    // Set half low, keep half at 0.5
    let weights = group.weights.as_mut_slice();
    let half = group.count / 2;
    for i in 0..half {
        weights[i] = 0.01;
    }

    sp.gpu_prune_weight_based(&device, &kernels, &group, 0.1, 0.0, group.count as u32).unwrap();
    group.zero_pruned_weights();

    // Active synapses should still have their original weight
    let weights = group.weights.as_slice();
    let active = group.active.as_ref().unwrap().as_slice();
    for i in 0..group.count {
        if active[i] == 1 {
            assert!(weights[i] > 0.0, "Active synapse {} should retain nonzero weight", i);
        }
    }
}

// ============================================================================
// Percentile pruning
// ============================================================================

#[test]
fn percentile_pruning_removes_bottom_n_percent() {
    let (device, kernels, _pre_pop, _post_pop, group) = make_plasticity_setup(10, 10);
    let sp = StructuralPlasticity::new(&device);

    let total = group.count;

    // Create a spread of weights from 0.0 to 1.0
    let weights = group.weights.as_mut_slice();
    for i in 0..total {
        weights[i] = i as f32 / total as f32;
    }

    let initial_active = sp.gpu_count_active(&device, &kernels, &group).unwrap();
    assert_eq!(initial_active, total as u32);

    // Prune bottom 20%
    let pruned = sp.gpu_prune_percentile(
        &device, &kernels, &group,
        0.20,   // bottom 20%
        total as u32,
    ).unwrap();

    assert!(pruned > 0, "Should prune some synapses");

    let remaining = sp.gpu_count_active(&device, &kernels, &group).unwrap();
    assert!(
        remaining < total as u32,
        "Should have fewer active synapses after pruning"
    );

    // The pruned count should be roughly 20% of total (histogram bins introduce some imprecision)
    let expected_pruned = (total as f32 * 0.20) as u32;
    let tolerance = (total as f32 * 0.10) as u32; // 10% tolerance for histogram discretization
    assert!(
        pruned.abs_diff(expected_pruned) <= tolerance,
        "Expected ~{} pruned (±{}), got {}",
        expected_pruned, tolerance, pruned
    );
}

#[test]
fn percentile_pruning_with_zero_percentile_prunes_nothing() {
    let (device, kernels, _pre_pop, _post_pop, group) = make_plasticity_setup(10, 10);
    let sp = StructuralPlasticity::new(&device);

    let initial_active = sp.gpu_count_active(&device, &kernels, &group).unwrap();

    // Prune bottom 0% — should prune nothing
    let pruned = sp.gpu_prune_percentile(
        &device, &kernels, &group,
        0.0,
        group.count as u32,
    ).unwrap();

    assert_eq!(pruned, 0, "0% percentile should prune nothing");

    let final_active = sp.gpu_count_active(&device, &kernels, &group).unwrap();
    assert_eq!(initial_active, final_active);
}

// ============================================================================
// Distance buffer computation
// ============================================================================

#[test]
fn distance_buffer_computed_from_positions() {
    let (_device, _kernels, pre_pop, post_pop, group) = make_plasticity_setup(5, 5);

    // Compute distances from 3D positions
    group.compute_distances(&pre_pop, &post_pop);

    let distances = group.distance.as_ref().unwrap().as_slice();
    let pre_x = pre_pop.pos_x.as_ref().unwrap().as_slice();
    let pre_y = pre_pop.pos_y.as_ref().unwrap().as_slice();
    let pre_z = pre_pop.pos_z.as_ref().unwrap().as_slice();
    let post_x = post_pop.pos_x.as_ref().unwrap().as_slice();
    let post_y = post_pop.pos_y.as_ref().unwrap().as_slice();
    let post_z = post_pop.pos_z.as_ref().unwrap().as_slice();
    let pre_idx = group.pre_indices.as_slice();
    let post_idx = group.post_indices.as_slice();

    // Verify each distance matches manual computation
    for i in 0..group.count {
        let pi = pre_idx[i] as usize;
        let qi = post_idx[i] as usize;
        let dx = pre_x[pi] - post_x[qi];
        let dy = pre_y[pi] - post_y[qi];
        let dz = pre_z[pi] - post_z[qi];
        let expected = (dx * dx + dy * dy + dz * dz).sqrt();

        assert!(
            (distances[i] - expected).abs() < 1e-5,
            "Distance mismatch at synapse {}: expected {}, got {}",
            i, expected, distances[i]
        );
    }
}

#[test]
fn distances_are_nonnegative_and_bounded() {
    let (_device, _kernels, pre_pop, post_pop, group) = make_plasticity_setup(20, 20);

    group.compute_distances(&pre_pop, &post_pop);

    let distances = group.distance.as_ref().unwrap().as_slice();

    for (i, &d) in distances.iter().enumerate() {
        assert!(d >= 0.0, "Distance {} should be non-negative, got {}", i, d);
        // Max distance in unit cube: sqrt(3) ≈ 1.732
        assert!(d <= 1.74, "Distance {} should be <= sqrt(3), got {}", i, d);
    }
}

// ============================================================================
// count_active accuracy
// ============================================================================

#[test]
fn count_active_returns_total_initially() {
    let (device, kernels, _pre_pop, _post_pop, group) = make_plasticity_setup(10, 10);
    let sp = StructuralPlasticity::new(&device);

    let count = sp.gpu_count_active(&device, &kernels, &group).unwrap();
    assert_eq!(count, group.count as u32, "All synapses should be active initially");
}

#[test]
fn count_active_correct_after_pruning() {
    let (device, kernels, _pre_pop, _post_pop, group) = make_plasticity_setup(10, 10);
    let sp = StructuralPlasticity::new(&device);

    let total = group.count;

    // Set 30 weights below threshold
    let weights = group.weights.as_mut_slice();
    let prune_target = 30.min(total);
    for i in 0..prune_target {
        weights[i] = 0.01;
    }

    let pruned = sp.gpu_prune_weight_based(
        &device, &kernels, &group,
        0.1, 0.0, total as u32,
    ).unwrap();

    let remaining = sp.gpu_count_active(&device, &kernels, &group).unwrap();
    assert_eq!(
        remaining,
        total as u32 - pruned,
        "count_active should equal total - pruned"
    );
}
