//! Session C Tests: Structural Plasticity — Growth + Homeostasis
//!
//! Tests the growth infrastructure: co-active synapse growth, distance-based
//! probability, density homeostasis, structural_update cycle, PlasticityParams
//! validation, and batched kernel variants.

use brain_gpu::{GpuDevice, KernelRegistry, GpuPopulation, GpuSynapseGroup, StructuralPlasticity};
use brain_core::{
    PopulationConfig, NeuronModelType, NeuronSubtype,
    SynapseConfig, Connectivity, PlasticityParams,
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
// Growth creates synapses between co-active neurons
// ============================================================================

#[test]
fn growth_creates_synapses_in_inactive_slots() {
    let (device, kernels, pre_pop, post_pop, group) = make_plasticity_setup(20, 20);
    let sp = StructuralPlasticity::new(&device);

    // First, prune half the synapses to create inactive slots for growth
    let weights = group.weights.as_mut_slice();
    let half = group.count / 2;
    for i in 0..half {
        weights[i] = 0.001;
    }
    sp.gpu_prune_weight_based(&device, &kernels, &group, 0.01, 0.0, group.count as u32).unwrap();

    let active_before = sp.gpu_count_active(&device, &kernels, &group).unwrap();
    assert!(active_before < group.count as u32, "Should have some pruned slots");

    // Set pre and post traces high so growth can happen
    let pre_traces = group.pre_trace.as_mut_slice();
    for t in pre_traces.iter_mut() {
        *t = 1.0;
    }
    let post_traces = group.post_trace.as_mut_slice();
    for t in post_traces.iter_mut() {
        *t = 1.0;
    }

    // Grow synapses with very permissive parameters
    let grown = sp.gpu_grow_coactive(
        &device, &kernels, &group,
        &pre_pop, &post_pop,
        0.01,   // low activity threshold — all neurons qualify
        0.1,    // low distance cost — most connections accepted
        0.1,    // initial weight
        0.01,   // weight variance
        half as u32, // max_grow
        42,     // seed
    ).unwrap();

    assert!(grown > 0, "Should have grown at least some synapses");

    let active_after = sp.gpu_count_active(&device, &kernels, &group).unwrap();
    assert_eq!(
        active_after, active_before + grown,
        "Active count should increase by exactly the grown count"
    );
}

#[test]
fn growth_only_fills_inactive_slots() {
    let (device, kernels, pre_pop, post_pop, group) = make_plasticity_setup(10, 10);
    let sp = StructuralPlasticity::new(&device);

    // All slots are active — no room to grow
    let active_before = sp.gpu_count_active(&device, &kernels, &group).unwrap();
    assert_eq!(active_before, group.count as u32);

    // Set traces high
    group.pre_trace.fill(1.0f32);
    group.post_trace.fill(1.0f32);

    let grown = sp.gpu_grow_coactive(
        &device, &kernels, &group,
        &pre_pop, &post_pop,
        0.01, 0.1, 0.1, 0.01,
        100, // try to grow many
        42,
    ).unwrap();

    assert_eq!(grown, 0, "Cannot grow into fully active synapse group");
}

// ============================================================================
// Growth respects distance constraint
// ============================================================================

#[test]
fn growth_respects_distance_cost() {
    let (device, kernels, pre_pop, post_pop, group) = make_plasticity_setup(20, 20);
    let sp = StructuralPlasticity::new(&device);

    // Prune all synapses to create empty slots
    let active = group.active.as_ref().unwrap();
    active.fill(0u32);

    // Set all neurons as co-active
    group.pre_trace.fill(1.0f32);
    group.post_trace.fill(1.0f32);

    // Grow with very high distance cost — should reject most distant connections
    let grown_high_cost = sp.gpu_grow_coactive(
        &device, &kernels, &group,
        &pre_pop, &post_pop,
        0.01,   // low threshold
        100.0,  // extreme distance cost — only very close neurons
        0.1, 0.01,
        group.count as u32,
        42,
    ).unwrap();

    // Reset and try with zero distance cost
    active.fill(0u32);
    let grown_zero_cost = sp.gpu_grow_coactive(
        &device, &kernels, &group,
        &pre_pop, &post_pop,
        0.01,
        0.0,    // zero distance cost — accept everything
        0.1, 0.01,
        group.count as u32,
        42,
    ).unwrap();

    assert!(
        grown_zero_cost > grown_high_cost,
        "Zero distance cost should grow more ({}) than extreme cost ({})",
        grown_zero_cost, grown_high_cost
    );
}

#[test]
fn growth_probability_decreases_with_distance() {
    // Indirect test: high distance_cost means fewer synapses grown
    // This is a statistical test — with distance_cost=10 vs 0.1,
    // the high-cost version should consistently grow fewer.
    let (device, kernels, pre_pop, post_pop, group) = make_plasticity_setup(30, 30);
    let sp = StructuralPlasticity::new(&device);
    let active = group.active.as_ref().unwrap();

    group.pre_trace.fill(1.0f32);
    group.post_trace.fill(1.0f32);

    // Low cost run
    active.fill(0u32);
    let grown_low = sp.gpu_grow_coactive(
        &device, &kernels, &group,
        &pre_pop, &post_pop,
        0.01, 0.5, 0.1, 0.01,
        group.count as u32,
        123,
    ).unwrap();

    // High cost run
    active.fill(0u32);
    let grown_high = sp.gpu_grow_coactive(
        &device, &kernels, &group,
        &pre_pop, &post_pop,
        0.01, 50.0, 0.1, 0.01,
        group.count as u32,
        123,
    ).unwrap();

    assert!(
        grown_low >= grown_high,
        "Lower distance cost ({}) should grow >= higher cost ({})",
        grown_low, grown_high
    );
}

// ============================================================================
// Density homeostasis
// ============================================================================

#[test]
fn density_below_target_triggers_growth() {
    let (device, kernels, _pre_pop, _post_pop, group) = make_plasticity_setup(10, 10);
    let sp = StructuralPlasticity::new(&device);

    // Prune 80% of synapses to drop density to ~0.2
    let active = group.active.as_ref().unwrap();
    let active_slice = active.as_mut_slice();
    let prune_count = (group.count as f32 * 0.8) as usize;
    for i in 0..prune_count {
        active_slice[i] = 0;
    }

    let params = PlasticityParams {
        density_target: 0.7,
        density_tolerance: 0.05,
        ..Default::default()
    };

    let (density, needs_growth, needs_pruning) =
        sp.density_check(&device, &kernels, &group, &params).unwrap();

    assert!(density < 0.25, "Density should be ~0.2, got {}", density);
    assert!(needs_growth, "Should need growth when density < target - tolerance");
    assert!(!needs_pruning, "Should not need pruning when below target");
}

#[test]
fn density_above_target_triggers_pruning() {
    let (device, kernels, _pre_pop, _post_pop, group) = make_plasticity_setup(10, 10);
    let sp = StructuralPlasticity::new(&device);

    // All synapses active → density = 1.0
    let params = PlasticityParams {
        density_target: 0.5,
        density_tolerance: 0.05,
        ..Default::default()
    };

    let (density, needs_growth, needs_pruning) =
        sp.density_check(&device, &kernels, &group, &params).unwrap();

    assert!((density - 1.0).abs() < 0.01, "Density should be ~1.0, got {}", density);
    assert!(!needs_growth, "Should not need growth when above target");
    assert!(needs_pruning, "Should need pruning when density > target + tolerance");
}

// ============================================================================
// structural_update cycle
// ============================================================================

#[test]
fn structural_update_prunes_weak_synapses() {
    let (device, kernels, pre_pop, post_pop, group) = make_plasticity_setup(10, 10);
    let sp = StructuralPlasticity::new(&device);

    // Set some weights very low
    let weights = group.weights.as_mut_slice();
    let weak_count = 20.min(group.count);
    for i in 0..weak_count {
        weights[i] = 0.001;
    }

    let params = PlasticityParams {
        prune_weight_threshold: 0.01,
        density_target: 0.3,   // low target so growth doesn't trigger
        density_tolerance: 0.7, // wide tolerance
        ..Default::default()
    };

    let (pruned, _grown, _density) =
        sp.structural_update(&device, &kernels, &group, &pre_pop, &post_pop, &params, 42).unwrap();

    assert!(pruned > 0, "Should have pruned some weak synapses");
    assert!(pruned <= weak_count as u32, "Should not prune more than weak count");
}

#[test]
fn structural_update_grows_when_below_density() {
    let (device, kernels, pre_pop, post_pop, group) = make_plasticity_setup(20, 20);
    let sp = StructuralPlasticity::new(&device);

    // Prune 90% of synapses manually to force density very low
    let active = group.active.as_ref().unwrap();
    let active_slice = active.as_mut_slice();
    let prune_count = (group.count as f32 * 0.9) as usize;
    for i in 0..prune_count {
        active_slice[i] = 0;
    }
    // Zero the pruned weights too
    group.zero_pruned_weights();

    // Set traces high so growth candidates are available
    group.pre_trace.fill(1.0f32);
    group.post_trace.fill(1.0f32);

    let params = PlasticityParams {
        prune_weight_threshold: 0.001, // very low so we don't prune more
        density_target: 0.7,
        density_tolerance: 0.02,
        growth_distance_max: 2.0,  // generous distance
        growth_initial_weight: 0.1,
        ..Default::default()
    };

    let (_pruned, grown, final_density) =
        sp.structural_update(&device, &kernels, &group, &pre_pop, &post_pop, &params, 42).unwrap();

    assert!(grown > 0, "Should have grown synapses when density was low");
    assert!(
        final_density > 0.1,
        "Final density should increase from ~0.1, got {}",
        final_density
    );
}

// ============================================================================
// PlasticityParams validation
// ============================================================================

#[test]
fn plasticity_params_validation_rejects_invalid_values() {
    // Valid params should pass
    let valid = PlasticityParams::default();
    assert!(valid.validate().is_ok());

    // Negative prune_weight_threshold
    let bad = PlasticityParams { prune_weight_threshold: -0.1, ..Default::default() };
    assert!(bad.validate().is_err());

    // Percentile out of range
    let bad = PlasticityParams { prune_percentile: 1.5, ..Default::default() };
    assert!(bad.validate().is_err());

    // Negative growth_distance_max
    let bad = PlasticityParams { growth_distance_max: -1.0, ..Default::default() };
    assert!(bad.validate().is_err());

    // Density target out of [0, 1]
    let bad = PlasticityParams { density_target: 2.0, ..Default::default() };
    assert!(bad.validate().is_err());

    // Interval = 0
    let bad = PlasticityParams { interval: 0, ..Default::default() };
    assert!(bad.validate().is_err());

    // Negative tolerance
    let bad = PlasticityParams { density_tolerance: -0.01, ..Default::default() };
    assert!(bad.validate().is_err());
}

// ============================================================================
// Trace stats and growth threshold
// ============================================================================

#[test]
fn compute_trace_stats_counts_above_threshold() {
    let (device, kernels, _pre_pop, _post_pop, group) = make_plasticity_setup(10, 10);
    let sp = StructuralPlasticity::new(&device);

    // Set some pre traces above threshold, some below
    let traces = group.pre_trace.as_mut_slice();
    for (i, t) in traces.iter_mut().enumerate() {
        *t = if i < 6 { 0.5 } else { 0.0 };
    }

    let (sum_fixed, count) = sp.gpu_compute_trace_stats(
        &device, &kernels,
        &group.pre_trace, 10,
        0.1,  // min_trace threshold
        &sp.pre_sum_fixed, &sp.pre_count,
    ).unwrap();

    assert_eq!(count, 6, "Should count 6 traces above threshold");
    // Sum should be approximately 6 * 0.5 * 1_000_000 = 3_000_000
    let sum = sum_fixed as f64 / 1_000_000.0;
    assert!(
        (sum - 3.0).abs() < 0.1,
        "Sum should be ~3.0, got {}",
        sum
    );
}

#[test]
fn compute_growth_threshold_is_mean_of_means() {
    let (device, kernels, _pre_pop, _post_pop, group) = make_plasticity_setup(10, 10);
    let sp = StructuralPlasticity::new(&device);

    // Pre traces: 10 neurons at 0.4 each → mean = 0.4
    group.pre_trace.fill(0.4f32);
    // Post traces: 10 neurons at 0.6 each → mean = 0.6
    group.post_trace.fill(0.6f32);

    sp.gpu_compute_trace_stats(
        &device, &kernels,
        &group.pre_trace, 10, 0.0,
        &sp.pre_sum_fixed, &sp.pre_count,
    ).unwrap();
    sp.gpu_compute_trace_stats(
        &device, &kernels,
        &group.post_trace, 10, 0.0,
        &sp.post_sum_fixed, &sp.post_count,
    ).unwrap();

    let threshold = sp.gpu_compute_growth_threshold(&device, &kernels, 0.5).unwrap();

    // threshold = (0.4 + 0.6) / 2 = 0.5
    assert!(
        (threshold - 0.5).abs() < 0.05,
        "Threshold should be ~0.5 (mean of pre=0.4 and post=0.6), got {}",
        threshold
    );
}

// ============================================================================
// Free Brain Session A: Growth gate fix verification
// ============================================================================

#[test]
fn free_mode_growth_gate_opens_with_zero_tolerance() {
    // Bug #1 fix: density_tolerance=0.0 means growth gate is density < 1.0
    // After pruning, density drops below 1.0 → growth should be needed
    let (device, kernels, _pre_pop, _post_pop, group) = make_plasticity_setup(10, 10);
    let sp = StructuralPlasticity::new(&device);

    // Prune 50% of synapses
    let active = group.active.as_ref().unwrap();
    let active_slice = active.as_mut_slice();
    for i in 0..(group.count / 2) {
        active_slice[i] = 0;
    }

    // Free mode params: density_target=1.0, density_tolerance=0.0
    let params = PlasticityParams {
        density_target: 1.0,
        density_tolerance: 0.0,
        ..Default::default()
    };

    let (density, needs_growth, _needs_pruning) =
        sp.density_check(&device, &kernels, &group, &params).unwrap();

    assert!(density < 1.0, "After pruning, density should be < 1.0, got {}", density);
    assert!(needs_growth, "Growth gate must open with density_tolerance=0.0 and density < 1.0");
}

#[test]
fn growth_produces_synapses_after_heavy_pruning() {
    // End-to-end: prune heavily, then verify structural_update grows > 0 synapses
    let (device, kernels, pre_pop, post_pop, group) = make_plasticity_setup(10, 10);
    let sp = StructuralPlasticity::new(&device);

    // Set up traces so co-activity exists (needed for growth)
    group.pre_trace.fill(0.5f32);
    group.post_trace.fill(0.5f32);

    // Prune 80% of synapses
    let active = group.active.as_ref().unwrap();
    let active_slice = active.as_mut_slice();
    let prune_count = (group.count as f32 * 0.8) as usize;
    for i in 0..prune_count {
        active_slice[i] = 0;
    }

    // Free mode params: growth gate always open, high distance
    let params = PlasticityParams {
        density_target: 1.0,
        density_tolerance: 0.0,
        growth_distance_max: f32::MAX,
        growth_initial_weight: 0.1,
        prune_weight_threshold: 0.001,
        prune_percentile: 0.0, // don't prune more
        ..Default::default()
    };

    let (pruned, grown, _density) =
        sp.structural_update(&device, &kernels, &group, &pre_pop, &post_pop, &params, 42).unwrap();

    // Should NOT prune more (percentile=0.0)
    assert_eq!(pruned, 0, "Should not prune with percentile=0.0");
    // MUST grow something — this is the bug fix verification
    assert!(grown > 0, "After heavy pruning with growth gate open, must grow > 0 synapses, got {}", grown);
}
