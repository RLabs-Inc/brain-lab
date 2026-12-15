//! Session D Tests: Neurogenesis — Population Infrastructure
//!
//! Tests the neurogenesis population infrastructure: capacity vs count,
//! alive mask, 8x8x8 regional activity grid, birth pressure computation,
//! death pressure computation, and grid/neuron stats reset.

use brain_gpu::{GpuDevice, KernelRegistry, GpuPopulation, GpuBuffer, GRID_SIZE};
use brain_core::{PopulationConfig, NeuronModelType, NeuronSubtype};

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

// ============================================================================
// Capacity vs count distinction
// ============================================================================

#[test]
fn neurogenesis_capacity_exceeds_count() {
    let (device, _kernels) = make_device_and_kernels();
    let config = make_pop_config("ng_pop", 100);
    let pop = GpuPopulation::new_with_neurogenesis(&device, &config, 200);

    assert_eq!(pop.count, 100, "count should be the initial alive neuron count");
    assert_eq!(pop.capacity, 200, "capacity should be the pre-allocated slot count");
    assert!(pop.capacity > pop.count);
}

#[test]
fn neurogenesis_buffers_sized_to_capacity() {
    let (device, _kernels) = make_device_and_kernels();
    let config = make_pop_config("ng_pop", 50);
    let pop = GpuPopulation::new_with_neurogenesis(&device, &config, 150);

    // State buffers should be capacity-sized (all slots pre-allocated)
    assert_eq!(pop.v.count, 150, "v buffer should be capacity-sized");
    assert_eq!(pop.i_ext.count, 150, "i_ext buffer should be capacity-sized");
    assert_eq!(pop.fired.count, 150, "fired buffer should be capacity-sized");

    // Alive mask should be capacity-sized
    let alive = pop.alive.as_ref().expect("alive buffer should exist");
    assert_eq!(alive.count, 150, "alive buffer should be capacity-sized");

    // Grid buffers should be MAX_GRID_CELLS (4096) for dynamic grid_size support (Session Q)
    let grid_activity = pop.ng_grid_activity.as_ref().expect("grid_activity should exist");
    assert_eq!(grid_activity.count, brain_gpu::MAX_GRID_CELLS);

    // Death pressure should be capacity-sized (per neuron)
    let death_pressure = pop.ng_death_pressure.as_ref().expect("death_pressure should exist");
    assert_eq!(death_pressure.count, 150);
}

// ============================================================================
// Alive mask correctly initialized
// ============================================================================

#[test]
fn alive_mask_first_n_alive_rest_dead() {
    let (device, _kernels) = make_device_and_kernels();
    let config = make_pop_config("ng_pop", 30);
    let pop = GpuPopulation::new_with_neurogenesis(&device, &config, 100);

    let alive = pop.alive.as_ref().unwrap();
    let alive_data = alive.read();

    // First 30 should be alive
    for (i, &val) in alive_data.iter().enumerate().take(30) {
        assert_eq!(val, 1, "Neuron {} should be alive", i);
    }
    // Rest should be dead
    for (i, &val) in alive_data.iter().enumerate().skip(30) {
        assert_eq!(val, 0, "Slot {} should be dead/vacant", i);
    }
}

#[test]
fn count_alive_matches_initial_count() {
    let (device, _kernels) = make_device_and_kernels();
    let config = make_pop_config("ng_pop", 60);
    let pop = GpuPopulation::new_with_neurogenesis(&device, &config, 200);

    assert_eq!(pop.count_alive(), 60, "count_alive should match initial count");
    assert!(pop.has_neurogenesis());
    assert!(pop.has_positions());
}

// ============================================================================
// Regional activity bins neurons to 8x8x8 grid
// ============================================================================

#[test]
fn regional_activity_bins_neurons_correctly() {
    let (device, kernels) = make_device_and_kernels();
    let config = make_pop_config("ng_pop", 100);
    let pop = GpuPopulation::new_with_neurogenesis(&device, &config, 100);

    // Create trace buffer with uniform activity
    let metal_device = device.metal_device();
    let traces = GpuBuffer::filled(metal_device, 100, 0.5f32);

    let command_buffer = device.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();

    // First reset grid stats
    let reset_pipeline = kernels.get("reset_grid_stats").unwrap();
    pop.encode_reset_grid_stats(encoder, reset_pipeline, GRID_SIZE as u32);

    // Then compute regional activity
    let activity_pipeline = kernels.get("compute_regional_activity").unwrap();
    pop.encode_compute_regional_activity(encoder, activity_pipeline, &traces, GRID_SIZE as u32);

    encoder.end_encoding();
    command_buffer.commit();
    command_buffer.wait_until_completed();

    // Check that neurons were binned somewhere
    let grid_count = pop.ng_grid_count.as_ref().unwrap();
    let counts = grid_count.read();
    let total_binned: u32 = counts.iter().sum();
    assert_eq!(total_binned, 100, "All 100 alive neurons should be binned");

    // Activity should be non-zero in cells that have neurons
    let grid_activity = pop.ng_grid_activity.as_ref().unwrap();
    let activities = grid_activity.read();
    let total_activity: u32 = activities.iter().sum();
    assert!(total_activity > 0, "Total activity should be non-zero");
}

#[test]
fn regional_activity_skips_dead_neurons() {
    let (device, kernels) = make_device_and_kernels();
    let config = make_pop_config("ng_pop", 50);
    // 50 alive out of 200 capacity
    let pop = GpuPopulation::new_with_neurogenesis(&device, &config, 200);

    let metal_device = device.metal_device();
    // Traces for all 200 capacity slots (dead ones should be ignored)
    let traces = GpuBuffer::filled(metal_device, 200, 1.0f32);

    let command_buffer = device.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();

    let reset_pipeline = kernels.get("reset_grid_stats").unwrap();
    pop.encode_reset_grid_stats(encoder, reset_pipeline, GRID_SIZE as u32);

    let activity_pipeline = kernels.get("compute_regional_activity").unwrap();
    pop.encode_compute_regional_activity(encoder, activity_pipeline, &traces, GRID_SIZE as u32);

    encoder.end_encoding();
    command_buffer.commit();
    command_buffer.wait_until_completed();

    let grid_count = pop.ng_grid_count.as_ref().unwrap();
    let counts = grid_count.read();
    let total_binned: u32 = counts.iter().sum();
    assert_eq!(
        total_binned, 50,
        "Only 50 alive neurons should be binned, got {}",
        total_binned
    );
}

// ============================================================================
// Birth pressure high where activity high + few neurons
// ============================================================================

#[test]
fn birth_pressure_high_for_active_sparse_regions() {
    let (device, kernels) = make_device_and_kernels();
    let config = make_pop_config("ng_pop", 50);
    let pop = GpuPopulation::new_with_neurogenesis(&device, &config, 100);

    // Manually set grid state: cell 0 has high activity but few neurons
    let grid_activity = pop.ng_grid_activity.as_ref().unwrap();
    let grid_count = pop.ng_grid_count.as_ref().unwrap();
    grid_activity.fill(0);
    grid_count.fill(0);

    // Cell 0: high activity (5.0 in fixed-point = 5,000,000), 1 neuron
    grid_activity.set(0, 5_000_000);
    grid_count.set(0, 1);

    // Cell 1: high activity, many neurons (saturated — no pressure)
    grid_activity.set(1, 50_000_000);
    grid_count.set(1, 50);

    let command_buffer = device.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();

    let bp_pipeline = kernels.get("compute_birth_pressure").unwrap();
    pop.encode_compute_birth_pressure(
        encoder,
        bp_pipeline,
        0.1,  // activity_threshold (low — most cells qualify)
        10,   // min_neurons_per_cell
        GRID_SIZE as u32,
    );

    encoder.end_encoding();
    command_buffer.commit();
    command_buffer.wait_until_completed();

    let birth_pressure = pop.ng_birth_pressure.as_ref().unwrap();
    let pressures = birth_pressure.read();

    // Cell 0: high activity, 1 neuron (below min 10) → high pressure
    assert!(
        pressures[0] > 0.0,
        "Cell 0 should have positive birth pressure, got {}",
        pressures[0]
    );

    // Cell 1: high activity, 50 neurons (above min 10) → no pressure
    assert_eq!(
        pressures[1], 0.0,
        "Cell 1 should have zero pressure (enough neurons)"
    );
}

#[test]
fn birth_pressure_zero_for_inactive_regions() {
    let (device, kernels) = make_device_and_kernels();
    let config = make_pop_config("ng_pop", 10);
    let pop = GpuPopulation::new_with_neurogenesis(&device, &config, 50);

    let grid_activity = pop.ng_grid_activity.as_ref().unwrap();
    let grid_count = pop.ng_grid_count.as_ref().unwrap();
    grid_activity.fill(0);
    grid_count.fill(0);

    // Cell 0: low activity, few neurons
    grid_activity.set(0, 10_000); // 0.01 in fixed-point
    grid_count.set(0, 1);

    let command_buffer = device.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();

    let bp_pipeline = kernels.get("compute_birth_pressure").unwrap();
    pop.encode_compute_birth_pressure(
        encoder,
        bp_pipeline,
        0.5,  // high activity_threshold — cell 0's 0.01 avg is below it
        10,
        GRID_SIZE as u32,
    );

    encoder.end_encoding();
    command_buffer.commit();
    command_buffer.wait_until_completed();

    let birth_pressure = pop.ng_birth_pressure.as_ref().unwrap();
    let pressures = birth_pressure.read();
    assert_eq!(
        pressures[0], 0.0,
        "Inactive region should have zero birth pressure"
    );
}

// ============================================================================
// Death pressure high where activity low
// ============================================================================

#[test]
fn death_pressure_high_for_inactive_poorly_connected() {
    let (device, kernels) = make_device_and_kernels();
    let config = make_pop_config("ng_pop", 20);
    let pop = GpuPopulation::new_with_neurogenesis(&device, &config, 20);

    let metal_device = device.metal_device();

    // Traces: all very low (inactive)
    let traces = GpuBuffer::filled(metal_device, 20, 0.01f32);

    // Minimal synapse setup: 5 synapses, none connected to first 5 neurons
    let syn_pre = GpuBuffer::from_slice(metal_device, &[10u32, 11, 12, 13, 14]);
    let syn_post = GpuBuffer::from_slice(metal_device, &[15u32, 16, 17, 18, 19]);
    let syn_weights = GpuBuffer::from_slice(metal_device, &[0.5f32, 0.5, 0.5, 0.5, 0.5]);
    let syn_active = GpuBuffer::from_slice(metal_device, &[1u32, 1, 1, 1, 1]);
    let death_pressure = GpuBuffer::zeros(metal_device, 20);
    let connection_count = GpuBuffer::zeros(metal_device, 20);
    let weight_sum_fixed = GpuBuffer::zeros(metal_device, 20);

    let command_buffer = device.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();

    // Reset neuron stats
    let reset_pipeline = kernels.get("reset_neuron_stats").unwrap();
    pop.encode_reset_neuron_stats(encoder, reset_pipeline, &connection_count, &weight_sum_fixed);

    // Phase 1: count connections
    let dp_pipeline = kernels.get("compute_death_pressure").unwrap();
    pop.encode_compute_death_pressure(
        encoder,
        dp_pipeline,
        &traces,
        &syn_pre,
        &syn_post,
        &syn_weights,
        &syn_active,
        &death_pressure,
        &connection_count,
        &weight_sum_fixed,
        5, // 5 synapses
        0.5,  // activity threshold
        0.3,  // weight threshold
    );

    // Phase 2: finalize
    let fp_pipeline = kernels.get("finalize_death_pressure").unwrap();
    pop.encode_finalize_death_pressure(
        encoder,
        fp_pipeline,
        &traces,
        &connection_count,
        &weight_sum_fixed,
        &death_pressure,
        0.5,  // activity threshold
        0.3,  // weight threshold
        3.0,  // min_connections
        0,    // combination_mode: 0=max(weak,few)
    );

    encoder.end_encoding();
    command_buffer.commit();
    command_buffer.wait_until_completed();

    let pressures = death_pressure.read();

    // Neurons 0-9 have no connections and low activity → high death pressure
    let unconnected_pressure: f32 = pressures[..5].iter().sum();
    assert!(
        unconnected_pressure > 0.0,
        "Unconnected inactive neurons should have death pressure, got {}",
        unconnected_pressure
    );
}

#[test]
fn death_pressure_zero_for_active_neurons() {
    let (device, kernels) = make_device_and_kernels();
    let config = make_pop_config("ng_pop", 10);
    let pop = GpuPopulation::new_with_neurogenesis(&device, &config, 10);

    let metal_device = device.metal_device();

    // All neurons highly active
    let traces = GpuBuffer::filled(metal_device, 10, 5.0f32);

    // Some synapses
    let syn_pre = GpuBuffer::from_slice(metal_device, &[0u32, 1, 2]);
    let syn_post = GpuBuffer::from_slice(metal_device, &[3u32, 4, 5]);
    let syn_weights = GpuBuffer::from_slice(metal_device, &[0.5f32, 0.5, 0.5]);
    let syn_active = GpuBuffer::from_slice(metal_device, &[1u32, 1, 1]);
    let death_pressure = GpuBuffer::zeros(metal_device, 10);
    let connection_count = GpuBuffer::zeros(metal_device, 10);
    let weight_sum_fixed = GpuBuffer::zeros(metal_device, 10);

    let command_buffer = device.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();

    let reset_pipeline = kernels.get("reset_neuron_stats").unwrap();
    pop.encode_reset_neuron_stats(encoder, reset_pipeline, &connection_count, &weight_sum_fixed);

    let dp_pipeline = kernels.get("compute_death_pressure").unwrap();
    pop.encode_compute_death_pressure(
        encoder,
        dp_pipeline,
        &traces,
        &syn_pre,
        &syn_post,
        &syn_weights,
        &syn_active,
        &death_pressure,
        &connection_count,
        &weight_sum_fixed,
        3,
        0.5,  // activity threshold — all neurons are above 5.0 >> 0.5
        0.3,
    );

    let fp_pipeline = kernels.get("finalize_death_pressure").unwrap();
    pop.encode_finalize_death_pressure(
        encoder,
        fp_pipeline,
        &traces,
        &connection_count,
        &weight_sum_fixed,
        &death_pressure,
        0.5,
        0.3,
        3.0,
        0,    // combination_mode: 0=max(weak,few)
    );

    encoder.end_encoding();
    command_buffer.commit();
    command_buffer.wait_until_completed();

    let pressures = death_pressure.read();
    for (i, &p) in pressures.iter().enumerate() {
        assert_eq!(
            p, 0.0,
            "Active neuron {} should have zero death pressure, got {}",
            i, p
        );
    }
}

// ============================================================================
// Grid stats reset to zero
// ============================================================================

#[test]
fn grid_stats_reset_to_zero() {
    let (device, kernels) = make_device_and_kernels();
    let config = make_pop_config("ng_pop", 50);
    let pop = GpuPopulation::new_with_neurogenesis(&device, &config, 50);

    // Write non-zero values to grid buffers
    let grid_activity = pop.ng_grid_activity.as_ref().unwrap();
    let grid_count = pop.ng_grid_count.as_ref().unwrap();
    grid_activity.fill(999);
    grid_count.fill(42);

    // Reset — use MAX_GRID_SIZE to zero all entries in the buffer
    let command_buffer = device.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    let reset_pipeline = kernels.get("reset_grid_stats").unwrap();
    pop.encode_reset_grid_stats(encoder, reset_pipeline, brain_gpu::MAX_GRID_SIZE as u32);
    encoder.end_encoding();
    command_buffer.commit();
    command_buffer.wait_until_completed();

    // Verify all zeros
    let activities = grid_activity.read();
    let counts = grid_count.read();
    assert!(
        activities.iter().all(|&a| a == 0),
        "Grid activity should be all zeros after reset"
    );
    assert!(
        counts.iter().all(|&c| c == 0),
        "Grid count should be all zeros after reset"
    );
}
