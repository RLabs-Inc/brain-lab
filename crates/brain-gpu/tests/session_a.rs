//! Session A Tests: Foundation — Shaders + Core Types + Cascade
//!
//! Tests GPU device initialization, shader compilation, population positions,
//! cascade mechanics, and the corrected cascade order.

use brain_gpu::{GpuDevice, KernelRegistry, GpuPopulation, GpuNetwork};
use brain_core::{
    PopulationConfig, NeuronModelType, NeuronSubtype, NetworkConfig,
    LearningConfig, LearningRuleType, STDPParams, RewardSTDPParams, BCMParams,
    SynapseConfig, Connectivity,
};
use brain_gpu::network::Injection;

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

fn make_simple_network_config() -> NetworkConfig {
    NetworkConfig {
        name: "test_net".to_string(),
        dt: 1.0,
        default_model: NeuronModelType::Izhikevich,
        populations: vec![
            make_pop_config("input", 100),
            make_pop_config("output", 50),
        ],
        synapses: vec![SynapseConfig {
            name: "input_to_output".to_string(),
            pre_population: "input".to_string(),
            post_population: "output".to_string(),
            connectivity: Connectivity::Random { probability: 0.1 },
            synapse_type: brain_core::SynapseType::Current,
            initial_weight: 0.5,
            weight_bounds: None,
            delay: 0,
            gain: 50.0,
            plastic: true,
        }],
        learning: LearningConfig {
            rule: LearningRuleType::RewardSTDP,
            stdp: STDPParams::default(),
            reward_stdp: RewardSTDPParams::default(),
            bcm: BCMParams::default(),
            learning_rate: 0.01,
            enabled: true,
        },
    }
}

// ============================================================================
// GPU Device + Shader Compilation Tests
// ============================================================================

#[test]
fn gpu_device_initializes() {
    let device = GpuDevice::new();
    assert!(device.is_ok(), "Metal GPU must be available for tests");
}

#[test]
fn all_shaders_compile() {
    let (_device, kernels) = make_device_and_kernels();
    // Verify we have a substantial number of kernels registered
    let kernel_list = kernels.list();
    assert!(
        kernel_list.len() >= 9,
        "Expected at least 9 kernels, got {}",
        kernel_list.len()
    );
}

#[test]
fn v1_kernels_registered() {
    let (_, kernels) = make_device_and_kernels();
    assert!(kernels.has("izhikevich_tick"), "izhikevich_tick missing");
    assert!(kernels.has("lif_tick"), "lif_tick missing");
    assert!(kernels.has("synapse_transmit"), "synapse_transmit missing");
    assert!(kernels.has("reset_current"), "reset_current missing");
    assert!(kernels.has("update_traces"), "update_traces missing");
    assert!(kernels.has("stdp_update"), "stdp_update missing");
    assert!(kernels.has("apply_reward"), "apply_reward missing");
}

#[test]
fn v2_neuron_kernels_registered() {
    let (_, kernels) = make_device_and_kernels();
    assert!(kernels.has("izhikevich_tick_v2"), "izhikevich_tick_v2 missing");
}

#[test]
fn v2_synapse_kernels_registered() {
    let (_, kernels) = make_device_and_kernels();
    assert!(kernels.has("synapse_transmit_v2"), "synapse_transmit_v2 missing");
    assert!(kernels.has("synapse_transmit_v2_no_delay"), "synapse_transmit_v2_no_delay missing");
    assert!(kernels.has("update_spike_history"), "update_spike_history missing");
    assert!(kernels.has("init_spike_history"), "init_spike_history missing");
    assert!(kernels.has("init_neuron_types"), "init_neuron_types missing");
    assert!(kernels.has("compute_delay_from_distance"), "compute_delay_from_distance missing");
}

#[test]
fn structural_plasticity_kernels_registered() {
    let (_, kernels) = make_device_and_kernels();
    assert!(kernels.has("prune_synapses"), "prune_synapses missing");
    assert!(kernels.has("grow_synapses"), "grow_synapses missing");
    assert!(kernels.has("build_weight_histogram"), "build_weight_histogram missing");
    assert!(kernels.has("prune_synapses_batched"), "prune_synapses_batched missing");
    assert!(kernels.has("grow_synapses_batched"), "grow_synapses_batched missing");
}

#[test]
fn stp_kernels_registered() {
    let (_, kernels) = make_device_and_kernels();
    assert!(kernels.has("stp_update"), "stp_update missing");
    assert!(kernels.has("stp_init"), "stp_init missing");
}

#[test]
fn gap_junction_kernels_registered() {
    let (_, kernels) = make_device_and_kernels();
    assert!(kernels.has("gap_junction_transmit"), "gap_junction_transmit missing");
    assert!(kernels.has("gap_junction_plasticity"), "gap_junction_plasticity missing");
    assert!(kernels.has("gap_junction_init"), "gap_junction_init missing");
}

#[test]
fn neurogenesis_kernels_registered() {
    let (_, kernels) = make_device_and_kernels();
    assert!(kernels.has("compute_regional_activity"), "compute_regional_activity missing");
    assert!(kernels.has("compute_birth_pressure"), "compute_birth_pressure missing");
    assert!(kernels.has("birth_neurons"), "birth_neurons missing");
    assert!(kernels.has("kill_neurons"), "kill_neurons missing");
    assert!(kernels.has("disconnect_dead"), "disconnect_dead missing");
    assert!(kernels.has("wire_newborn"), "wire_newborn missing");
    assert!(kernels.has("count_alive"), "count_alive missing");
}

#[test]
fn measurement_kernels_registered() {
    let (_, kernels) = make_device_and_kernels();
    assert!(kernels.has("find_max_trace"), "find_max_trace missing");
    assert!(kernels.has("sum_target_traces"), "sum_target_traces missing");
    assert!(kernels.has("sum_other_traces"), "sum_other_traces missing");
    assert!(kernels.has("compute_differential_score"), "compute_differential_score missing");
    assert!(kernels.has("apply_multi_chemical_reward"), "apply_multi_chemical_reward missing");
}

// ============================================================================
// Population with 3D Positions Tests
// ============================================================================

#[test]
fn population_without_positions() {
    let (device, _) = make_device_and_kernels();
    let config = make_pop_config("test", 100);
    let pop = GpuPopulation::new(&device, &config);
    assert!(!pop.has_positions());
    assert!(pop.pos_x.is_none());
    assert!(pop.pos_y.is_none());
    assert!(pop.pos_z.is_none());
}

#[test]
fn population_with_positions() {
    let (device, _) = make_device_and_kernels();
    let config = make_pop_config("test", 100);
    let pop = GpuPopulation::new_with_positions(&device, &config);
    assert!(pop.has_positions());
    assert!(pop.pos_x.is_some());
    assert!(pop.pos_y.is_some());
    assert!(pop.pos_z.is_some());
}

#[test]
fn positions_in_unit_cube() {
    let (device, _) = make_device_and_kernels();
    let config = make_pop_config("test", 500);
    let pop = GpuPopulation::new_with_positions(&device, &config);

    let x = pop.pos_x.as_ref().unwrap().read();
    let y = pop.pos_y.as_ref().unwrap().read();
    let z = pop.pos_z.as_ref().unwrap().read();

    assert_eq!(x.len(), 500);
    assert_eq!(y.len(), 500);
    assert_eq!(z.len(), 500);

    for i in 0..500 {
        assert!(x[i] >= 0.0 && x[i] <= 1.0, "x[{}] = {} out of [0,1]", i, x[i]);
        assert!(y[i] >= 0.0 && y[i] <= 1.0, "y[{}] = {} out of [0,1]", i, y[i]);
        assert!(z[i] >= 0.0 && z[i] <= 1.0, "z[{}] = {} out of [0,1]", i, z[i]);
    }
}

// ============================================================================
// Cascade Mechanics Tests
// ============================================================================

#[test]
fn cascade_single_wave_no_input() {
    let (device, kernels) = make_device_and_kernels();
    let config = make_simple_network_config();
    let mut network = GpuNetwork::from_config(&device, &config).unwrap();

    // No input → no spikes → cascade should stop after 1 wave
    let result = network.cascade(&device, &kernels, 5).unwrap();
    assert_eq!(result.waves, 1, "Should stop after 1 wave with no input");
    assert_eq!(result.total_spikes, 0, "No spikes without input");
    assert_eq!(result.firing_rate, 0.0);
}

#[test]
fn cascade_with_input_produces_spikes() {
    let (device, kernels) = make_device_and_kernels();
    let config = make_simple_network_config();
    let mut network = GpuNetwork::from_config(&device, &config).unwrap();

    // Inject strong current to input neurons (250 = reliable single-timestep firing)
    let input_indices: Vec<u32> = (0..50).collect();
    let input_currents: Vec<f32> = vec![250.0; 50];

    let result = network.inject_and_cascade(
        &device,
        &kernels,
        &[Injection {
            pop_idx: 0,
            neuron_indices: input_indices,
            currents: input_currents,
        }],
        5,
    ).unwrap();

    assert!(result.total_spikes > 0, "Should produce spikes with strong input");
    assert!(result.waves >= 1, "Should run at least 1 wave");
}

#[test]
fn cascade_max_waves_limit() {
    let (device, kernels) = make_device_and_kernels();
    let config = make_simple_network_config();
    let mut network = GpuNetwork::from_config(&device, &config).unwrap();

    // Inject strong current — should produce multi-wave activity
    let input_indices: Vec<u32> = (0..100).collect();
    let input_currents: Vec<f32> = vec![250.0; 100];

    let result = network.inject_and_cascade(
        &device,
        &kernels,
        &[Injection {
            pop_idx: 0,
            neuron_indices: input_indices,
            currents: input_currents,
        }],
        3,  // limit to 3 waves
    ).unwrap();

    assert!(result.waves <= 3, "Should not exceed max_waves");
}

#[test]
fn cascade_quiescence_detection() {
    let (device, kernels) = make_device_and_kernels();
    let config = make_simple_network_config();
    let mut network = GpuNetwork::from_config(&device, &config).unwrap();

    // Run cascade with no input — should reach quiescence quickly
    let result = network.cascade(&device, &kernels, 10).unwrap();
    assert!(result.waves < 10, "Should reach quiescence before max_waves");
}

#[test]
fn cascade_result_firing_rate() {
    let (device, kernels) = make_device_and_kernels();
    let config = make_simple_network_config();
    let mut network = GpuNetwork::from_config(&device, &config).unwrap();

    let result = network.cascade(&device, &kernels, 1).unwrap();
    // No input → 0 spikes → 0 firing rate
    assert_eq!(result.firing_rate, 0.0);
}

#[test]
fn inject_and_cascade_invalid_pop_idx() {
    let (device, kernels) = make_device_and_kernels();
    let config = make_simple_network_config();
    let mut network = GpuNetwork::from_config(&device, &config).unwrap();

    let result = network.inject_and_cascade(
        &device,
        &kernels,
        &[Injection {
            pop_idx: 99,  // invalid
            neuron_indices: vec![0],
            currents: vec![250.0],
        }],
        5,
    );

    assert!(result.is_err(), "Should error on invalid population index");
}

// ============================================================================
// CascadeResult correctness
// ============================================================================

#[test]
fn cascade_result_wave_count_matches_activity() {
    let (device, kernels) = make_device_and_kernels();
    let config = make_simple_network_config();
    let mut network = GpuNetwork::from_config(&device, &config).unwrap();

    // Inject strong current → should produce multi-wave activity
    let result = network.inject_and_cascade(
        &device,
        &kernels,
        &[Injection {
            pop_idx: 0,
            neuron_indices: (0..100).collect(),
            currents: vec![250.0; 100],
        }],
        5,
    ).unwrap();

    // Waves should be >= 2 (wave 0 integrates, wave 1 fires)
    assert!(result.waves >= 2, "Expected >= 2 waves, got {}", result.waves);
    // Total spikes should match the input neurons that fired
    assert!(result.total_spikes > 0, "Should have spikes");
}

#[test]
fn cascade_firing_rate_nonzero_with_input() {
    let (device, kernels) = make_device_and_kernels();
    let config = make_simple_network_config();
    let mut network = GpuNetwork::from_config(&device, &config).unwrap();

    let result = network.inject_and_cascade(
        &device,
        &kernels,
        &[Injection {
            pop_idx: 0,
            neuron_indices: (0..50).collect(),
            currents: vec![250.0; 50],
        }],
        5,
    ).unwrap();

    // firing_rate = total_spikes / total_neurons / waves
    assert!(result.firing_rate > 0.0, "Firing rate should be nonzero with input");
    assert!(result.firing_rate <= 1.0, "Firing rate should not exceed 1.0");
}

#[test]
fn cascade_quiescence_after_burst() {
    let (device, kernels) = make_device_and_kernels();
    let config = make_simple_network_config();
    let mut network = GpuNetwork::from_config(&device, &config).unwrap();

    // Inject moderate current to just a few neurons (activity should die quickly)
    let result = network.inject_and_cascade(
        &device,
        &kernels,
        &[Injection {
            pop_idx: 0,
            neuron_indices: (0..10).collect(),
            currents: vec![250.0; 10],
        }],
        10,
    ).unwrap();

    // Should reach quiescence before 10 waves (small input dies out)
    assert!(result.waves < 10, "Should reach quiescence, used {} waves", result.waves);
    assert!(result.total_spikes > 0, "Should still have some spikes");
}

// ============================================================================
// inject_and_cascade current preservation tests
// ============================================================================

#[test]
fn inject_and_cascade_preserves_current_first_wave() {
    let (device, kernels) = make_device_and_kernels();
    let config = make_simple_network_config();
    let mut network = GpuNetwork::from_config(&device, &config).unwrap();

    // Inject current and run 1 wave only (force max_waves=2 for min_waves guarantee)
    let result = network.inject_and_cascade(
        &device,
        &kernels,
        &[Injection {
            pop_idx: 0,
            neuron_indices: (0..50).collect(),
            currents: vec![250.0; 50],
        }],
        2,
    ).unwrap();

    // The injected current was preserved (not reset) on wave 0, so neurons
    // should have integrated it. On wave 1, the Izhikevich model detects
    // v>=30 and fires. This proves the current survived the first wave.
    assert!(result.total_spikes > 0,
        "Injected current must be preserved on first wave for neurons to fire");
}

#[test]
fn inject_and_cascade_multiple_populations() {
    let (device, kernels) = make_device_and_kernels();
    let config = make_simple_network_config();
    let mut network = GpuNetwork::from_config(&device, &config).unwrap();

    // Inject into both populations simultaneously
    let result = network.inject_and_cascade(
        &device,
        &kernels,
        &[
            Injection {
                pop_idx: 0,
                neuron_indices: (0..20).collect(),
                currents: vec![250.0; 20],
            },
            Injection {
                pop_idx: 1,
                neuron_indices: (0..10).collect(),
                currents: vec![250.0; 10],
            },
        ],
        5,
    ).unwrap();

    // Both populations received current → should have spikes from both
    assert!(result.total_spikes > 0, "Should produce spikes from multiple injections");
}

#[test]
fn inject_and_cascade_resets_current_on_subsequent_waves() {
    let (device, kernels) = make_device_and_kernels();
    let config = make_simple_network_config();
    let mut network = GpuNetwork::from_config(&device, &config).unwrap();

    // Run inject_and_cascade with enough waves for activity to die
    let _result = network.inject_and_cascade(
        &device,
        &kernels,
        &[Injection {
            pop_idx: 0,
            neuron_indices: (0..50).collect(),
            currents: vec![250.0; 50],
        }],
        5,
    ).unwrap();

    // After cascade completes, i_ext should be zero (subsequent waves reset it)
    let i_ext = network.populations[0].i_ext.read();
    let max_residual = i_ext.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
    // Synaptic transmission can add small currents, but original 250.0 should be gone
    assert!(
        max_residual < 100.0,
        "Subsequent waves should reset current, max residual: {}",
        max_residual
    );
}

// ============================================================================
// Step order verification (reset BEFORE transmit)
// ============================================================================

#[test]
fn step_resets_currents_before_transmit() {
    let (device, kernels) = make_device_and_kernels();
    let config = make_simple_network_config();
    let mut network = GpuNetwork::from_config(&device, &config).unwrap();

    // Inject current manually
    network.populations[0].inject_current(250.0);

    // After step(), the current should have been used (neurons integrated)
    // then reset for the next step
    network.step(&device, &kernels).unwrap();

    // Run another step - without injection, should have no residual current
    network.step(&device, &kernels).unwrap();

    // Check i_ext is zeroed (reset happened before transmit in second step)
    let i_ext = network.populations[0].i_ext.read();
    let max_current = i_ext.iter().cloned().fold(0.0f32, f32::max);
    // After reset+transmit with no spikes, current should be ~0
    // (only synaptic current from any remaining spikes)
    // This verifies reset happens before transmit
    assert!(
        max_current < 1.0,
        "Residual current too high ({}) — reset may not be happening before transmit",
        max_current
    );
}

#[test]
fn network_timestep_increments() {
    let (device, kernels) = make_device_and_kernels();
    let config = make_simple_network_config();
    let mut network = GpuNetwork::from_config(&device, &config).unwrap();

    assert_eq!(network.timestep, 0);
    network.step(&device, &kernels).unwrap();
    assert_eq!(network.timestep, 1);

    network.cascade(&device, &kernels, 3).unwrap();
    // After cascade of up to 3 waves, timestep should have advanced
    assert!(network.timestep > 1);
}

#[test]
fn network_reset_clears_state() {
    let (device, kernels) = make_device_and_kernels();
    let config = make_simple_network_config();
    let mut network = GpuNetwork::from_config(&device, &config).unwrap();

    // Run some steps
    network.populations[0].inject_current(250.0);
    network.step(&device, &kernels).unwrap();
    network.send_reward(1.0);

    // Reset
    network.reset();
    assert_eq!(network.timestep, 0);
    assert_eq!(network.get_reward(), 0.0);
}
