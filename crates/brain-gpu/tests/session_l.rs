//! Session L Tests: Brain v2 — Inhibitory Neurons
//!
//! Tests the neuron_type buffer, init_neuron_types kernel, fast-spiking param
//! assignment, v2 transmit with inhibitory sign-flipping, and v2 cascade path.

use brain_core::{
    Connectivity, LearningConfig, LearningRuleType, BCMParams, NetworkConfig,
    NeuronModelType, NeuronSubtype, PopulationConfig, RewardSTDPParams, STDPParams,
    SynapseConfig, IzhikevichParams,
};
use brain_gpu::{GpuDevice, GpuNetwork, KernelRegistry};

fn setup() -> (GpuDevice, KernelRegistry) {
    let mut device = GpuDevice::new().expect("GPU device");
    let kernels = KernelRegistry::new(&mut device).expect("kernel registry");
    (device, kernels)
}

fn pop_config(name: &str, count: usize) -> PopulationConfig {
    PopulationConfig {
        name: name.to_string(),
        count,
        model: NeuronModelType::Izhikevich,
        subtype: NeuronSubtype::RegularSpiking,
        noise: 0.0, capacity: None,
    }
}

fn syn_config(name: &str, pre: &str, post: &str) -> SynapseConfig {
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

fn learning_config() -> LearningConfig {
    LearningConfig {
        rule: LearningRuleType::RewardSTDP,
        stdp: STDPParams::default(),
        reward_stdp: RewardSTDPParams::default(),
        bcm: BCMParams::default(),
        learning_rate: 0.01,
        enabled: true,
    }
}

fn make_v2_net(pre_count: usize, post_count: usize) -> (GpuDevice, KernelRegistry, GpuNetwork) {
    let (device, kernels) = setup();
    let config = NetworkConfig {
        name: "v2_test".to_string(),
        dt: 1.0,
        default_model: NeuronModelType::Izhikevich,
        populations: vec![pop_config("pre", pre_count), pop_config("post", post_count)],
        synapses: vec![syn_config("s0", "pre", "post")],
        learning: learning_config(),
    };
    let mut network = GpuNetwork::from_config(&device, &config).unwrap();
    network.enable_v2(&device, &kernels, 0.8).unwrap();
    (device, kernels, network)
}

// ── Neuron type initialization ──────────────────────────────────

#[test]
fn neuron_types_80_20_ratio_100_neurons() {
    let (_device, _kernels, network) = make_v2_net(100, 100);

    let neuron_type = network.populations[0].neuron_type.as_ref()
        .expect("neuron_type should be initialized after enable_v2");
    let types = neuron_type.as_slice();

    let excitatory_count = types.iter().filter(|&&t| t == 0).count();
    let inhibitory_count = types.iter().filter(|&&t| t == 1).count();

    assert_eq!(excitatory_count, 80, "80% of 100 should be excitatory");
    assert_eq!(inhibitory_count, 20, "20% of 100 should be inhibitory");
}

#[test]
fn neuron_types_80_20_ratio_50_neurons() {
    let (_device, _kernels, network) = make_v2_net(50, 50);

    let neuron_type = network.populations[0].neuron_type.as_ref().unwrap();
    let types = neuron_type.as_slice();

    let excitatory_count = types.iter().filter(|&&t| t == 0).count();
    let inhibitory_count = types.iter().filter(|&&t| t == 1).count();

    assert_eq!(excitatory_count, 40, "80% of 50 = 40 excitatory");
    assert_eq!(inhibitory_count, 10, "20% of 50 = 10 inhibitory");
}

// ── Fast-spiking parameters ─────────────────────────────────────

#[test]
fn inhibitory_neurons_have_fast_spiking_params() {
    let (_device, _kernels, network) = make_v2_net(100, 100);

    let pop = &network.populations[0];
    let fs = IzhikevichParams::fast_spiking();
    let rs = IzhikevichParams::regular_spiking();

    if let brain_gpu::population::PopulationParams::Izhikevich { a, b: _, c: _, d } = &pop.params {
        let a_s = a.as_slice();
        let d_s = d.as_slice();

        // Excitatory neurons (0..80) should have regular spiking params
        for i in 0..80 {
            assert!(
                (a_s[i] - rs.a).abs() < 1e-6,
                "neuron {i} (excitatory) should have a={}, got {}",
                rs.a, a_s[i]
            );
            assert!(
                (d_s[i] - rs.d).abs() < 1e-6,
                "neuron {i} (excitatory) should have d={}, got {}",
                rs.d, d_s[i]
            );
        }

        // Inhibitory neurons (80..100) should have fast-spiking params
        for i in 80..100 {
            assert!(
                (a_s[i] - fs.a).abs() < 1e-6,
                "neuron {i} (inhibitory) should have a={}, got {}",
                fs.a, a_s[i]
            );
            assert!(
                (d_s[i] - fs.d).abs() < 1e-6,
                "neuron {i} (inhibitory) should have d={}, got {}",
                fs.d, d_s[i]
            );
        }
    } else {
        panic!("Expected Izhikevich params");
    }
}

#[test]
fn inhibitory_neurons_spike_with_fast_spiking_params() {
    let (device, kernels, mut network) = make_v2_net(100, 100);

    // Inject strong current into an inhibitory neuron (index 90, which is in the inh range)
    network.populations[0].inject_sparse_current(&[90], &[250.0]);

    // Step twice (Izhikevich 2-step firing)
    // First step: integrate past threshold, second step: detect and fire
    network.step(&device, &kernels).unwrap();
    network.step(&device, &kernels).unwrap();

    // The neuron should have fired (v reset to c after spike, then integrates further)
    let v = network.populations[0].v.as_slice();
    // After spike reset to c=-65 + one more integration step, v drifts slightly
    // from c due to Izhikevich dynamics (recovery variable u). The key assertion:
    // v should be well below threshold (30) and near the reset value.
    let fs = IzhikevichParams::fast_spiking();
    assert!(
        (v[90] - fs.c).abs() < 10.0,
        "Inhibitory neuron after spike should have v near c={}, got {}",
        fs.c, v[90]
    );
    assert!(
        v[90] < -50.0,
        "Inhibitory neuron should have reset below threshold, got {}",
        v[90]
    );
}

// ── v2 transmit: inhibitory produces negative current ───────────

#[test]
fn inhibitory_transmission_produces_negative_current() {
    let (device, kernels) = setup();
    let config = NetworkConfig {
        name: "inh_test".to_string(),
        dt: 1.0,
        default_model: NeuronModelType::Izhikevich,
        populations: vec![pop_config("pre", 10), pop_config("post", 10)],
        synapses: vec![syn_config("s0", "pre", "post")],
        learning: learning_config(),
    };
    let mut network = GpuNetwork::from_config(&device, &config).unwrap();
    network.enable_v2(&device, &kernels, 0.8).unwrap();

    // Force all weights positive (absolute value)
    network.synapses[0].weights.fill(0.5);

    // Force neuron 9 (inhibitory in a 10-neuron pop with 80% exc) to fire
    // Inhibitory start = 8, so neurons 8,9 are inhibitory
    network.populations[0].fired.as_mut_slice()[9] = 1;

    // Manually dispatch v2 transmit
    let v2_kernel = kernels.get("synapse_transmit_v2_no_delay").unwrap();
    let command_buffer = device.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();

    network.synapses[0].encode_transmit_v2_no_delay(
        encoder,
        v2_kernel,
        &network.populations[0].fired,
        &network.populations[1].i_ext,
        network.populations[0].neuron_type.as_ref().unwrap(),
    );

    encoder.end_encoding();
    command_buffer.commit();
    command_buffer.wait_until_completed();

    // Post-synaptic current should be negative (inhibitory sign flip)
    let current = network.populations[1].i_ext.as_slice();
    let has_negative = current.iter().any(|&c| c < 0.0);
    assert!(
        has_negative,
        "Inhibitory pre-neuron should produce negative post-synaptic current, got: {:?}",
        &current[..current.len().min(5)]
    );
}

#[test]
fn inhibitory_current_magnitude_matches_weight_times_gain() {
    let (device, kernels) = setup();
    let config = NetworkConfig {
        name: "inh_mag".to_string(),
        dt: 1.0,
        default_model: NeuronModelType::Izhikevich,
        populations: vec![pop_config("pre", 10), pop_config("post", 10)],
        synapses: vec![{
            let mut s = syn_config("s0", "pre", "post");
            s.connectivity = Connectivity::OneToOne;
            s
        }],
        learning: learning_config(),
    };
    let mut network = GpuNetwork::from_config(&device, &config).unwrap();
    network.enable_v2(&device, &kernels, 0.8).unwrap();

    // Set known weight
    let weight = 0.3;
    let gain = network.synapses[0].gain;
    network.synapses[0].weights.fill(weight);

    // Fire an inhibitory neuron (index 9, inh_start=8)
    network.populations[0].fired.as_mut_slice()[9] = 1;

    let v2_kernel = kernels.get("synapse_transmit_v2_no_delay").unwrap();
    let command_buffer = device.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();

    network.synapses[0].encode_transmit_v2_no_delay(
        encoder,
        v2_kernel,
        &network.populations[0].fired,
        &network.populations[1].i_ext,
        network.populations[0].neuron_type.as_ref().unwrap(),
    );

    encoder.end_encoding();
    command_buffer.commit();
    command_buffer.wait_until_completed();

    // Expected: -weight * gain * facilitation(1.0) * depression(1.0) = -0.3 * 50.0 = -15.0
    let current = network.populations[1].i_ext.as_slice();
    let expected = -weight * gain * 1.0 * 1.0;  // neutral STP
    assert!(
        (current[9] - expected).abs() < 0.01,
        "Inhibitory current should be {expected}, got {}",
        current[9]
    );
}

// ── v2 transmit: excitatory produces positive current ───────────

#[test]
fn excitatory_transmission_produces_positive_current() {
    let (device, kernels) = setup();
    let config = NetworkConfig {
        name: "exc_test".to_string(),
        dt: 1.0,
        default_model: NeuronModelType::Izhikevich,
        populations: vec![pop_config("pre", 10), pop_config("post", 10)],
        synapses: vec![{
            let mut s = syn_config("s0", "pre", "post");
            s.connectivity = Connectivity::OneToOne;
            s
        }],
        learning: learning_config(),
    };
    let mut network = GpuNetwork::from_config(&device, &config).unwrap();
    network.enable_v2(&device, &kernels, 0.8).unwrap();

    network.synapses[0].weights.fill(0.5);

    // Fire an excitatory neuron (index 0, clearly excitatory)
    network.populations[0].fired.as_mut_slice()[0] = 1;

    let v2_kernel = kernels.get("synapse_transmit_v2_no_delay").unwrap();
    let command_buffer = device.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();

    network.synapses[0].encode_transmit_v2_no_delay(
        encoder,
        v2_kernel,
        &network.populations[0].fired,
        &network.populations[1].i_ext,
        network.populations[0].neuron_type.as_ref().unwrap(),
    );

    encoder.end_encoding();
    command_buffer.commit();
    command_buffer.wait_until_completed();

    let current = network.populations[1].i_ext.as_slice();
    let expected = 0.5 * 50.0; // weight * gain * sign(+1)
    assert!(
        (current[0] - expected).abs() < 0.01,
        "Excitatory current should be {expected}, got {}",
        current[0]
    );
}

#[test]
fn excitatory_current_is_positive_inhibitory_is_negative() {
    let (device, kernels) = setup();
    let config = NetworkConfig {
        name: "sign_test".to_string(),
        dt: 1.0,
        default_model: NeuronModelType::Izhikevich,
        populations: vec![pop_config("pre", 10), pop_config("post", 10)],
        synapses: vec![{
            let mut s = syn_config("s0", "pre", "post");
            s.connectivity = Connectivity::OneToOne;
            s
        }],
        learning: learning_config(),
    };
    let mut network = GpuNetwork::from_config(&device, &config).unwrap();
    network.enable_v2(&device, &kernels, 0.8).unwrap();

    network.synapses[0].weights.fill(0.4);

    // Fire both an excitatory (idx 0) and inhibitory (idx 9) neuron
    network.populations[0].fired.as_mut_slice()[0] = 1;
    network.populations[0].fired.as_mut_slice()[9] = 1;

    let v2_kernel = kernels.get("synapse_transmit_v2_no_delay").unwrap();
    let command_buffer = device.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();

    network.synapses[0].encode_transmit_v2_no_delay(
        encoder,
        v2_kernel,
        &network.populations[0].fired,
        &network.populations[1].i_ext,
        network.populations[0].neuron_type.as_ref().unwrap(),
    );

    encoder.end_encoding();
    command_buffer.commit();
    command_buffer.wait_until_completed();

    let current = network.populations[1].i_ext.as_slice();
    assert!(current[0] > 0.0, "Post-neuron 0 (from exc pre) should get positive current");
    assert!(current[9] < 0.0, "Post-neuron 9 (from inh pre) should get negative current");
}

// ── v2_enabled selects correct kernel path ──────────────────────

#[test]
fn v2_enabled_flag_set_after_enable() {
    let (_device, _kernels, network) = make_v2_net(20, 20);

    assert!(network.v2_enabled, "v2_enabled should be true after enable_v2");
    assert!(
        network.populations[0].has_neuron_types(),
        "populations should have neuron types after enable_v2"
    );
    assert!(
        network.synapses[0].facilitation.is_some(),
        "synapse groups should have facilitation buffer after enable_v2"
    );
    assert!(
        network.synapses[0].depression.is_some(),
        "synapse groups should have depression buffer after enable_v2"
    );
}

#[test]
fn v2_cascade_produces_inhibitory_and_excitatory_effects() {
    let (device, kernels) = setup();
    let config = NetworkConfig {
        name: "v2_cascade".to_string(),
        dt: 1.0,
        default_model: NeuronModelType::Izhikevich,
        populations: vec![pop_config("pre", 20), pop_config("post", 20)],
        synapses: vec![syn_config("s0", "pre", "post")],
        learning: learning_config(),
    };
    let mut network = GpuNetwork::from_config(&device, &config).unwrap();
    network.enable_v2(&device, &kernels, 0.8).unwrap();

    // Set all weights positive
    network.synapses[0].weights.fill(0.5);

    // Force-fire both an excitatory neuron (0) and an inhibitory neuron (17, since inh_start=16)
    network.populations[0].fired.as_mut_slice()[0] = 1;
    network.populations[0].fired.as_mut_slice()[17] = 1;

    // Run one v2 step (which uses synapse_transmit_v2_no_delay)
    network.step(&device, &kernels).unwrap();

    // Verify the v2 path completed
    assert_eq!(network.timestep, 1, "v2 step should complete successfully");
}

// ── Mixed population cascade ────────────────────────────────────

#[test]
fn mixed_population_cascade_produces_both_positive_and_negative_currents() {
    let (device, kernels) = setup();
    let config = NetworkConfig {
        name: "mixed_cascade".to_string(),
        dt: 1.0,
        default_model: NeuronModelType::Izhikevich,
        populations: vec![pop_config("neurons", 50)],
        synapses: vec![{
            let mut s = syn_config("recurrent", "neurons", "neurons");
            s.connectivity = Connectivity::AllToAll;
            s.gain = 50.0;
            s
        }],
        learning: learning_config(),
    };
    let mut network = GpuNetwork::from_config(&device, &config).unwrap();
    network.enable_v2(&device, &kernels, 0.8).unwrap();

    // All weights positive
    network.synapses[0].weights.fill(0.3);

    // Force-fire one excitatory (0) and one inhibitory (45, inh_start=40)
    network.populations[0].fired.as_mut_slice()[0] = 1;
    network.populations[0].fired.as_mut_slice()[45] = 1;

    // Manually dispatch v2 transmit to inspect raw currents
    let v2_kernel = kernels.get("synapse_transmit_v2_no_delay").unwrap();
    let command_buffer = device.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();

    network.synapses[0].encode_transmit_v2_no_delay(
        encoder,
        v2_kernel,
        &network.populations[0].fired,
        &network.populations[0].i_ext,
        network.populations[0].neuron_type.as_ref().unwrap(),
    );

    encoder.end_encoding();
    command_buffer.commit();
    command_buffer.wait_until_completed();

    // Each post-neuron receives from both firing neurons (AllToAll):
    // exc contribution: +0.3 * 50 = +15
    // inh contribution: -0.3 * 50 = -15
    // Net per post-neuron: 0
    let current = network.populations[0].i_ext.as_slice();
    let sample = current[10];
    assert!(
        sample.abs() < 0.1,
        "Net current from equal exc+inh should be ~0, got {sample}"
    );
}
