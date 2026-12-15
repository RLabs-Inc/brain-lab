//! Session M Tests: Brain v2 — Short-Term Plasticity (Tsodyks-Markram)
//!
//! Tests the STP init/update kernels, facilitation/depression dynamics,
//! effective weight modulation, and recovery toward baseline.

use brain_core::{
    Connectivity, LearningConfig, LearningRuleType, BCMParams, NetworkConfig,
    NeuronModelType, NeuronSubtype, PopulationConfig, RewardSTDPParams, STDPParams,
    SynapseConfig,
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

/// Create a v2 + STP-enabled network with default Tsodyks-Markram params
fn make_stp_net(pre_count: usize, post_count: usize) -> (GpuDevice, KernelRegistry, GpuNetwork) {
    let (device, kernels) = setup();
    let config = NetworkConfig {
        name: "stp_test".to_string(),
        dt: 1.0,
        default_model: NeuronModelType::Izhikevich,
        populations: vec![pop_config("pre", pre_count), pop_config("post", post_count)],
        synapses: vec![syn_config("s0", "pre", "post")],
        learning: learning_config(),
    };
    let mut network = GpuNetwork::from_config(&device, &config).unwrap();
    network.enable_v2(&device, &kernels, 0.8).unwrap();
    network.enable_stp(&device, &kernels, 1500.0, 200.0, 0.2).unwrap();
    (device, kernels, network)
}

// ── STP initialization ──────────────────────────────────────────

#[test]
fn stp_init_facilitation_equals_u_base() {
    let (_device, _kernels, network) = make_stp_net(20, 20);

    let facilitation = network.synapses[0].facilitation.as_ref()
        .expect("facilitation buffer should exist after enable_stp");
    let f = facilitation.as_slice();

    // After stp_init, facilitation should be U_base = 0.2
    for (i, &val) in f.iter().enumerate() {
        assert!(
            (val - 0.2).abs() < 1e-6,
            "facilitation[{i}] should be U_base=0.2, got {val}"
        );
    }
}

#[test]
fn stp_init_depression_equals_one() {
    let (_device, _kernels, network) = make_stp_net(20, 20);

    let depression = network.synapses[0].depression.as_ref()
        .expect("depression buffer should exist after enable_stp");
    let d = depression.as_slice();

    // After stp_init, depression should be 1.0 (full resources)
    for (i, &val) in d.iter().enumerate() {
        assert!(
            (val - 1.0).abs() < 1e-6,
            "depression[{i}] should be 1.0, got {val}"
        );
    }
}

// ── Facilitation increases on spike ─────────────────────────────

#[test]
fn facilitation_increases_on_pre_spike() {
    let (device, kernels, network) = make_stp_net(10, 10);

    // Record initial facilitation (should be U_base = 0.2)
    let f_before = network.synapses[0].facilitation.as_ref().unwrap().as_slice()[0];
    assert!((f_before - 0.2).abs() < 1e-6);

    // Force neuron 0 to fire
    network.populations[0].fired.as_mut_slice()[0] = 1;

    // Dispatch STP update
    let stp_kernel = kernels.get("stp_update").unwrap();
    let command_buffer = device.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();

    network.synapses[0].encode_stp_update(
        encoder,
        stp_kernel,
        &network.populations[0].fired,
        1500.0, 200.0, 0.2, 1.0,
    );

    encoder.end_encoding();
    command_buffer.commit();
    command_buffer.wait_until_completed();

    // Check facilitation for synapses from pre neuron 0
    // Only synapses with pre_indices[gid] == 0 should jump
    let pre_indices = network.synapses[0].pre_indices.as_slice();
    let f_after = network.synapses[0].facilitation.as_ref().unwrap().as_slice();

    for (gid, &pre_idx) in pre_indices.iter().enumerate() {
        if pre_idx == 0 {
            assert!(
                f_after[gid] > f_before,
                "Facilitation should increase on spike: gid={gid}, before={f_before}, after={}",
                f_after[gid]
            );
        }
    }
}

#[test]
fn facilitation_jump_formula_correct() {
    let (device, kernels, network) = make_stp_net(10, 10);

    // Force neuron 0 to fire
    network.populations[0].fired.as_mut_slice()[0] = 1;

    let stp_kernel = kernels.get("stp_update").unwrap();
    let command_buffer = device.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();

    network.synapses[0].encode_stp_update(
        encoder, stp_kernel,
        &network.populations[0].fired,
        1500.0, 200.0, 0.2, 1.0,
    );

    encoder.end_encoding();
    command_buffer.commit();
    command_buffer.wait_until_completed();

    // Expected: step 1 recovery gives u ≈ U_base (0.2 is already at rest, minimal drift)
    // Then spike: u = u + U_base * (1 - u) = 0.2 + 0.2 * 0.8 = 0.36
    let pre_indices = network.synapses[0].pre_indices.as_slice();
    let f = network.synapses[0].facilitation.as_ref().unwrap().as_slice();

    // Find a synapse from neuron 0
    let gid = pre_indices.iter().position(|&idx| idx == 0).unwrap();
    let expected = 0.36; // 0.2 + 0.2 * (1.0 - 0.2)
    assert!(
        (f[gid] - expected).abs() < 0.01,
        "Facilitation after spike should be ~{expected}, got {}",
        f[gid]
    );
}

// ── Depression decreases on spike ───────────────────────────────

#[test]
fn depression_decreases_on_pre_spike() {
    let (device, kernels, network) = make_stp_net(10, 10);

    let d_before = network.synapses[0].depression.as_ref().unwrap().as_slice()[0];
    assert!((d_before - 1.0).abs() < 1e-6);

    network.populations[0].fired.as_mut_slice()[0] = 1;

    let stp_kernel = kernels.get("stp_update").unwrap();
    let command_buffer = device.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();

    network.synapses[0].encode_stp_update(
        encoder, stp_kernel,
        &network.populations[0].fired,
        1500.0, 200.0, 0.2, 1.0,
    );

    encoder.end_encoding();
    command_buffer.commit();
    command_buffer.wait_until_completed();

    let pre_indices = network.synapses[0].pre_indices.as_slice();
    let d_after = network.synapses[0].depression.as_ref().unwrap().as_slice();

    for (gid, &pre_idx) in pre_indices.iter().enumerate() {
        if pre_idx == 0 {
            assert!(
                d_after[gid] < d_before,
                "Depression should decrease on spike: gid={gid}, before={d_before}, after={}",
                d_after[gid]
            );
        }
    }
}

#[test]
fn depression_jump_formula_correct() {
    let (device, kernels, network) = make_stp_net(10, 10);

    network.populations[0].fired.as_mut_slice()[0] = 1;

    let stp_kernel = kernels.get("stp_update").unwrap();
    let command_buffer = device.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();

    network.synapses[0].encode_stp_update(
        encoder, stp_kernel,
        &network.populations[0].fired,
        1500.0, 200.0, 0.2, 1.0,
    );

    encoder.end_encoding();
    command_buffer.commit();
    command_buffer.wait_until_completed();

    // Expected: x starts at 1.0, after recovery x ≈ 1.0 (already at rest)
    // u after spike ≈ 0.36 (from facilitation_jump_formula_correct)
    // Then: x = x * (1 - u) = 1.0 * (1 - 0.36) = 0.64
    let pre_indices = network.synapses[0].pre_indices.as_slice();
    let d = network.synapses[0].depression.as_ref().unwrap().as_slice();

    let gid = pre_indices.iter().position(|&idx| idx == 0).unwrap();
    let expected = 0.64; // 1.0 * (1.0 - 0.36)
    assert!(
        (d[gid] - expected).abs() < 0.01,
        "Depression after spike should be ~{expected}, got {}",
        d[gid]
    );
}

// ── Recovery toward baseline without spikes ─────────────────────

#[test]
fn facilitation_recovers_toward_u_base_without_spikes() {
    let (device, kernels, network) = make_stp_net(10, 10);

    // First: spike neuron 0 to push facilitation up
    network.populations[0].fired.as_mut_slice()[0] = 1;

    let stp_kernel = kernels.get("stp_update").unwrap();
    let cb1 = device.new_command_buffer();
    let enc1 = cb1.new_compute_command_encoder();
    network.synapses[0].encode_stp_update(
        enc1, stp_kernel, &network.populations[0].fired,
        1500.0, 200.0, 0.2, 1.0,
    );
    enc1.end_encoding();
    cb1.commit();
    cb1.wait_until_completed();

    // Record facilitation after spike
    let pre_indices = network.synapses[0].pre_indices.as_slice();
    let gid = pre_indices.iter().position(|&idx| idx == 0).unwrap();
    let f_after_spike = network.synapses[0].facilitation.as_ref().unwrap().as_slice()[gid];

    // Now clear spikes and run many STP update steps
    network.populations[0].fired.fill(0);
    for _ in 0..100 {
        let cb = device.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        network.synapses[0].encode_stp_update(
            enc, stp_kernel, &network.populations[0].fired,
            1500.0, 200.0, 0.2, 1.0,
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
    }

    let f_after_recovery = network.synapses[0].facilitation.as_ref().unwrap().as_slice()[gid];

    // Should have moved closer to U_base (0.2) from the elevated post-spike value
    assert!(
        (f_after_recovery - 0.2).abs() < (f_after_spike - 0.2).abs(),
        "Facilitation should recover toward U_base=0.2: post-spike={f_after_spike}, after recovery={f_after_recovery}"
    );
}

#[test]
fn depression_recovers_toward_one_without_spikes() {
    let (device, kernels, network) = make_stp_net(10, 10);

    // Spike to depress
    network.populations[0].fired.as_mut_slice()[0] = 1;

    let stp_kernel = kernels.get("stp_update").unwrap();
    let cb1 = device.new_command_buffer();
    let enc1 = cb1.new_compute_command_encoder();
    network.synapses[0].encode_stp_update(
        enc1, stp_kernel, &network.populations[0].fired,
        1500.0, 200.0, 0.2, 1.0,
    );
    enc1.end_encoding();
    cb1.commit();
    cb1.wait_until_completed();

    let pre_indices = network.synapses[0].pre_indices.as_slice();
    let gid = pre_indices.iter().position(|&idx| idx == 0).unwrap();
    let d_after_spike = network.synapses[0].depression.as_ref().unwrap().as_slice()[gid];

    // Clear spikes, run recovery steps
    network.populations[0].fired.fill(0);
    for _ in 0..100 {
        let cb = device.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        network.synapses[0].encode_stp_update(
            enc, stp_kernel, &network.populations[0].fired,
            1500.0, 200.0, 0.2, 1.0,
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
    }

    let d_after_recovery = network.synapses[0].depression.as_ref().unwrap().as_slice()[gid];

    // Should have moved closer to 1.0 from the depressed post-spike value
    assert!(
        (d_after_recovery - 1.0).abs() < (d_after_spike - 1.0).abs(),
        "Depression should recover toward 1.0: post-spike={d_after_spike}, after recovery={d_after_recovery}"
    );
}

// ── Effective weight = base * facilitation * depression ──────────

#[test]
fn effective_weight_uses_stp_modulation() {
    let (device, kernels, network) = make_stp_net(10, 10);

    // Set known weight
    let base_weight = 0.5;
    let gain = network.synapses[0].gain;
    network.synapses[0].weights.fill(base_weight);

    // At resting STP: u=0.2, x=1.0, so w_eff = 0.5 * 0.2 * 1.0 = 0.1
    // Fire excitatory neuron 0, dispatch v2 transmit
    network.populations[0].fired.as_mut_slice()[0] = 1;

    let v2_kernel = kernels.get("synapse_transmit_v2_no_delay").unwrap();
    let command_buffer = device.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();

    network.synapses[0].encode_transmit_v2_no_delay(
        encoder, v2_kernel,
        &network.populations[0].fired,
        &network.populations[1].i_ext,
        network.populations[0].neuron_type.as_ref().unwrap(),
    );

    encoder.end_encoding();
    command_buffer.commit();
    command_buffer.wait_until_completed();

    // With OneToOne-like indexing in AllToAll: neuron 0 sends to all 10 post neurons
    // Expected current per post neuron: w_base * facilitation * depression * gain * sign
    // = 0.5 * 0.2 * 1.0 * 50.0 * 1.0 = 5.0 (from neuron 0 alone)
    let current = network.populations[1].i_ext.as_slice();
    let expected_per_neuron = base_weight * 0.2 * 1.0 * gain;

    // Each post neuron receives from neuron 0 (which fired)
    // With AllToAll connectivity, post neuron 0 gets current from pre neuron 0
    assert!(
        (current[0] - expected_per_neuron).abs() < 0.1,
        "Post current should be {expected_per_neuron} (w*u*x*gain), got {}",
        current[0]
    );
}

#[test]
fn stp_modulated_weight_differs_from_neutral() {
    let (device, kernels) = setup();
    let config = NetworkConfig {
        name: "stp_compare".to_string(),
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

    // Network with neutral STP (facilitation=1.0, depression=1.0)
    let mut net_neutral = GpuNetwork::from_config(&device, &config).unwrap();
    net_neutral.enable_v2(&device, &kernels, 0.8).unwrap();
    // Don't enable STP — stays at neutral (1.0, 1.0)

    // Network with proper STP (facilitation=0.2, depression=1.0)
    let mut net_stp = GpuNetwork::from_config(&device, &config).unwrap();
    net_stp.enable_v2(&device, &kernels, 0.8).unwrap();
    net_stp.enable_stp(&device, &kernels, 1500.0, 200.0, 0.2).unwrap();

    // Same weight, fire neuron 0
    let weight = 0.5;
    net_neutral.synapses[0].weights.fill(weight);
    net_stp.synapses[0].weights.fill(weight);
    net_neutral.populations[0].fired.as_mut_slice()[0] = 1;
    net_stp.populations[0].fired.as_mut_slice()[0] = 1;

    let v2_kernel = kernels.get("synapse_transmit_v2_no_delay").unwrap();

    // Dispatch neutral
    let cb1 = device.new_command_buffer();
    let enc1 = cb1.new_compute_command_encoder();
    net_neutral.synapses[0].encode_transmit_v2_no_delay(
        enc1, v2_kernel,
        &net_neutral.populations[0].fired,
        &net_neutral.populations[1].i_ext,
        net_neutral.populations[0].neuron_type.as_ref().unwrap(),
    );
    enc1.end_encoding();
    cb1.commit();
    cb1.wait_until_completed();

    // Dispatch STP
    let cb2 = device.new_command_buffer();
    let enc2 = cb2.new_compute_command_encoder();
    net_stp.synapses[0].encode_transmit_v2_no_delay(
        enc2, v2_kernel,
        &net_stp.populations[0].fired,
        &net_stp.populations[1].i_ext,
        net_stp.populations[0].neuron_type.as_ref().unwrap(),
    );
    enc2.end_encoding();
    cb2.commit();
    cb2.wait_until_completed();

    let current_neutral = net_neutral.populations[1].i_ext.as_slice()[0];
    let current_stp = net_stp.populations[1].i_ext.as_slice()[0];

    // STP current should be weaker (u=0.2 < 1.0)
    assert!(
        current_stp.abs() < current_neutral.abs(),
        "STP-modulated current ({current_stp}) should be weaker than neutral ({current_neutral})"
    );
    // Specifically: STP = neutral * 0.2 (since x=1.0, only u differs from neutral)
    let ratio = current_stp / current_neutral;
    assert!(
        (ratio - 0.2).abs() < 0.01,
        "STP/neutral ratio should be ~0.2 (U_base), got {ratio}"
    );
}

// ── Frequent stimulation → depression ───────────────────────────

#[test]
fn frequent_spikes_cause_depression() {
    let (device, kernels, network) = make_stp_net(10, 10);

    let stp_kernel = kernels.get("stp_update").unwrap();
    let pre_indices = network.synapses[0].pre_indices.as_slice().to_vec();
    let gid = pre_indices.iter().position(|&idx| idx == 0).unwrap();

    // Record initial effective weight factor: u * x = 0.2 * 1.0 = 0.2
    let f0 = network.synapses[0].facilitation.as_ref().unwrap().as_slice()[gid];
    let d0 = network.synapses[0].depression.as_ref().unwrap().as_slice()[gid];
    let eff0 = f0 * d0;

    // Rapid firing: spike every timestep for 20 steps
    for _ in 0..20 {
        network.populations[0].fired.as_mut_slice()[0] = 1;
        let cb = device.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        network.synapses[0].encode_stp_update(
            enc, stp_kernel, &network.populations[0].fired,
            1500.0, 200.0, 0.2, 1.0,
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
    }

    let f_final = network.synapses[0].facilitation.as_ref().unwrap().as_slice()[gid];
    let d_final = network.synapses[0].depression.as_ref().unwrap().as_slice()[gid];
    let eff_final = f_final * d_final;

    // Despite facilitation increasing, depression should dominate
    // (tau_d=200ms << tau_f=1500ms means depression accumulates faster)
    assert!(
        eff_final < eff0,
        "Effective weight (u*x) should decrease with frequent spikes: initial={eff0}, final={eff_final}"
    );

    // Depression should be substantially reduced
    assert!(
        d_final < 0.5,
        "Depression should be substantially reduced after 20 rapid spikes, got {d_final}"
    );
}

// ── Rare stimulation → facilitation ─────────────────────────────

#[test]
fn rare_spikes_show_facilitation() {
    let (device, kernels, network) = make_stp_net(10, 10);

    let stp_kernel = kernels.get("stp_update").unwrap();
    let pre_indices = network.synapses[0].pre_indices.as_slice().to_vec();
    let gid = pre_indices.iter().position(|&idx| idx == 0).unwrap();

    // Single spike, then let recovery happen
    network.populations[0].fired.as_mut_slice()[0] = 1;
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    network.synapses[0].encode_stp_update(
        enc, stp_kernel, &network.populations[0].fired,
        1500.0, 200.0, 0.2, 1.0,
    );
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    // Let depression recover (tau_d=200ms, fast recovery)
    // Run 500 no-spike steps: depression recovers ~92% back to 1.0
    network.populations[0].fired.fill(0);
    for _ in 0..500 {
        let cb = device.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        network.synapses[0].encode_stp_update(
            enc, stp_kernel, &network.populations[0].fired,
            1500.0, 200.0, 0.2, 1.0,
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
    }

    // After 500ms rest: depression has mostly recovered to ~1.0
    // But facilitation still elevated (tau_f=1500ms, slow recovery)
    let f = network.synapses[0].facilitation.as_ref().unwrap().as_slice()[gid];
    let d = network.synapses[0].depression.as_ref().unwrap().as_slice()[gid];

    // Depression should be nearly recovered
    assert!(
        d > 0.9,
        "Depression should recover after 500ms rest (tau_d=200ms), got {d}"
    );

    // Facilitation should still be above baseline (slow tau_f=1500ms)
    assert!(
        f > 0.2 + 0.01,
        "Facilitation should still be above U_base=0.2 after 500ms (tau_f=1500ms), got {f}"
    );

    // Net effect: effective weight u*x should be > resting 0.2*1.0 = 0.2
    let eff = f * d;
    let resting_eff = 0.2;
    assert!(
        eff > resting_eff,
        "Rare spike + recovery should yield facilitated effective weight: {eff} > resting {resting_eff}"
    );
}

// ── Network-level STP integration ───────────────────────────────

#[test]
fn stp_enabled_flag_set_after_enable() {
    let (_device, _kernels, network) = make_stp_net(20, 20);

    assert!(network.stp_enabled, "stp_enabled should be true after enable_stp");
    assert_eq!(network.tau_f, 1500.0);
    assert_eq!(network.tau_d, 200.0);
    assert!((network.u_base - 0.2).abs() < 1e-6);
}

#[test]
fn stp_reset_restores_resting_state() {
    let (device, kernels, mut network) = make_stp_net(10, 10);

    // Spike to perturb STP state
    network.populations[0].fired.as_mut_slice()[0] = 1;
    network.step(&device, &kernels).unwrap();

    // Reset network
    network.reset();

    // STP should be back to resting state
    let f = network.synapses[0].facilitation.as_ref().unwrap().as_slice();
    let d = network.synapses[0].depression.as_ref().unwrap().as_slice();

    for i in 0..f.len() {
        assert!(
            (f[i] - 0.2).abs() < 1e-6,
            "After reset, facilitation[{i}] should be U_base=0.2, got {}",
            f[i]
        );
        assert!(
            (d[i] - 1.0).abs() < 1e-6,
            "After reset, depression[{i}] should be 1.0, got {}",
            d[i]
        );
    }
}
