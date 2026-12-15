//! Session N Tests: Brain v2 — Synaptic Delays
//!
//! Tests spike history circular buffer, distance-based delay computation,
//! delayed synaptic transmission, and full v2 cascade integration.

use brain_core::{
    Connectivity, LearningConfig, LearningRuleType, BCMParams, NetworkConfig,
    NeuronModelType, NeuronSubtype, PopulationConfig, RewardSTDPParams, STDPParams,
    SynapseConfig,
};
use brain_gpu::{GpuDevice, GpuBuffer, GpuNetwork, GpuPopulation, GpuSynapseGroup, KernelRegistry};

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

// ── Spike history records correctly ──────────────────────────────

#[test]
fn spike_history_init_zeros_buffer() {
    let (device, kernels) = setup();
    let config = pop_config("neurons", 10);
    let mut pop = GpuPopulation::new_with_positions(&device, &config);

    let history_length: u32 = 5;

    let pipeline = kernels.get("init_spike_history").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    pop.init_spike_history(&device, enc, pipeline, history_length);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    assert!(pop.has_spike_history());
    assert_eq!(pop.history_length, 5);

    // All entries should be zero
    let history = pop.spike_history.as_ref().unwrap().as_slice();
    assert_eq!(history.len(), 10 * 5); // count * history_length
    assert!(history.iter().all(|&v| v == 0), "Spike history should be all zeros after init");
}

#[test]
fn spike_history_records_spikes_at_correct_slot() {
    let (device, kernels) = setup();
    let config = pop_config("neurons", 4);
    let mut pop = GpuPopulation::new_with_positions(&device, &config);

    let history_length: u32 = 3;

    // Init history
    let init_pipeline = kernels.get("init_spike_history").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    pop.init_spike_history(&device, enc, init_pipeline, history_length);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    // Set neuron 0 and 2 as fired
    pop.fired.as_mut_slice()[0] = 1;
    pop.fired.as_mut_slice()[2] = 1;

    // Update spike history at step 0
    let update_pipeline = kernels.get("update_spike_history").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    pop.encode_update_spike_history(enc, update_pipeline, 0);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    // Layout: [n0_s0, n0_s1, n0_s2, n1_s0, n1_s1, n1_s2, n2_s0, n2_s1, n2_s2, n3_s0, n3_s1, n3_s2]
    // step 0 → slot 0
    let history = pop.spike_history.as_ref().unwrap().as_slice();

    // neuron 0, slot 0 = index 0*3+0 = 0
    assert_eq!(history[0], 1, "neuron 0 should be recorded at slot 0");
    // neuron 0, slots 1,2 should be 0
    assert_eq!(history[1], 0);
    assert_eq!(history[2], 0);

    // neuron 1, slot 0 = index 1*3+0 = 3
    assert_eq!(history[3], 0, "neuron 1 didn't fire");

    // neuron 2, slot 0 = index 2*3+0 = 6
    assert_eq!(history[6], 1, "neuron 2 should be recorded at slot 0");

    // neuron 3, slot 0 = index 3*3+0 = 9
    assert_eq!(history[9], 0, "neuron 3 didn't fire");
}

// ── Circular buffer wraps correctly ──────────────────────────────

#[test]
fn spike_history_wraps_at_history_length() {
    let (device, kernels) = setup();
    let config = pop_config("neurons", 2);
    let mut pop = GpuPopulation::new_with_positions(&device, &config);

    let history_length: u32 = 3;

    let init_pipeline = kernels.get("init_spike_history").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    pop.init_spike_history(&device, enc, init_pipeline, history_length);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    let update_pipeline = kernels.get("update_spike_history").unwrap();

    // Step 0: neuron 0 fires
    pop.fired.as_mut_slice()[0] = 1;
    pop.fired.as_mut_slice()[1] = 0;
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    pop.encode_update_spike_history(enc, update_pipeline, 0);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    // Step 1: neuron 1 fires
    pop.fired.as_mut_slice()[0] = 0;
    pop.fired.as_mut_slice()[1] = 1;
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    pop.encode_update_spike_history(enc, update_pipeline, 1);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    // Step 2: nobody fires
    pop.fired.fill(0);
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    pop.encode_update_spike_history(enc, update_pipeline, 2);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    // Step 3: wraps to slot 0 again, neuron 1 fires
    pop.fired.as_mut_slice()[1] = 1;
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    pop.encode_update_spike_history(enc, update_pipeline, 3);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    let history = pop.spike_history.as_ref().unwrap().as_slice();
    // After step 3: slot = 3 % 3 = 0, overwriting step 0's data
    // neuron 0: [slot0=0 (overwritten from 1), slot1=0, slot2=0]
    // neuron 1: [slot0=1 (from step 3), slot1=1 (from step 1), slot2=0]
    assert_eq!(history[0], 0, "neuron 0 slot 0 overwritten by step 3 (no fire)");
    assert_eq!(history[3], 1, "neuron 1 slot 0 = step 3 fire");
    assert_eq!(history[4], 1, "neuron 1 slot 1 = step 1 fire");
    assert_eq!(history[5], 0, "neuron 1 slot 2 = step 2 (no fire)");
}

#[test]
fn spike_history_preserves_older_entries_when_writing_new() {
    let (device, kernels) = setup();
    let config = pop_config("neurons", 1);
    let mut pop = GpuPopulation::new_with_positions(&device, &config);

    let history_length: u32 = 4;

    let init_pipeline = kernels.get("init_spike_history").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    pop.init_spike_history(&device, enc, init_pipeline, history_length);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    let update_pipeline = kernels.get("update_spike_history").unwrap();

    // Record spikes at steps 0, 1, 2 (pattern: fire, no fire, fire)
    for step in 0..3u32 {
        let fires = step == 0 || step == 2;
        pop.fired.as_mut_slice()[0] = if fires { 1 } else { 0 };
        let cb = device.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        pop.encode_update_spike_history(enc, update_pipeline, step);
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
    }

    let history = pop.spike_history.as_ref().unwrap().as_slice();
    // slots: [s0=1, s1=0, s2=1, s3=0 (untouched)]
    assert_eq!(history[0], 1, "step 0: fired");
    assert_eq!(history[1], 0, "step 1: no fire");
    assert_eq!(history[2], 1, "step 2: fired");
    assert_eq!(history[3], 0, "step 3: untouched from init");
}

// ── Delay computed from distance ─────────────────────────────────

#[test]
fn delay_computed_from_distance_scales_with_distance() {
    let (device, kernels) = setup();
    let pre_config = pop_config("pre", 3);
    let post_config = pop_config("post", 1);

    let pre_pop = GpuPopulation::new_with_positions(&device, &pre_config);
    let post_pop = GpuPopulation::new_with_positions(&device, &post_config);

    // Create synapse with custom connectivity (3 synapses: pre 0→0, 1→0, 2→0)
    let syn_cfg = SynapseConfig {
        name: "s0".to_string(),
        pre_population: "pre".to_string(),
        post_population: "post".to_string(),
        connectivity: Connectivity::Custom {
            pre_indices: vec![0, 1, 2],
            post_indices: vec![0, 0, 0],
        },
        synapse_type: brain_core::SynapseType::Current,
        initial_weight: 0.5,
        weight_bounds: None,
        delay: 0,
        gain: 50.0,
        plastic: true,
    };
    let mut syn = GpuSynapseGroup::with_plasticity(&device, &syn_cfg, &pre_pop, &post_pop);

    // Set known distances: 0.0, 0.5, 1.0
    let dist = syn.distance.as_ref().unwrap().as_mut_slice();
    dist[0] = 0.0;
    dist[1] = 0.5;
    dist[2] = 1.0;

    // Compute delays: max_delay_ms=10.0, dt=1.0, min_delay=1, max_delay_steps=10
    let pipeline = kernels.get("compute_delay_from_distance").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    syn.init_delays(&device, enc, pipeline, 10.0, 1.0, 1, 10);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    let delays = syn.delay.as_ref().unwrap().as_slice();

    // distance=0.0 → delay_ms=0.0 → 0 steps → clamped to min_delay=1
    assert_eq!(delays[0], 1, "zero distance should have minimum delay (1)");

    // distance=0.5 → delay_ms=5.0 → 5 steps
    assert_eq!(delays[1], 5, "distance 0.5 should give 5 step delay");

    // distance=1.0 → delay_ms=10.0 → 10 steps
    assert_eq!(delays[2], 10, "distance 1.0 should give 10 step delay");
}

#[test]
fn zero_distance_gives_minimum_delay() {
    let (device, kernels) = setup();
    let pre_config = pop_config("pre", 2);
    let post_config = pop_config("post", 2);

    let pre_pop = GpuPopulation::new_with_positions(&device, &pre_config);
    let post_pop = GpuPopulation::new_with_positions(&device, &post_config);

    let syn_cfg = SynapseConfig {
        name: "s0".to_string(),
        pre_population: "pre".to_string(),
        post_population: "post".to_string(),
        connectivity: Connectivity::OneToOne,
        synapse_type: brain_core::SynapseType::Current,
        initial_weight: 0.5,
        weight_bounds: None,
        delay: 0,
        gain: 50.0,
        plastic: true,
    };
    let mut syn = GpuSynapseGroup::with_plasticity(&device, &syn_cfg, &pre_pop, &post_pop);

    // Set all distances to zero
    let dist = syn.distance.as_ref().unwrap().as_mut_slice();
    for d in dist.iter_mut() {
        *d = 0.0;
    }

    let pipeline = kernels.get("compute_delay_from_distance").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    syn.init_delays(&device, enc, pipeline, 10.0, 1.0, 1, 10);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    let delays = syn.delay.as_ref().unwrap().as_slice();
    for (i, &d) in delays.iter().enumerate() {
        assert_eq!(d, 1, "synapse {i} with zero distance should have min_delay=1");
    }
}

// ── Delayed transmission — signal arrives after N steps ──────────

#[test]
fn delayed_transmission_delivers_after_delay_steps() {
    let (device, kernels) = setup();

    // Build a simple network: 2 pre → 2 post, with plasticity for distances
    let config = NetworkConfig {
        name: "delay_test".to_string(),
        dt: 1.0,
        default_model: NeuronModelType::Izhikevich,
        populations: vec![pop_config("pre", 2), pop_config("post", 2)],
        synapses: vec![{
            let mut s = syn_config("s0", "pre", "post");
            s.connectivity = Connectivity::OneToOne;
            s
        }],
        learning: learning_config(),
    };
    let mut network = GpuNetwork::from_config(&device, &config).unwrap();

    // Enable v2 + STP
    network.enable_v2(&device, &kernels, 0.8).unwrap();
    network.enable_stp(&device, &kernels, 1500.0, 200.0, 0.2).unwrap();

    // We need distance buffers for delays. Add plasticity buffers and set distances.
    let metal_device = device.metal_device();
    for syn in &mut network.synapses {
        syn.active = Some(GpuBuffer::filled(metal_device, syn.count, 1u32));
        syn.activity = Some(GpuBuffer::zeros(metal_device, syn.count));
        syn.distance = Some(GpuBuffer::zeros(metal_device, syn.count));
    }

    // Set known distances: synapse 0 = 0.0, synapse 1 = 0.5
    {
        let dist = network.synapses[0].distance.as_ref().unwrap().as_mut_slice();
        dist[0] = 0.0; // will get delay = 1 (min)
        dist[1] = 0.5; // will get delay = 5 steps (0.5 * 10.0 / 1.0 = 5)
    }

    // Enable delays: max_delay_ms=10.0, history_length=12 (> 10)
    network.enable_delays(&device, &kernels, 10.0, 12).unwrap();

    // Verify delays were computed
    let delays = network.synapses[0].delay.as_ref().unwrap().as_slice();
    assert_eq!(delays[0], 1, "synapse 0 distance=0 → delay=1");
    assert_eq!(delays[1], 5, "synapse 1 distance=0.5 → delay=5");

    // Record neuron 0 spike in history at step 0
    let init_step = 0u32;
    network.populations[0].fired.as_mut_slice()[0] = 1;
    network.populations[0].fired.as_mut_slice()[1] = 0;

    let update_pipeline = kernels.get("update_spike_history").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    network.populations[0].encode_update_spike_history(enc, update_pipeline, init_step);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    // Clear fired so transmit only reads from history
    network.populations[0].fired.fill(0);
    network.populations[1].i_ext.fill(0.0);

    // At step 1 (current_step=1), synapse 0 with delay=1 should read spike from step 0
    // delayed_step = (1 - 1 + 12) % 12 = 0, which has the spike!
    let v2_pipeline = kernels.get("synapse_transmit_v2").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();

    let pre_pop = &network.populations[0];
    let post_pop = &network.populations[1];
    network.synapses[0].encode_transmit_v2(
        enc,
        v2_pipeline,
        &post_pop.i_ext,
        pre_pop.neuron_type.as_ref().unwrap(),
        pre_pop.spike_history.as_ref().unwrap(),
        12, // history_length
        1,  // current_step
        pre_pop.count as u32,
    );

    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    let post_current = network.populations[1].i_ext.as_slice();
    // Synapse 0 (delay=1): should have delivered current to post neuron 0
    assert!(
        post_current[0].abs() > 0.0,
        "Post neuron 0 should receive current from delay=1 synapse at step 1, got {}",
        post_current[0]
    );
    // Synapse 1 (delay=5): should NOT have delivered yet (only 1 step elapsed)
    assert!(
        post_current[1].abs() < 1e-6,
        "Post neuron 1 should NOT receive current from delay=5 synapse at step 1, got {}",
        post_current[1]
    );
}

#[test]
fn delayed_transmission_long_delay_arrives_later() {
    let (device, kernels) = setup();

    let config = NetworkConfig {
        name: "long_delay_test".to_string(),
        dt: 1.0,
        default_model: NeuronModelType::Izhikevich,
        populations: vec![pop_config("pre", 1), pop_config("post", 1)],
        synapses: vec![{
            let mut s = syn_config("s0", "pre", "post");
            s.connectivity = Connectivity::OneToOne;
            s
        }],
        learning: learning_config(),
    };
    let mut network = GpuNetwork::from_config(&device, &config).unwrap();
    network.enable_v2(&device, &kernels, 1.0).unwrap(); // all excitatory
    network.enable_stp(&device, &kernels, 1500.0, 200.0, 0.2).unwrap();

    let metal_device = device.metal_device();
    for syn in &mut network.synapses {
        syn.active = Some(GpuBuffer::filled(metal_device, syn.count, 1u32));
        syn.activity = Some(GpuBuffer::zeros(metal_device, syn.count));
        syn.distance = Some(GpuBuffer::zeros(metal_device, syn.count));
    }

    // Set distance=0.3 → delay = round(0.3 * 10.0 / 1.0) = 3 steps
    network.synapses[0].distance.as_ref().unwrap().as_mut_slice()[0] = 0.3;

    network.enable_delays(&device, &kernels, 10.0, 12).unwrap();

    let delays = network.synapses[0].delay.as_ref().unwrap().as_slice();
    assert_eq!(delays[0], 3, "distance=0.3 should give delay=3");

    // Record spike at step 0
    network.populations[0].fired.as_mut_slice()[0] = 1;
    let update_pipeline = kernels.get("update_spike_history").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    network.populations[0].encode_update_spike_history(enc, update_pipeline, 0);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    network.populations[0].fired.fill(0);

    // Record no-spike steps 1, 2
    for step in 1..3u32 {
        let cb = device.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        network.populations[0].encode_update_spike_history(enc, update_pipeline, step);
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
    }

    let v2_pipeline = kernels.get("synapse_transmit_v2").unwrap();

    // At step 2 (current_step=2), delay=3: reads step 2-3=-1 → (2-3+12)%12=11 → no spike
    network.populations[1].i_ext.fill(0.0);
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    let pre_pop = &network.populations[0];
    let post_pop = &network.populations[1];
    network.synapses[0].encode_transmit_v2(
        enc, v2_pipeline,
        &post_pop.i_ext,
        pre_pop.neuron_type.as_ref().unwrap(),
        pre_pop.spike_history.as_ref().unwrap(),
        12, 2, pre_pop.count as u32,
    );
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    let current_step2 = network.populations[1].i_ext.as_slice()[0];
    assert!(
        current_step2.abs() < 1e-6,
        "At step 2 (delay=3, spike at 0), no current should arrive: got {current_step2}"
    );

    // At step 3 (current_step=3), delay=3: reads step 3-3=0 → slot 0 → has the spike!
    network.populations[1].i_ext.fill(0.0);
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    let pre_pop = &network.populations[0];
    let post_pop = &network.populations[1];
    network.synapses[0].encode_transmit_v2(
        enc, v2_pipeline,
        &post_pop.i_ext,
        pre_pop.neuron_type.as_ref().unwrap(),
        pre_pop.spike_history.as_ref().unwrap(),
        12, 3, pre_pop.count as u32,
    );
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    let current_step3 = network.populations[1].i_ext.as_slice()[0];
    assert!(
        current_step3.abs() > 0.0,
        "At step 3 (delay=3, spike at 0), current should arrive: got {current_step3}"
    );
}

// ── Full v2 transmit with delays ─────────────────────────────────

#[test]
fn full_v2_transmit_applies_stp_and_inhibition_with_delay() {
    let (device, kernels) = setup();

    let config = NetworkConfig {
        name: "full_v2".to_string(),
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
    network.enable_stp(&device, &kernels, 1500.0, 200.0, 0.2).unwrap();

    let metal_device = device.metal_device();
    for syn in &mut network.synapses {
        syn.active = Some(GpuBuffer::filled(metal_device, syn.count, 1u32));
        syn.activity = Some(GpuBuffer::zeros(metal_device, syn.count));
        syn.distance = Some(GpuBuffer::zeros(metal_device, syn.count));
    }

    // All synapses: distance=0 → delay=1 (min)
    network.enable_delays(&device, &kernels, 10.0, 12).unwrap();

    // Spike excitatory neuron 0 at step 0
    network.populations[0].fired.as_mut_slice()[0] = 1;

    let update_pipeline = kernels.get("update_spike_history").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    network.populations[0].encode_update_spike_history(enc, update_pipeline, 0);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    network.populations[0].fired.fill(0);

    // Transmit at step 1 (delay=1 reads back to step 0)
    network.populations[1].i_ext.fill(0.0);
    let v2_pipeline = kernels.get("synapse_transmit_v2").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();

    let pre_pop = &network.populations[0];
    let post_pop = &network.populations[1];
    network.synapses[0].encode_transmit_v2(
        enc, v2_pipeline,
        &post_pop.i_ext,
        pre_pop.neuron_type.as_ref().unwrap(),
        pre_pop.spike_history.as_ref().unwrap(),
        12, 1, pre_pop.count as u32,
    );
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    let current = network.populations[1].i_ext.as_slice();

    // Neuron 0 is excitatory (first 80% = 8 neurons). synapse 0→0 should deliver + current
    // w_eff = 0.5 * 0.2(STP_u) * 1.0(STP_x) * 50(gain) * 1(exc_sign) = 5.0
    let expected = 0.5 * 0.2 * 1.0 * 50.0;
    assert!(
        (current[0] - expected).abs() < 0.5,
        "Excitatory delayed current should be ~{expected}, got {}",
        current[0]
    );
}

#[test]
fn v2_cascade_with_delays_enabled_runs_correctly() {
    let (device, kernels) = setup();

    let config = NetworkConfig {
        name: "cascade_delay".to_string(),
        dt: 1.0,
        default_model: NeuronModelType::Izhikevich,
        populations: vec![pop_config("pre", 20), pop_config("post", 20)],
        synapses: vec![syn_config("s0", "pre", "post")],
        learning: learning_config(),
    };
    let mut network = GpuNetwork::from_config(&device, &config).unwrap();
    network.enable_v2(&device, &kernels, 0.8).unwrap();
    network.enable_stp(&device, &kernels, 1500.0, 200.0, 0.2).unwrap();

    let metal_device = device.metal_device();
    for syn in &mut network.synapses {
        syn.active = Some(GpuBuffer::filled(metal_device, syn.count, 1u32));
        syn.activity = Some(GpuBuffer::zeros(metal_device, syn.count));
        syn.distance = Some(GpuBuffer::zeros(metal_device, syn.count));
    }

    network.enable_delays(&device, &kernels, 10.0, 12).unwrap();

    assert!(network.delays_enabled);
    assert_eq!(network.history_length, 12);

    // Should be able to step without errors
    network.step(&device, &kernels).unwrap();
    network.step(&device, &kernels).unwrap();

    // Timestep should advance
    assert_eq!(network.timestep, 2);
}

#[test]
fn network_reset_clears_spike_history() {
    let (device, kernels) = setup();

    let config = NetworkConfig {
        name: "reset_delay".to_string(),
        dt: 1.0,
        default_model: NeuronModelType::Izhikevich,
        populations: vec![pop_config("pre", 5), pop_config("post", 5)],
        synapses: vec![{
            let mut s = syn_config("s0", "pre", "post");
            s.connectivity = Connectivity::OneToOne;
            s
        }],
        learning: learning_config(),
    };
    let mut network = GpuNetwork::from_config(&device, &config).unwrap();
    network.enable_v2(&device, &kernels, 0.8).unwrap();
    network.enable_stp(&device, &kernels, 1500.0, 200.0, 0.2).unwrap();

    let metal_device = device.metal_device();
    for syn in &mut network.synapses {
        syn.active = Some(GpuBuffer::filled(metal_device, syn.count, 1u32));
        syn.activity = Some(GpuBuffer::zeros(metal_device, syn.count));
        syn.distance = Some(GpuBuffer::zeros(metal_device, syn.count));
    }

    network.enable_delays(&device, &kernels, 10.0, 12).unwrap();

    // Write some spikes into history
    network.populations[0].fired.as_mut_slice()[0] = 1;
    let update_pipeline = kernels.get("update_spike_history").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    network.populations[0].encode_update_spike_history(enc, update_pipeline, 0);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    // Verify history has non-zero entries
    let has_spikes = network.populations[0].spike_history.as_ref().unwrap()
        .as_slice().iter().any(|&v| v != 0);
    assert!(has_spikes, "History should have non-zero entries before reset");

    // Reset
    network.reset();

    // History should be all zeros
    let all_zero = network.populations[0].spike_history.as_ref().unwrap()
        .as_slice().iter().all(|&v| v == 0);
    assert!(all_zero, "Spike history should be all zeros after reset");
}
