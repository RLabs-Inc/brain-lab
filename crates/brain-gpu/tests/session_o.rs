//! Session O Tests: Brain v2 — Gap Junctions
//!
//! Tests bidirectional electrical coupling, voltage-driven current flow,
//! activity-dependent plasticity (gLTP/gLTD), conductance bounds,
//! and multiple gap junction group support.

use brain_core::{
    Connectivity, LearningConfig, LearningRuleType, BCMParams, NetworkConfig,
    NeuronModelType, NeuronSubtype, PopulationConfig, RewardSTDPParams, STDPParams,
    SynapseConfig,
};
use brain_gpu::{GpuDevice, GpuBuffer, GpuNetwork, GpuPopulation, GpuGapJunctionGroup, KernelRegistry};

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

// ── Bidirectional current flow ───────────────────────────────────

#[test]
fn gap_junction_transmit_creates_bidirectional_current() {
    let (device, kernels) = setup();
    let config = pop_config("neurons", 4);
    let pop = GpuPopulation::new_with_positions(&device, &config);

    // Set up voltage differential: neuron 0 at -40mV, neuron 1 at -70mV
    pop.v.set(0, -40.0);
    pop.v.set(1, -70.0);
    pop.v.set(2, -65.0);
    pop.v.set(3, -65.0);

    // Zero external currents
    pop.i_ext.fill(0.0);

    // Create one gap junction: neuron 0 <-> neuron 1 with conductance 0.1
    let gj = GpuGapJunctionGroup::new(
        &device,
        &[0],    // neuron_a
        &[1],    // neuron_b
        0.1,     // initial_g
        0.001,   // g_min
        0.2,     // g_max
    );

    let pipeline = kernels.get("gap_junction_transmit").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    gj.encode_transmit(enc, pipeline, &pop.v, &pop.i_ext);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    let currents = pop.i_ext.read();

    // I_0 = g * (V_1 - V_0) = 0.1 * (-70 - (-40)) = 0.1 * -30 = -3.0
    // I_1 = g * (V_0 - V_1) = 0.1 * (-40 - (-70)) = 0.1 * 30 = +3.0
    assert!((currents[0] - (-3.0)).abs() < 0.01,
        "Neuron 0 should receive negative current, got {}", currents[0]);
    assert!((currents[1] - 3.0).abs() < 0.01,
        "Neuron 1 should receive positive current, got {}", currents[1]);

    // Neurons 2 and 3 should be unaffected
    assert!((currents[2]).abs() < 0.001, "Neuron 2 should have no current");
    assert!((currents[3]).abs() < 0.001, "Neuron 3 should have no current");
}

#[test]
fn gap_junction_current_sums_are_equal_and_opposite() {
    let (device, kernels) = setup();
    let config = pop_config("neurons", 2);
    let pop = GpuPopulation::new_with_positions(&device, &config);

    pop.v.set(0, -50.0);
    pop.v.set(1, -60.0);
    pop.i_ext.fill(0.0);

    let gj = GpuGapJunctionGroup::new(
        &device,
        &[0],
        &[1],
        0.05,
        0.001,
        0.2,
    );

    let pipeline = kernels.get("gap_junction_transmit").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    gj.encode_transmit(enc, pipeline, &pop.v, &pop.i_ext);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    let currents = pop.i_ext.read();
    // I_a + I_b should be zero (conservation of current)
    let sum = currents[0] + currents[1];
    assert!(sum.abs() < 0.001,
        "Bidirectional currents should sum to zero, got {}", sum);
}

// ── Current flows from high to low voltage ───────────────────────

#[test]
fn gap_junction_current_flows_high_to_low() {
    let (device, kernels) = setup();
    let config = pop_config("neurons", 4);
    let pop = GpuPopulation::new_with_positions(&device, &config);

    // Neuron 0 at high voltage, neuron 1 at low voltage
    pop.v.set(0, -30.0);  // high
    pop.v.set(1, -80.0);  // low
    // Neuron 2 and 3 reversed
    pop.v.set(2, -80.0);  // low
    pop.v.set(3, -30.0);  // high
    pop.i_ext.fill(0.0);

    let gj = GpuGapJunctionGroup::new(
        &device,
        &[0, 2],     // neuron_a
        &[1, 3],     // neuron_b
        0.1,
        0.001,
        0.2,
    );

    let pipeline = kernels.get("gap_junction_transmit").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    gj.encode_transmit(enc, pipeline, &pop.v, &pop.i_ext);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    let currents = pop.i_ext.read();

    // High-V neuron 0: receives negative current (current leaves)
    assert!(currents[0] < 0.0, "High-V neuron 0 should lose current, got {}", currents[0]);
    // Low-V neuron 1: receives positive current (current enters)
    assert!(currents[1] > 0.0, "Low-V neuron 1 should gain current, got {}", currents[1]);

    // Reversed pair: neuron 2 (low) gains, neuron 3 (high) loses
    assert!(currents[2] > 0.0, "Low-V neuron 2 should gain current, got {}", currents[2]);
    assert!(currents[3] < 0.0, "High-V neuron 3 should lose current, got {}", currents[3]);
}

#[test]
fn gap_junction_zero_voltage_diff_produces_no_current() {
    let (device, kernels) = setup();
    let config = pop_config("neurons", 2);
    let pop = GpuPopulation::new_with_positions(&device, &config);

    // Same voltage → no current flow
    pop.v.set(0, -65.0);
    pop.v.set(1, -65.0);
    pop.i_ext.fill(0.0);

    let gj = GpuGapJunctionGroup::new(
        &device,
        &[0],
        &[1],
        0.1,
        0.001,
        0.2,
    );

    let pipeline = kernels.get("gap_junction_transmit").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    gj.encode_transmit(enc, pipeline, &pop.v, &pop.i_ext);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    let currents = pop.i_ext.read();
    assert!(currents[0].abs() < 0.001, "Zero voltage diff should produce no current for neuron 0");
    assert!(currents[1].abs() < 0.001, "Zero voltage diff should produce no current for neuron 1");
}

// ── Plasticity: single spike strengthens ─────────────────────────

#[test]
fn gap_junction_plasticity_spike_increases_conductance() {
    let (device, kernels) = setup();
    let config = pop_config("neurons", 4);
    let pop = GpuPopulation::new_with_positions(&device, &config);

    let initial_g = 0.05;
    let gj = GpuGapJunctionGroup::new(
        &device,
        &[0, 2],
        &[1, 3],
        initial_g,
        0.001,
        0.2,
    );

    // Neuron 0 spikes, neuron 2 doesn't spike
    pop.fired.set(0, 1);
    pop.fired.set(1, 0);
    pop.fired.set(2, 0);
    pop.fired.set(3, 0);

    // Low traces (no burst)
    let metal_device = device.metal_device();
    let trace = GpuBuffer::filled(metal_device, 4, 0.1f32);

    let ltp_rate = 0.01;
    let ltd_rate = 0.005;
    let burst_threshold = 0.5;

    let pipeline = kernels.get("gap_junction_plasticity").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    gj.encode_plasticity(enc, pipeline, &pop.fired, &trace, ltp_rate, ltd_rate, burst_threshold);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    let cond = gj.conductance.read();

    // Junction 0 (neurons 0-1): neuron 0 spiked → gLTP applied
    assert!(cond[0] > initial_g,
        "Junction with spike should strengthen: {} > {}", cond[0], initial_g);
    assert!((cond[0] - (initial_g + ltp_rate)).abs() < 0.001,
        "Expected {} + {} = {}, got {}", initial_g, ltp_rate, initial_g + ltp_rate, cond[0]);

    // Junction 1 (neurons 2-3): no spikes → no change
    assert!((cond[1] - initial_g).abs() < 0.001,
        "Junction without spike should be unchanged: {} vs {}", cond[1], initial_g);
}

// ── Plasticity: synchronized burst weakens ───────────────────────

#[test]
fn gap_junction_plasticity_burst_decreases_conductance() {
    let (device, kernels) = setup();
    let config = pop_config("neurons", 2);
    let pop = GpuPopulation::new_with_positions(&device, &config);

    let initial_g = 0.1;
    let gj = GpuGapJunctionGroup::new(
        &device,
        &[0],
        &[1],
        initial_g,
        0.001,
        0.2,
    );

    // Both neurons have high traces (bursting) — but NO spikes
    // This isolates the gLTD effect
    pop.fired.set(0, 0);
    pop.fired.set(1, 0);

    let metal_device = device.metal_device();
    let burst_threshold = 0.5;
    let trace_level = 0.8; // well above threshold
    let trace = GpuBuffer::filled(metal_device, 2, trace_level);

    let ltp_rate = 0.001;
    let ltd_rate = 0.05;

    let pipeline = kernels.get("gap_junction_plasticity").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    gj.encode_plasticity(enc, pipeline, &pop.fired, &trace, ltp_rate, ltd_rate, burst_threshold);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    let cond = gj.conductance.read();

    // gLTD: burst_intensity = min(0.8, 0.8) - 0.5 = 0.3
    // dg = -ltd_rate * burst_intensity = -0.05 * 0.3 = -0.015
    // No gLTP (no spikes), so net change is just gLTD
    let expected = initial_g - ltd_rate * (trace_level - burst_threshold);
    assert!(cond[0] < initial_g,
        "Burst should weaken junction: {} < {}", cond[0], initial_g);
    assert!((cond[0] - expected).abs() < 0.001,
        "Expected {}, got {}", expected, cond[0]);
}

// ── Conductance stays within [g_min, g_max] ─────────────────────

#[test]
fn gap_junction_conductance_clamped_to_bounds() {
    let (device, kernels) = setup();
    let config = pop_config("neurons", 4);
    let pop = GpuPopulation::new_with_positions(&device, &config);

    let g_min = 0.01;
    let g_max = 0.15;

    // Junction 0: conductance near max, will receive large LTP
    // Junction 1: conductance near min, will receive large LTD
    let gj = GpuGapJunctionGroup::new(
        &device,
        &[0, 2],
        &[1, 3],
        0.1, // initial (will be overridden below)
        g_min,
        g_max,
    );

    // Set conductances manually
    gj.conductance.set(0, 0.14); // near max
    gj.conductance.set(1, 0.02); // near min

    // Junction 0: both spike → LTP
    pop.fired.set(0, 1);
    pop.fired.set(1, 1);
    // Junction 1: both burst → LTD
    pop.fired.set(2, 0);
    pop.fired.set(3, 0);

    let metal_device = device.metal_device();
    let mut trace_data = vec![0.1f32; 4];
    trace_data[2] = 0.9; // burst
    trace_data[3] = 0.9; // burst
    let trace = GpuBuffer::from_slice(metal_device, &trace_data);

    let ltp_rate = 0.05;  // large enough to push past g_max
    let ltd_rate = 0.1;   // large enough to push past g_min
    let burst_threshold = 0.5;

    let pipeline = kernels.get("gap_junction_plasticity").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    gj.encode_plasticity(enc, pipeline, &pop.fired, &trace, ltp_rate, ltd_rate, burst_threshold);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    let cond = gj.conductance.read();

    // Junction 0: LTP would push 0.14 + 0.05 = 0.19 > g_max=0.15 → clamped
    assert!((cond[0] - g_max).abs() < 0.001,
        "Conductance should be clamped to g_max={}, got {}", g_max, cond[0]);

    // Junction 1: LTD would push 0.02 - 0.1*(0.9-0.5) = 0.02 - 0.04 = -0.02 < g_min → clamped
    assert!((cond[1] - g_min).abs() < 0.001,
        "Conductance should be clamped to g_min={}, got {}", g_min, cond[1]);
}

// ── Multiple gap junction groups ─────────────────────────────────

#[test]
fn multiple_gap_junction_groups_in_network() {
    let (device, kernels) = setup();

    let net_config = NetworkConfig {
        name: "gj_test".to_string(),
        default_model: NeuronModelType::Izhikevich,
        populations: vec![
            pop_config("pop_a", 10),
            pop_config("pop_b", 10),
        ],
        synapses: vec![
            syn_config("syn_ab", "pop_a", "pop_b"),
        ],
        learning: learning_config(),
        dt: 1.0,
    };

    let mut network = GpuNetwork::from_config(&device, &net_config).unwrap();

    // Group 1: gap junctions within pop_a
    let gj1 = GpuGapJunctionGroup::new(
        &device,
        &[0, 1, 2],
        &[1, 2, 3],
        0.05,
        0.001,
        0.2,
    );

    // Group 2: gap junctions within pop_b
    let gj2 = GpuGapJunctionGroup::new(
        &device,
        &[0, 4],
        &[5, 9],
        0.08,
        0.001,
        0.2,
    );

    network.add_gap_junction_group(gj1, 0).unwrap(); // pop_a
    network.add_gap_junction_group(gj2, 1).unwrap(); // pop_b

    assert_eq!(network.gap_junctions.len(), 2, "Should have 2 gap junction groups");
    assert_eq!(network.gap_junctions[0].count, 3, "Group 1 should have 3 junctions");
    assert_eq!(network.gap_junctions[1].count, 2, "Group 2 should have 2 junctions");

    // Enable gap junctions and run a step
    network.enable_gap_junctions(&device, &kernels, 0.001, 0.005, 0.5).unwrap();
    assert!(network.gap_junctions_enabled);

    // Should be able to step without error
    network.step(&device, &kernels).unwrap();
}

// ── Gap junction init kernel ─────────────────────────────────────

#[test]
fn gap_junction_init_sets_uniform_conductance() {
    let (device, kernels) = setup();

    let gj = GpuGapJunctionGroup::new(
        &device,
        &[0, 1, 2, 3],
        &[1, 2, 3, 4],
        0.05,  // initial
        0.001,
        0.2,
    );

    // Manually mess up conductances
    gj.conductance.set(0, 0.999);
    gj.conductance.set(1, 0.001);

    // Re-initialize via GPU kernel to a new value
    let target_g = 0.08;
    let pipeline = kernels.get("gap_junction_init").unwrap();
    let cb = device.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    gj.encode_init(enc, pipeline, target_g);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();

    let cond = gj.conductance.read();
    for (i, &g) in cond.iter().enumerate() {
        assert!((g - target_g).abs() < 0.001,
            "Junction {} conductance should be {}, got {}", i, target_g, g);
    }
}
