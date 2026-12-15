//! Session J Tests: Multi-Chemical Reward
//!
//! Tests the apply_multi_chemical_reward kernel wiring, ChemicalProfile per-group
//! scaling, and the modulation formula: ach * da * (1 + ne*2) * (1 - serotonin*0.7).

use brain_core::{
    ChemicalProfile, Connectivity, LearningConfig, LearningRuleType, BCMParams,
    NetworkConfig, Neurochemistry, NeuronModelType, NeuronSubtype, PopulationConfig,
    RewardSTDPParams, STDPParams, SynapseConfig,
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

/// Create a simple 2-pop network with 1 synapse group
fn make_simple_net() -> (GpuDevice, KernelRegistry, GpuNetwork) {
    let (device, kernels) = setup();
    let config = NetworkConfig {
        name: "chem_test".to_string(),
        dt: 1.0,
        default_model: NeuronModelType::Izhikevich,
        populations: vec![pop_config("pre", 10), pop_config("post", 10)],
        synapses: vec![syn_config("s0", "pre", "post")],
        learning: learning_config(),
    };
    let network = GpuNetwork::from_config(&device, &config).unwrap();
    (device, kernels, network)
}

/// Create a 3-pop, 3-group network for multi-group tests
fn make_multi_group_net() -> (GpuDevice, KernelRegistry, GpuNetwork) {
    let (device, kernels) = setup();
    let config = NetworkConfig {
        name: "multi_chem".to_string(),
        dt: 1.0,
        default_model: NeuronModelType::Izhikevich,
        populations: vec![
            pop_config("input", 10),
            pop_config("middle", 10),
            pop_config("output", 10),
        ],
        synapses: vec![
            syn_config("in_mid", "input", "middle"),
            syn_config("mid_out", "middle", "output"),
            syn_config("recurrent", "middle", "middle"),
        ],
        learning: learning_config(),
    };
    let network = GpuNetwork::from_config(&device, &config).unwrap();
    (device, kernels, network)
}

/// Set uniform eligibility on all synapses in a group
fn set_eligibility(net: &GpuNetwork, group_idx: usize, value: f32) {
    net.synapses[group_idx].eligibility.fill(value);
}

/// Snapshot all weights from a synapse group
fn read_weights(net: &GpuNetwork, group_idx: usize) -> Vec<f32> {
    net.synapses[group_idx].weights.read()
}

// ── Single-chemical reward changes weights ────────────────────────

#[test]
fn dopamine_reward_increases_weights_with_positive_eligibility() {
    let (device, kernels, network) = make_simple_net();

    // Set positive eligibility → positive dopamine should increase weights
    set_eligibility(&network, 0, 0.1);
    let before = read_weights(&network, 0);

    let chemicals = Neurochemistry {
        dopamine: 1.0,
        norepinephrine: 0.0,
        acetylcholine: 1.0,
        serotonin: 0.0,
    };
    network
        .apply_chemical_reward(&device, &kernels, 0, &chemicals)
        .unwrap();

    let after = read_weights(&network, 0);

    // modulation = ach(1.0) * da(1.0) * (1 + 0*2) * (1 - 0*0.7) = 1.0
    // dw = 0.1 * 1.0 = 0.1, so weights should increase by 0.1
    let increased = after.iter().zip(before.iter()).any(|(a, b)| *a > *b);
    assert!(increased, "Positive DA + positive eligibility should increase weights");
}

#[test]
fn negative_dopamine_decreases_weights_with_positive_eligibility() {
    let (device, kernels, network) = make_simple_net();

    set_eligibility(&network, 0, 0.1);
    let before = read_weights(&network, 0);

    let chemicals = Neurochemistry {
        dopamine: -1.0,
        norepinephrine: 0.0,
        acetylcholine: 1.0,
        serotonin: 0.0,
    };
    network
        .apply_chemical_reward(&device, &kernels, 0, &chemicals)
        .unwrap();

    let after = read_weights(&network, 0);

    let decreased = after.iter().zip(before.iter()).any(|(a, b)| *a < *b);
    assert!(decreased, "Negative DA + positive eligibility should decrease weights");
}

// ── Multi-chemical modulation formula ─────────────────────────────

#[test]
fn modulation_formula_matches_expected_value() {
    let (device, kernels, network) = make_simple_net();

    // Set known eligibility and weights
    let elig_val = 0.2;
    set_eligibility(&network, 0, elig_val);
    network.synapses[0].weights.fill(0.5);

    let chemicals = Neurochemistry {
        dopamine: 0.8,
        norepinephrine: 0.5,
        acetylcholine: 0.9,
        serotonin: 0.3,
    };
    network
        .apply_chemical_reward(&device, &kernels, 0, &chemicals)
        .unwrap();

    // Expected: ach(0.9) * da(0.8) * (1 + 0.5*2) * (1 - 0.3*0.7)
    //         = 0.9 * 0.8 * 2.0 * 0.79
    //         = 1.1376
    let expected_modulation = 0.9 * 0.8 * (1.0 + 0.5 * 2.0) * (1.0 - 0.3 * 0.7);
    let expected_dw = elig_val * expected_modulation;
    let expected_weight = 0.5 + expected_dw;

    let after = read_weights(&network, 0);
    let sample = after[0];
    let diff = (sample - expected_weight).abs();

    assert!(
        diff < 0.01,
        "Weight should be ~{expected_weight:.4} (modulation={expected_modulation:.4}, dw={expected_dw:.4}), got {sample:.4} (diff={diff:.6})"
    );
}

#[test]
fn modulation_formula_zero_chemicals_no_change() {
    let (device, kernels, network) = make_simple_net();

    set_eligibility(&network, 0, 0.5);
    let before = read_weights(&network, 0);

    // All chemicals zero → modulation = 0 * 0 * (1+0) * (1-0) = 0
    let chemicals = Neurochemistry::none();
    network
        .apply_chemical_reward(&device, &kernels, 0, &chemicals)
        .unwrap();

    let after = read_weights(&network, 0);

    for (i, (a, b)) in after.iter().zip(before.iter()).enumerate() {
        assert!(
            (*a - *b).abs() < 1e-6,
            "Zero chemicals should not change weights, w[{i}]: {b} → {a}"
        );
    }
}

// ── Norepinephrine amplifies learning ─────────────────────────────

#[test]
fn norepinephrine_amplifies_weight_change() {
    let (device, kernels, network) = make_simple_net();

    // Run WITHOUT norepinephrine
    set_eligibility(&network, 0, 0.1);
    network.synapses[0].weights.fill(0.5);
    let chem_no_ne = Neurochemistry {
        dopamine: 0.5,
        norepinephrine: 0.0,
        acetylcholine: 1.0,
        serotonin: 0.0,
    };
    network
        .apply_chemical_reward(&device, &kernels, 0, &chem_no_ne)
        .unwrap();
    let after_no_ne = read_weights(&network, 0);
    let dw_no_ne = (after_no_ne[0] - 0.5).abs();

    // Run WITH norepinephrine (reset state first)
    set_eligibility(&network, 0, 0.1);
    network.synapses[0].weights.fill(0.5);
    let chem_with_ne = Neurochemistry {
        dopamine: 0.5,
        norepinephrine: 1.0,
        acetylcholine: 1.0,
        serotonin: 0.0,
    };
    network
        .apply_chemical_reward(&device, &kernels, 0, &chem_with_ne)
        .unwrap();
    let after_with_ne = read_weights(&network, 0);
    let dw_with_ne = (after_with_ne[0] - 0.5).abs();

    // NE=1.0 → salience_boost = 3.0 (vs 1.0 without), so dw should be ~3x larger
    assert!(
        dw_with_ne > dw_no_ne * 2.5,
        "NE should amplify learning: dw_no_ne={dw_no_ne:.6}, dw_with_ne={dw_with_ne:.6}"
    );
}

// ── Serotonin dampens learning ────────────────────────────────────

#[test]
fn serotonin_dampens_weight_change() {
    let (device, kernels, network) = make_simple_net();

    // Run WITHOUT serotonin
    set_eligibility(&network, 0, 0.1);
    network.synapses[0].weights.fill(0.5);
    let chem_no_5ht = Neurochemistry {
        dopamine: 0.5,
        norepinephrine: 0.0,
        acetylcholine: 1.0,
        serotonin: 0.0,
    };
    network
        .apply_chemical_reward(&device, &kernels, 0, &chem_no_5ht)
        .unwrap();
    let after_no_5ht = read_weights(&network, 0);
    let dw_no_5ht = (after_no_5ht[0] - 0.5).abs();

    // Run WITH serotonin
    set_eligibility(&network, 0, 0.1);
    network.synapses[0].weights.fill(0.5);
    let chem_with_5ht = Neurochemistry {
        dopamine: 0.5,
        norepinephrine: 0.0,
        acetylcholine: 1.0,
        serotonin: 1.0,
    };
    network
        .apply_chemical_reward(&device, &kernels, 0, &chem_with_5ht)
        .unwrap();
    let after_with_5ht = read_weights(&network, 0);
    let dw_with_5ht = (after_with_5ht[0] - 0.5).abs();

    // 5HT=1.0 → dampen = 0.3 (vs 1.0 without), so dw should be ~0.3x
    assert!(
        dw_with_5ht < dw_no_5ht * 0.5,
        "Serotonin should dampen learning: dw_no_5ht={dw_no_5ht:.6}, dw_with_5ht={dw_with_5ht:.6}"
    );
}

// ── Acetylcholine gates learning ──────────────────────────────────

#[test]
fn acetylcholine_zero_blocks_learning() {
    let (device, kernels, network) = make_simple_net();

    set_eligibility(&network, 0, 0.5);
    let before = read_weights(&network, 0);

    // ACh=0 → learning_gate=0, modulation = 0 * da * ... = 0
    let chemicals = Neurochemistry {
        dopamine: 1.0,
        norepinephrine: 1.0,
        acetylcholine: 0.0,
        serotonin: 0.0,
    };
    network
        .apply_chemical_reward(&device, &kernels, 0, &chemicals)
        .unwrap();

    let after = read_weights(&network, 0);

    for (i, (a, b)) in after.iter().zip(before.iter()).enumerate() {
        assert!(
            (*a - *b).abs() < 1e-6,
            "ACh=0 should block all learning, w[{i}]: {b} → {a}"
        );
    }
}

// ── All groups receive chemicals ──────────────────────────────────

#[test]
fn apply_all_chemical_reward_modifies_all_groups() {
    let (device, kernels, network) = make_multi_group_net();

    // Set eligibility on all 3 groups
    for i in 0..3 {
        set_eligibility(&network, i, 0.1);
    }
    let before: Vec<Vec<f32>> = (0..3).map(|i| read_weights(&network, i)).collect();

    let chemicals = Neurochemistry::reward(0.8);
    let profiles = vec![
        ChemicalProfile::input_encoding(),
        ChemicalProfile::prediction(),
        ChemicalProfile::recurrent(),
    ];

    network
        .apply_all_chemical_reward(&device, &kernels, &chemicals, &profiles)
        .unwrap();

    let after: Vec<Vec<f32>> = (0..3).map(|i| read_weights(&network, i)).collect();

    // Every group should have changed weights
    for group_idx in 0..3 {
        let changed = after[group_idx]
            .iter()
            .zip(before[group_idx].iter())
            .any(|(a, b)| (*a - *b).abs() > 1e-6);
        assert!(
            changed,
            "Group {group_idx} weights should have changed after apply_all_chemical_reward"
        );
    }
}

#[test]
fn apply_all_uses_per_group_profiles() {
    let (device, kernels, network) = make_multi_group_net();

    // Set identical eligibility on all groups
    for i in 0..3 {
        set_eligibility(&network, i, 0.1);
        network.synapses[i].weights.fill(0.5);
    }

    let chemicals = Neurochemistry {
        dopamine: 1.0,
        norepinephrine: 1.0,
        acetylcholine: 1.0,
        serotonin: 0.0,
    };
    let profiles = vec![
        ChemicalProfile::input_encoding(), // DA=0.3
        ChemicalProfile::prediction(),     // DA=1.0
        ChemicalProfile::recurrent(),      // DA=0.5
    ];

    network
        .apply_all_chemical_reward(&device, &kernels, &chemicals, &profiles)
        .unwrap();

    // Read weight changes — prediction group (DA=1.0) should change most
    let dw: Vec<f32> = (0..3)
        .map(|i| {
            let w = read_weights(&network, i);
            (w[0] - 0.5).abs()
        })
        .collect();

    // prediction (group 1) > recurrent (group 2) > input_encoding (group 0) in DA scale
    // But NE also differs, so check prediction is largest overall
    assert!(
        dw[1] > dw[0],
        "Prediction group (full DA) should change more than input encoding: dw[0]={:.6}, dw[1]={:.6}",
        dw[0], dw[1]
    );
}

// ── Weight bounds respected ───────────────────────────────────────

#[test]
fn weights_clamped_to_bounds_under_multi_chemical() {
    let (device, kernels, network) = make_simple_net();

    // Set weights near max and large positive eligibility
    network.synapses[0].weights.fill(0.95);
    set_eligibility(&network, 0, 1.0);

    // Max amplification: all chemicals at 1.0
    // modulation = 1.0 * 1.0 * 3.0 * 0.3 = 0.9
    // dw = 1.0 * 0.9 = 0.9, so 0.95 + 0.9 = 1.85 should be clamped to w_max=1.0
    let chemicals = Neurochemistry {
        dopamine: 1.0,
        norepinephrine: 1.0,
        acetylcholine: 1.0,
        serotonin: 0.0,
    };
    network
        .apply_chemical_reward(&device, &kernels, 0, &chemicals)
        .unwrap();

    let after = read_weights(&network, 0);
    for (i, &w) in after.iter().enumerate() {
        assert!(
            w <= network.synapses[0].w_max,
            "w[{i}]={w} exceeds w_max={}",
            network.synapses[0].w_max
        );
        assert!(
            w >= network.synapses[0].w_min,
            "w[{i}]={w} below w_min={}",
            network.synapses[0].w_min
        );
    }
}

// ── Session F: Parameterized multiplier tests ───────────────────

#[test]
fn custom_ne_multiplier_changes_weight_magnitude() {
    // Higher NE multiplier → stronger amplification → bigger weight change
    // Use small eligibility (0.05) to avoid w_max clamping
    let (device, kernels, mut net_low) = make_simple_net();
    let (_, _, mut net_high) = make_simple_net();

    net_low.ne_multiplier = 1.0;  // 1x: salience_boost = 1 + NE * 1.0
    net_high.ne_multiplier = 5.0; // 5x: salience_boost = 1 + NE * 5.0

    set_eligibility(&net_low, 0, 0.05);
    set_eligibility(&net_high, 0, 0.05);

    let chemicals = Neurochemistry {
        dopamine: 0.5,
        norepinephrine: 0.5,
        acetylcholine: 1.0,
        serotonin: 0.0,
    };

    let before = read_weights(&net_low, 0);
    net_low.apply_chemical_reward(&device, &kernels, 0, &chemicals).unwrap();
    let after_low = read_weights(&net_low, 0);
    let dw_low = (after_low[0] - before[0]).abs();

    net_high.apply_chemical_reward(&device, &kernels, 0, &chemicals).unwrap();
    let after_high = read_weights(&net_high, 0);
    let dw_high = (after_high[0] - before[0]).abs();

    assert!(
        dw_high > dw_low,
        "Higher NE multiplier should produce larger weight change: dw_high={dw_high} vs dw_low={dw_low}"
    );
}

#[test]
fn custom_serotonin_multiplier_changes_dampening() {
    // Higher serotonin multiplier → stronger dampening → smaller weight change
    // Use small eligibility (0.05) to avoid w_max clamping
    let (device, kernels, mut net_low) = make_simple_net();
    let (_, _, mut net_high) = make_simple_net();

    net_low.serotonin_multiplier = 0.2;  // Mild dampening
    net_high.serotonin_multiplier = 0.9; // Strong dampening

    set_eligibility(&net_low, 0, 0.05);
    set_eligibility(&net_high, 0, 0.05);

    let chemicals = Neurochemistry {
        dopamine: 0.5,
        norepinephrine: 0.0,
        acetylcholine: 1.0,
        serotonin: 1.0, // Full serotonin to show dampening difference
    };

    let before = read_weights(&net_low, 0);
    net_low.apply_chemical_reward(&device, &kernels, 0, &chemicals).unwrap();
    let after_low = read_weights(&net_low, 0);
    let dw_low = (after_low[0] - before[0]).abs();

    net_high.apply_chemical_reward(&device, &kernels, 0, &chemicals).unwrap();
    let after_high = read_weights(&net_high, 0);
    let dw_high = (after_high[0] - before[0]).abs();

    assert!(
        dw_low > dw_high,
        "Higher serotonin multiplier should produce smaller weight change: dw_low={dw_low} vs dw_high={dw_high}"
    );
}
