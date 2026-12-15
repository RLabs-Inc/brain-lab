//! Legacy GpuNetwork reward tests. Only injected currents produce the spike
//! history, and only the normal learning path writes traces or eligibility.
use brain_core::{
    ChemicalProfile, Connectivity, LearningRuleType, NetworkConfig, Neurochemistry, NeuronSubtype,
    PopulationConfig, Result, SynapseConfig,
};
use brain_gpu::{GpuBuffer, GpuDevice, GpuNetwork, Injection, KernelRegistry};

fn topology(rule: LearningRuleType) -> NetworkConfig {
    let mut link =
        SynapseConfig::new("pair", "pre", "post", Connectivity::OneToOne).with_weight(0.5);
    link.gain = 0.0; // Control spike timing independently of transmission.
    let mut config = NetworkConfig::new("reward")
        .add_population(PopulationConfig::new(
            "pre",
            3,
            NeuronSubtype::RegularSpiking,
        ))
        .add_population(PopulationConfig::new(
            "post",
            3,
            NeuronSubtype::RegularSpiking,
        ))
        .add_synapse(link);
    config.learning.rule = rule;
    config
}

fn paired_spikes(device: &GpuDevice, kernels: &KernelRegistry, net: &mut GpuNetwork) -> Result<()> {
    let inject = |pop_idx, index| Injection {
        pop_idx,
        neuron_indices: vec![index],
        currents: vec![250.0],
    };
    // Edge 0 sees pre then post, edge 1 sees post then pre, edge 2 is silent.
    for (pre, post) in [(0, 1), (1, 0)] {
        net.inject_and_cascade(device, kernels, &[inject(0, pre), inject(1, post)], 2)?;
        for (pop, index) in net.populations.iter().zip([pre, post]) {
            let mut expected = [0; 3];
            expected[index as usize] = 1;
            assert_eq!(pop.fired.as_slice(), expected);
        }
    }
    Ok(())
}

#[test]
fn dopamine_sign_reverses_changes_after_identical_spikes() -> Result<()> {
    let mut device = GpuDevice::new()?;
    let kernels = KernelRegistry::new(&mut device)?;
    for sign in [1.0, -1.0, 0.0] {
        let config = topology(LearningRuleType::RewardSTDP);
        let mut net = GpuNetwork::from_config_gpu(&device, &kernels, &config, 7)?;
        paired_spikes(&device, &kernels, &mut net)?;
        let group = &net.synapses[0];
        assert_eq!(group.weights.read(), [0.5; 3]);
        let eligibility = group.eligibility.read();
        // The first spike's trace has decayed for two ticks at the second spike.
        assert!((eligibility[0] - 0.01 * 0.95 * 0.95).abs() < 1e-6);
        assert!((eligibility[1] + 0.012 * 0.95 * 0.95).abs() < 1e-6);
        assert_eq!(eligibility[2], 0.0);
        assert!(net
            .apply_all_chemical_reward(&device, &kernels, &Neurochemistry::reward(sign), &[])
            .is_err());
        net.apply_all_chemical_reward(
            &device,
            &kernels,
            &Neurochemistry::reward(sign),
            &[ChemicalProfile::default()],
        )?;
        let after = group.weights.read();
        for i in 0..3 {
            let expected = 0.5 + 0.8 * sign * eligibility[i];
            assert!((after[i] - expected).abs() < 1e-6);
        }
    }
    Ok(())
}

#[test]
fn delayed_scalar_reward_uses_decayed_credit_and_configured_learning_rate() -> Result<()> {
    let mut device = GpuDevice::new()?;
    let kernels = KernelRegistry::new(&mut device)?;
    let mut config = topology(LearningRuleType::RewardSTDP);
    let params = &mut config.learning.reward_stdp;
    params.stdp.a_plus = 0.125;
    params.stdp.a_minus = 0.0625;
    params.stdp.trace_decay = 0.5;
    params.eligibility_decay = 0.75;
    params.reward_decay = 0.5;
    config.learning.learning_rate = 0.25;

    for mut net in [
        GpuNetwork::from_config(&device, &config)?,
        GpuNetwork::from_config_gpu(&device, &kernels, &config, 7)?,
    ] {
        paired_spikes(&device, &kernels, &mut net)?;
        net.send_reward(-0.5);
        net.step(&device, &kernels)?;
        assert_eq!(net.total_spikes(), 0);
        assert_eq!(net.get_reward(), -0.25);
        let credit = [0.125 * 0.25 * 0.75, -0.0625 * 0.25 * 0.75, 0.0];
        assert_eq!(net.synapses[0].eligibility.read(), credit);
        assert_eq!(
            net.synapses[0].weights.read(),
            credit.map(|e| 0.5 - 0.5 * e * 0.25)
        );
    }
    Ok(())
}

#[test]
fn pruned_and_static_pairs_cannot_earn_credit() -> Result<()> {
    let mut device = GpuDevice::new()?;
    let kernels = KernelRegistry::new(&mut device)?;
    let mut config = topology(LearningRuleType::RewardSTDP);
    // Zero is reserved for pruned slots, below this group's active weight floor.
    config.synapses[0].weight_bounds = Some((0.1, 1.0));
    let fixed = config.synapses[0].clone().static_weights();
    config.synapses.push(fixed);
    let mut net = GpuNetwork::from_config_gpu(&device, &kernels, &config, 7)?;
    net.synapses[0].active = Some(GpuBuffer::from_slice(device.metal_device(), &[0, 1, 1]));
    net.synapses[0].zero_pruned_weights();
    paired_spikes(&device, &kernels, &mut net)?;
    assert_eq!(net.synapses[0].eligibility.get(0), 0.0);
    assert!(net.synapses[0].eligibility.get(1) < 0.0);
    // The second slot is pruned after the spikes but before delayed reward.
    net.synapses[0].active.as_ref().unwrap().set(1, 0);
    net.synapses[0].zero_pruned_weights();
    net.apply_all_chemical_reward(
        &device,
        &kernels,
        &Neurochemistry::reward(-1.0),
        &[ChemicalProfile::default()],
    )?;
    assert_eq!(net.synapses[0].weights.read(), [0.0, 0.0, 0.5]);
    assert_eq!(net.synapses[0].eligibility.read(), [0.0; 3]);
    net.send_reward(1.0);
    net.step(&device, &kernels)?;
    assert_eq!(net.synapses[0].weights.read(), [0.0, 0.0, 0.5]);
    assert_eq!(net.synapses[1].eligibility.read(), [0.0; 3]);
    assert_eq!(net.synapses[1].weights.read(), [0.5; 3]);
    Ok(())
}

#[test]
fn disabling_learning_freezes_pending_credit() -> Result<()> {
    let mut device = GpuDevice::new()?;
    let kernels = KernelRegistry::new(&mut device)?;
    let mut net = GpuNetwork::from_config(&device, &topology(LearningRuleType::RewardSTDP))?;
    paired_spikes(&device, &kernels, &mut net)?;
    let pending = net.synapses[0].eligibility.read();
    assert!(pending[0] > 0.0);
    net.learning_enabled = false;
    net.send_reward(1.0);
    net.step(&device, &kernels)?;
    net.apply_chemical_reward(&device, &kernels, 0, &Neurochemistry::reward(1.0))?;
    assert_eq!(net.synapses[0].weights.read(), [0.5; 3]);
    assert_eq!(net.synapses[0].eligibility.read(), pending);
    Ok(())
}

#[test]
fn plain_stdp_updates_immediately_and_none_keeps_weights_fixed() -> Result<()> {
    let mut device = GpuDevice::new()?;
    let kernels = KernelRegistry::new(&mut device)?;
    for rule in [LearningRuleType::STDP, LearningRuleType::None] {
        let mut net = GpuNetwork::from_config_gpu(&device, &kernels, &topology(rule), 7)?;
        paired_spikes(&device, &kernels, &mut net)?;
        assert_eq!(net.synapses[0].eligibility.read(), [0.0; 3]);
        let weights = net.synapses[0].weights.read();
        if rule == LearningRuleType::STDP {
            assert!(weights[0] > 0.5 && weights[1] < 0.5);
        } else {
            assert_eq!(weights, [0.5; 3]);
        }
    }
    Ok(())
}
