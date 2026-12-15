//! Autoregressive sampling for the epoch-based text experiment.

use brain_core::{BrainError, LearningRuleType, Result};
use brain_gpu::{GpuDevice, GpuNetwork, Injection, KernelRegistry, MeasurementState, TokenEncoder};
use brain_tasks::TextConfig;
use brain_viz::CharPrediction;

pub fn validate_prompt(encoder: &TokenEncoder, prompt: &str) -> Result<()> {
    if prompt.is_empty() {
        return Err(BrainError::InvalidConfig(
            "Generation needs a nonempty prompt".into(),
        ));
    }
    for (position, ch) in prompt.chars().enumerate() {
        if encoder.get_base(ch).is_none_or(Vec::is_empty) {
            return Err(BrainError::InvalidConfig(format!(
                "Prompt character {} ({ch:?}) has no encoding in the training vocabulary",
                position + 1,
            )));
        }
    }
    Ok(())
}

/// Replay the entire prompt on a fresh network state. Stop early on silence
/// or a tie so an arbitrary vocabulary entry cannot become the next input.
pub fn generate(
    network: &mut GpuNetwork,
    device: &GpuDevice,
    kernels: &KernelRegistry,
    encoder: &TokenEncoder,
    config: &TextConfig,
    prompt: &str,
    limit: usize,
) -> Result<Vec<CharPrediction>> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    validate_prompt(encoder, prompt)?;

    with_frozen_network(network, device, kernels, |network| {
        for ch in prompt.chars() {
            inject(network, device, kernels, encoder, config, ch)?;
        }
        let mut generated = Vec::new();
        for index in 0..limit {
            let traces = network.synapses[1].post_trace.as_slice();
            let scores = encoder.predict_from_traces(traces);
            let Some(prediction) = choose(scores) else {
                break;
            };
            if index + 1 < limit {
                inject(network, device, kernels, encoder, config, prediction.chosen)?;
            }
            generated.push(prediction);
        }
        Ok(generated)
    })
}

/// Deliver the same clean input for training replay and autoregressive generation.
pub(super) fn inject(
    network: &mut GpuNetwork,
    device: &GpuDevice,
    kernels: &KernelRegistry,
    encoder: &TokenEncoder,
    config: &TextConfig,
    ch: char,
) -> Result<()> {
    let indices = encoder
        .get_base(ch)
        .filter(|indices| !indices.is_empty())
        .ok_or_else(|| BrainError::InvalidConfig(format!("Missing encoding for {ch:?}")))?;
    MeasurementState::zero_traces(&network.synapses[1].post_trace);
    let mut input = Injection {
        pop_idx: 0,
        neuron_indices: indices.clone(),
        currents: vec![0.0; indices.len()],
    };
    for &amplitude in &config.signal.pattern {
        // inject_and_cascade skips the first current reset.
        for population in &network.populations {
            population.i_ext.fill(0.0);
        }
        input.currents.fill(amplitude);
        network.inject_and_cascade(
            device,
            kernels,
            std::slice::from_ref(&input),
            config.max_waves,
        )?;
    }
    Ok(())
}

pub(super) fn with_frozen_network<T>(
    network: &mut GpuNetwork,
    device: &GpuDevice,
    kernels: &KernelRegistry,
    sample: impl FnOnce(&mut GpuNetwork) -> Result<T>,
) -> Result<T> {
    // The epoch loop resets neuron state at its next iteration, but keeps
    // weights, eligibility, gap conductances and short-term plasticity (STP).
    // Use temporary STP buffers so sample length cannot affect later training.
    let stp = network.stp_enabled.then(|| {
        network
            .synapses
            .iter_mut()
            .map(|s| (s.facilitation.take(), s.depression.take()))
            .collect::<Vec<_>>()
    });
    let td = network.td_state.take();
    let rule = network.learning_rule;
    let enabled = network.learning_enabled;
    // step_internal gates trace updates on learning_enabled. None keeps
    // the traces readable while skipping both STDP and reward application.
    network.learning_enabled = true;
    network.learning_rule = LearningRuleType::None;

    let result = (|| {
        network.reset_gpu(device, kernels)?;
        if stp.is_some() {
            network.enable_stp(
                device,
                kernels,
                network.tau_f,
                network.tau_d,
                network.u_base,
            )?;
        }
        sample(network)
    })();

    network.learning_rule = rule;
    network.learning_enabled = enabled;
    network.td_state = td;
    if let Some(saved) = stp {
        for (synapse, (facilitation, depression)) in network.synapses.iter_mut().zip(saved) {
            synapse.facilitation = facilitation;
            synapse.depression = depression;
        }
    }
    result
}

/// A ranking alone does not establish that the network produced a response.
/// TokenEncoder's score order on ties depends on its internal hash map.
pub(super) fn winner(scores: &[(char, f32)]) -> Option<char> {
    let (&(ch, best), rest) = scores.split_first()?;
    (best.is_finite()
        && best > 0.0
        && rest
            .iter()
            .all(|&(_, score)| score.is_finite() && score < best))
    .then_some(ch)
}

fn choose(mut scores: Vec<(char, f32)>) -> Option<CharPrediction> {
    let chosen = winner(&scores)?;
    let confidence = scores[0].1;
    scores.truncate(3);
    Some(CharPrediction {
        chosen,
        confidence,
        top3: scores,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::{
        Connectivity, NetworkConfig, NeuronSubtype, PopulationConfig, SynapseConfig, TokenEncoding,
    };

    #[test]
    fn prompt_validation_includes_the_prefix_and_counts_unicode_characters() {
        let encoder = TokenEncoder::new("éa", 2, TokenEncoding::Contiguous, 0);
        validate_prompt(&encoder, "éa").unwrap();
        let error = validate_prompt(&encoder, "éxa").unwrap_err().to_string();
        assert!(error.contains("2 ('x')"), "{error}");
        assert!(validate_prompt(&encoder, "").is_err());
    }

    #[test]
    fn ties_and_silence_never_become_inputs() {
        assert!(choose(vec![]).is_none());
        assert!(choose(vec![(' ', 0.0)]).is_none());
        assert!(choose(vec![('a', 1.0), ('b', 1.0)]).is_none());
        assert_eq!(choose(vec![('a', 1.0), ('b', 0.25)]).unwrap().chosen, 'a');
    }

    #[test]
    fn replay_never_scores_silence_a_tie_or_invalid_traces_as_a_character() {
        let encoder = TokenEncoder::new("?ab", 3, TokenEncoding::Contiguous, 0);
        for traces in [
            [0.0; 3],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, f32::NAN],
            [f32::INFINITY, 0.0, 1.0],
        ] {
            let scores = encoder.predict_from_traces(&traces);
            assert_eq!(winner(&scores), None);
            assert!(choose(scores).is_none());
        }
        let scores = encoder.predict_from_traces(&[1.0, 0.0, 0.0]);
        assert_eq!(winner(&scores), Some('?'));
        assert_eq!(choose(scores).unwrap().chosen, '?');
    }

    #[test]
    fn generation_conditions_on_the_full_prompt_and_preserves_training_state() -> Result<()> {
        let mut device = GpuDevice::new()?;
        let kernels = KernelRegistry::new(&mut device)?;
        let encoder = TokenEncoder::new("xya", 3, TokenEncoding::Contiguous, 0);

        // Three independent input → middle → output paths. The two-stage
        // spike delay makes the first prompt character arrive during the second.
        let mut topology = NetworkConfig::new("prompt");
        for name in ["input", "middle", "output"] {
            topology = topology.add_population(PopulationConfig::new(
                name,
                3,
                NeuronSubtype::RegularSpiking,
            ));
        }
        for (from, to) in [("input", "middle"), ("middle", "output")] {
            let mut link =
                SynapseConfig::new(from, from, to, Connectivity::OneToOne).with_weight(0.5);
            link.gain = 500.0;
            topology = topology.add_synapse(link);
        }
        let mut net = GpuNetwork::from_config_gpu(&device, &kernels, &topology, 0)?;
        net.learning_enabled = true;
        net.learning_rule = LearningRuleType::RewardSTDP;
        net.send_reward(0.75);
        net.enable_td(0.05);
        net.td_state.as_mut().unwrap().expected_reward = 0.625;
        net.synapses[0].eligibility.fill(0.25);
        // Stale output activity must not enter a newly prompted generation.
        net.synapses[1].post_trace.fill(100.0);
        net.populations[2].v.fill(40.0);

        let config = TextConfig::default();
        // Replay must start from rest, then retain context within the sequence.
        with_frozen_network(&mut net, &device, &kernels, |network| {
            assert_eq!(network.learning_rule, LearningRuleType::None);
            for (ch, expected) in [('x', None), ('a', Some('x'))] {
                inject(network, &device, &kernels, &encoder, &config, ch)?;
                let scores = encoder.predict_from_traces(network.synapses[1].post_trace.as_slice());
                assert_eq!(winner(&scores), expected);
            }
            Ok(())
        })?;
        for group in &net.synapses {
            assert_eq!(group.weights.read(), vec![0.5; 3]);
        }
        assert_eq!(net.synapses[0].eligibility.read(), vec![0.25; 3]);
        assert_eq!(net.learning_rule, LearningRuleType::RewardSTDP);

        for (prompt, expected) in [("xa", 'x'), ("ya", 'y'), ("xa", 'x')] {
            let sample = generate(&mut net, &device, &kernels, &encoder, &config, prompt, 1)?;
            assert_eq!(sample.len(), 1);
            assert_eq!(sample[0].chosen, expected);
        }
        let continuation = generate(&mut net, &device, &kernels, &encoder, &config, "xa", 3)?;
        assert_eq!(
            continuation.iter().map(|p| p.chosen).collect::<String>(),
            "xax"
        );
        assert_eq!(net.learning_rule, LearningRuleType::RewardSTDP);
        assert!(net.learning_enabled);
        assert_eq!(net.get_reward(), 0.75);
        assert_eq!(net.td_state.as_ref().unwrap().expected_reward, 0.625);
        assert_eq!(net.synapses[0].eligibility.read(), vec![0.25; 3]);
        for group in &net.synapses {
            assert_eq!(group.weights.read(), vec![0.5; 3]);
        }
        net.enable_v2(&device, &kernels, 1.0)?;
        net.enable_stp(&device, &kernels, 100.0, 100.0, 0.2)?;
        net.synapses[0].depression.as_ref().unwrap().fill(0.125);
        generate(&mut net, &device, &kernels, &encoder, &config, "xa", 3)?;
        let error = with_frozen_network(&mut net, &device, &kernels, |_| {
            Err::<(), _>(BrainError::Task("interrupted".into()))
        });
        assert!(matches!(error, Err(BrainError::Task(_))));
        assert_eq!(net.learning_rule, LearningRuleType::RewardSTDP);
        assert_eq!(net.td_state.as_ref().unwrap().expected_reward, 0.625);
        assert_eq!(
            net.synapses[0].depression.as_ref().unwrap().read(),
            vec![0.125; 3]
        );
        Ok(())
    }
}
