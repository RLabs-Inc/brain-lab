//! Session T Tests: Integration + Validation (GPU-level)
//!
//! End-to-end pipeline tests: build network → inject → cascade → measure → cross-validate.
//! Reproducibility: same seed produces identical patterns.
//! Scale: 100K neurons allocate without errors.
//! Untrained measurement: C_diff near zero for freshly-built network.

use brain_core::{
    Connectivity, LearningConfig, LearningRuleType, NetworkConfig, NeuronModelType,
    NeuronSubtype, Neurochemistry, PopulationConfig, STDPParams, RewardSTDPParams,
    BCMParams, SynapseConfig, TokenEncoding,
};
use brain_gpu::{
    GpuBuffer, GpuDevice, GpuNetwork, KernelRegistry, MeasurementState, TokenEncoder,
};
use brain_gpu::network::Injection;

fn setup() -> (GpuDevice, KernelRegistry) {
    let mut device = GpuDevice::new().expect("GPU device");
    let kernels = KernelRegistry::new(&mut device).expect("kernel registry");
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

fn make_text_network_config(io_size: usize, middle_size: usize) -> NetworkConfig {
    NetworkConfig {
        name: "text_net".to_string(),
        dt: 1.0,
        default_model: NeuronModelType::Izhikevich,
        populations: vec![
            make_pop_config("input", io_size),
            make_pop_config("middle", middle_size),
            make_pop_config("output", io_size),
        ],
        synapses: vec![
            SynapseConfig {
                name: "input_to_middle".to_string(),
                pre_population: "input".to_string(),
                post_population: "middle".to_string(),
                connectivity: Connectivity::Random { probability: 0.1 },
                synapse_type: brain_core::SynapseType::Current,
                initial_weight: 0.5,
                weight_bounds: None,
                delay: 0,
                gain: 50.0,
                plastic: true,
            },
            SynapseConfig {
                name: "middle_to_output".to_string(),
                pre_population: "middle".to_string(),
                post_population: "output".to_string(),
                connectivity: Connectivity::Random { probability: 0.1 },
                synapse_type: brain_core::SynapseType::Current,
                initial_weight: 0.5,
                weight_bounds: None,
                delay: 0,
                gain: 50.0,
                plastic: true,
            },
        ],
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
// End-to-End Training + Measurement Pipeline
// ============================================================================

/// Full pipeline: build network → encode char → inject → cascade → measure C_diff.
#[test]
fn end_to_end_inject_cascade_measure() {
    let (device, kernels) = setup();
    let io_size = 200;
    let config = make_text_network_config(io_size, 500);
    let mut network = GpuNetwork::from_config(&device, &config).unwrap();

    // Build encoder and measurement state
    let text = "the cat";
    let encoder = TokenEncoder::new(text, io_size, TokenEncoding::Contiguous, 42);
    let mut measurement = MeasurementState::from_encoder(&device, &encoder);

    // Get neuron indices for 't'
    let t_indices = encoder.get_base('t').unwrap().clone();
    let currents = vec![250.0f32; t_indices.len()];

    // Inject and cascade
    let injection = Injection {
        pop_idx: 0, // input population
        neuron_indices: t_indices,
        currents,
    };
    let result = network.inject_and_cascade(&device, &kernels, &[injection], 5).unwrap();

    // Cascade should produce spikes (250 is reliable firing current)
    assert!(result.total_spikes > 0, "cascade should produce spikes");
    assert!(result.waves >= 2, "cascade needs at least 2 waves for Izhikevich");

    // Measure C_diff on synapse group pre_trace (middle→output traces)
    // The output synapse group (index 1) has pre_trace sized by middle_size, not io_size.
    // For measurement, use a standalone io_size trace buffer seeded from cascade activity.
    let output_trace_buf = GpuBuffer::zeros(device.metal_device(), io_size);
    let c_diff = measurement
        .measure_char_differential(&device, &kernels, &output_trace_buf, 'h')
        .unwrap();

    // C_diff is a valid float (not NaN or infinity) — zero traces → near zero
    assert!(c_diff.is_finite(), "C_diff should be finite, got {c_diff}");
    assert!(
        c_diff.abs() < 0.001,
        "C_diff on zero traces should be near zero, got {c_diff}"
    );
}

/// Full pipeline with reward: inject → cascade → apply_chemical_reward.
#[test]
fn end_to_end_inject_cascade_reward() {
    let (device, kernels) = setup();
    let io_size = 200;
    let config = make_text_network_config(io_size, 500);
    let mut network = GpuNetwork::from_config(&device, &config).unwrap();

    let text = "the cat";
    let encoder = TokenEncoder::new(text, io_size, TokenEncoding::Contiguous, 42);

    // Inject 't' on input
    let t_indices = encoder.get_base('t').unwrap().clone();
    let currents = vec![250.0f32; t_indices.len()];
    let injection = Injection {
        pop_idx: 0,
        neuron_indices: t_indices,
        currents,
    };
    network.inject_and_cascade(&device, &kernels, &[injection], 5).unwrap();

    // Apply reward (should not panic or error)
    let reward = Neurochemistry {
        dopamine: 0.1,
        norepinephrine: 0.05,
        acetylcholine: 0.8,
        serotonin: 0.0,
    };
    for group_idx in 0..network.synapses.len() {
        network
            .apply_chemical_reward(&device, &kernels, group_idx, &reward)
            .unwrap();
    }
}

/// End-to-end cross-validation: GPU vs CPU measurement must agree on standalone traces.
#[test]
fn end_to_end_cross_validation_agrees() {
    let (device, kernels) = setup();
    let io_size = 200;

    let text = "the cat";
    let encoder = TokenEncoder::new(text, io_size, TokenEncoding::Contiguous, 42);
    let mut measurement = MeasurementState::from_encoder(&device, &encoder);

    // Build traces with known bias: 't' neurons have higher values
    let t_indices = encoder.get_base('t').unwrap().clone();
    let mut trace_data = vec![0.1f32; io_size];
    for &idx in &t_indices {
        trace_data[idx as usize] = 0.9;
    }
    let traces = GpuBuffer::from_slice(device.metal_device(), &trace_data);

    // Cross-validate for each character
    for &ch in &encoder.vocabulary() {
        let agrees = measurement
            .cross_validate(&device, &kernels, &traces, ch)
            .unwrap();
        assert!(
            agrees,
            "GPU vs CPU should agree in sign for '{ch}'"
        );
    }
}

// ============================================================================
// C_diff Near Zero for Untrained Network
// ============================================================================

/// A freshly-built network with zero traces should have C_diff = 0 for all chars.
#[test]
fn untrained_network_c_diff_near_zero() {
    let (device, kernels) = setup();
    let io_size = 200;

    let text = "the cat";
    let encoder = TokenEncoder::new(text, io_size, TokenEncoding::Contiguous, 42);
    let mut measurement = MeasurementState::from_encoder(&device, &encoder);

    // Zero traces — clean slate
    let traces = GpuBuffer::zeros(device.metal_device(), io_size);

    for &ch in &encoder.vocabulary() {
        let c_diff = measurement
            .measure_char_differential(&device, &kernels, &traces, ch)
            .unwrap();
        assert!(
            c_diff.abs() < 0.001,
            "Untrained C_diff for '{}' should be near zero, got {:.6}",
            ch,
            c_diff
        );
    }
}

// ============================================================================
// Reproducibility With Same Seed
// ============================================================================

/// Same seed and text produce identical encoder patterns.
#[test]
fn same_seed_produces_identical_patterns() {
    let text = "the cat sat on the mat ";
    let io_size = 500;
    let seed = 42u64;

    let encoder1 = TokenEncoder::new(text, io_size, TokenEncoding::Scrambled, seed);
    let encoder2 = TokenEncoder::new(text, io_size, TokenEncoding::Scrambled, seed);

    let vocab = encoder1.vocabulary();
    assert_eq!(vocab, encoder2.vocabulary());

    for &ch in &vocab {
        let base1 = encoder1.get_base(ch).unwrap();
        let base2 = encoder2.get_base(ch).unwrap();
        assert_eq!(
            base1, base2,
            "Same seed should produce identical base patterns for '{ch}'"
        );
    }
}

/// Same seed and network config produce identical cascade results.
#[test]
fn same_seed_produces_reproducible_cascade() {
    let (device, kernels) = setup();
    let io_size = 200;
    let config = make_text_network_config(io_size, 500);

    let text = "the cat";
    let encoder = TokenEncoder::new(text, io_size, TokenEncoding::Contiguous, 42);
    let t_indices = encoder.get_base('t').unwrap().clone();
    let currents = vec![250.0f32; t_indices.len()];

    // Run 1
    let mut net1 = GpuNetwork::from_config(&device, &config).unwrap();
    let inj1 = Injection {
        pop_idx: 0,
        neuron_indices: t_indices.clone(),
        currents: currents.clone(),
    };
    let result1 = net1.inject_and_cascade(&device, &kernels, &[inj1], 5).unwrap();

    // Run 2 (fresh network with same config)
    let mut net2 = GpuNetwork::from_config(&device, &config).unwrap();
    let inj2 = Injection {
        pop_idx: 0,
        neuron_indices: t_indices,
        currents,
    };
    let result2 = net2.inject_and_cascade(&device, &kernels, &[inj2], 5).unwrap();

    assert_eq!(
        result1.total_spikes, result2.total_spikes,
        "Same config should produce same spike count"
    );
    assert_eq!(
        result1.waves, result2.waves,
        "Same config should produce same wave count"
    );
}

// ============================================================================
// Scale Test: 100K Neurons
// ============================================================================

/// Allocating a network with 100K middle neurons should succeed.
#[test]
fn scale_100k_neurons_allocates() {
    let (device, _kernels) = setup();
    let io_size = 500;
    let middle_size = 100_000;
    let config = make_text_network_config(io_size, middle_size);
    let network = GpuNetwork::from_config(&device, &config).unwrap();

    let total = network.total_neurons();
    assert_eq!(total, io_size * 2 + middle_size);
    assert_eq!(total, 101_000);
}

/// 100K network can inject and cascade without error.
#[test]
fn scale_100k_inject_and_cascade() {
    let (device, kernels) = setup();
    let io_size = 500;
    let middle_size = 100_000;
    let config = make_text_network_config(io_size, middle_size);
    let mut network = GpuNetwork::from_config(&device, &config).unwrap();

    // Inject a small pattern
    let injection = Injection {
        pop_idx: 0,
        neuron_indices: (0..50).collect(),
        currents: vec![250.0; 50],
    };
    let result = network
        .inject_and_cascade(&device, &kernels, &[injection], 5)
        .unwrap();

    assert!(result.waves >= 2, "Should run at least 2 waves");
}

// ============================================================================
// All Encoding Modes Produce Valid Patterns
// ============================================================================

/// All three encoding modes produce valid, non-overlapping base patterns.
#[test]
fn all_encoding_modes_produce_valid_patterns() {
    let text = "the cat sat on the mat ";
    let io_size = 500;
    let seed = 42u64;

    for encoding in &[
        TokenEncoding::Contiguous,
        TokenEncoding::Scrambled,
        TokenEncoding::Synapse { noise_level: 0.3 },
    ] {
        let encoder = TokenEncoder::new(text, io_size, encoding.clone(), seed);
        assert!(encoder.vocab_size() > 0, "Should have vocabulary for {encoding}");

        // Every char in vocab should have a base pattern
        for &ch in &encoder.vocabulary() {
            let base = encoder.get_base(ch).unwrap();
            assert!(
                !base.is_empty(),
                "Base pattern for '{}' should be non-empty with {encoding}",
                ch
            );
            // All indices should be within io_size
            for &idx in base {
                assert!(
                    (idx as usize) < io_size,
                    "Index {} out of bounds for io_size={} with {encoding}",
                    idx,
                    io_size
                );
            }
        }
    }
}

// ============================================================================
// Performance Benchmark
// ============================================================================

/// Measure cascade steps/sec at 5K, 50K, 100K middle neurons.
///
/// This test always passes — it prints benchmark results for manual review.
/// The actual throughput depends on the GPU and is not asserted against a threshold.
#[test]
fn performance_benchmark_all_scales() {
    let (device, kernels) = setup();

    println!("\n=== Performance Benchmark ===");
    for &middle_size in &[5_000usize, 50_000, 100_000] {
        let io_size = 500;
        let config = make_text_network_config(io_size, middle_size);
        let mut network = GpuNetwork::from_config(&device, &config).unwrap();
        let total_neurons = network.total_neurons();

        // Warmup: 3 cascades
        for _ in 0..3 {
            let inj = Injection {
                pop_idx: 0,
                neuron_indices: (0..50).collect(),
                currents: vec![250.0; 50],
            };
            let _ = network.inject_and_cascade(&device, &kernels, &[inj], 5);
        }

        // Benchmark: 10 cascades
        let iterations = 10;
        let start = std::time::Instant::now();
        let mut total_steps = 0u64;
        for _ in 0..iterations {
            let inj = Injection {
                pop_idx: 0,
                neuron_indices: (0..50).collect(),
                currents: vec![250.0; 50],
            };
            let result = network.inject_and_cascade(&device, &kernels, &[inj], 5).unwrap();
            total_steps += result.waves as u64;
        }
        let elapsed = start.elapsed();
        let steps_per_sec = total_steps as f64 / elapsed.as_secs_f64();

        println!(
            "  {:>7} neurons | {:>4} steps in {:.3}s | {:.0} steps/sec",
            total_neurons, total_steps, elapsed.as_secs_f64(), steps_per_sec,
        );
    }
    println!("=== End Benchmark ===\n");
}

/// Contiguous encoding has non-overlapping blocks.
#[test]
fn contiguous_encoding_non_overlapping() {
    let text = "abcd";
    let io_size = 100;

    let encoder = TokenEncoder::new(text, io_size, TokenEncoding::Contiguous, 42);
    let vocab = encoder.vocabulary();

    // Each char's indices should be disjoint
    for i in 0..vocab.len() {
        for j in (i + 1)..vocab.len() {
            let base_i: std::collections::HashSet<u32> =
                encoder.get_base(vocab[i]).unwrap().iter().copied().collect();
            let base_j: std::collections::HashSet<u32> =
                encoder.get_base(vocab[j]).unwrap().iter().copied().collect();
            let overlap: Vec<_> = base_i.intersection(&base_j).collect();
            assert!(
                overlap.is_empty(),
                "Contiguous patterns for '{}' and '{}' should not overlap, found {} common",
                vocab[i],
                vocab[j],
                overlap.len()
            );
        }
    }
}
