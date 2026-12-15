//! Session U Tests: GPU-First Construction
//!
//! All connectivity, weights, traces, and positions generated on GPU.
//! No CPU Vec allocation for synapse data. Tests verify correctness
//! by cross-validating GPU-generated structures against expected values.

use brain_core::{
    Connectivity, LearningConfig, NetworkConfig, NeuronModelType,
    NeuronSubtype, PopulationConfig, SynapseConfig,
};
use brain_gpu::{
    GpuBuffer, GpuDevice, GpuNetwork, GpuSynapseGroup, KernelRegistry,
    dispatch_1d, encode_fill_f32, encode_fill_u32,
};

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

// ────────────────────────────────────────────────────────────────
// fill_f32 / fill_u32
// ────────────────────────────────────────────────────────────────

#[test]
fn gpu_fill_f32_works() {
    let (device, kernels) = setup();
    let buf = GpuBuffer::<f32>::new(device.metal_device(), 10_000);

    let command_buffer = device.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    encode_fill_f32(encoder, kernels.get("fill_f32").unwrap(), &buf, 42.0, 10_000);
    encoder.end_encoding();
    command_buffer.commit();
    command_buffer.wait_until_completed();

    let data = buf.read();
    assert_eq!(data.len(), 10_000);
    for &v in &data {
        assert_eq!(v, 42.0);
    }
}

#[test]
fn gpu_fill_u32_works() {
    let (device, kernels) = setup();
    let buf = GpuBuffer::<u32>::new(device.metal_device(), 5_000);

    let command_buffer = device.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    encode_fill_u32(encoder, kernels.get("fill_u32").unwrap(), &buf, 7, 5_000);
    encoder.end_encoding();
    command_buffer.commit();
    command_buffer.wait_until_completed();

    let data = buf.read();
    assert_eq!(data.len(), 5_000);
    for &v in &data {
        assert_eq!(v, 7);
    }
}

// ────────────────────────────────────────────────────────────────
// Random Connectivity
// ────────────────────────────────────────────────────────────────

#[test]
fn gpu_random_connectivity_valid_indices() {
    let (device, kernels) = setup();
    let pre_size = 100usize;
    let post_size = 200usize;
    let count = 5_000usize;

    let pre_buf = GpuBuffer::<u32>::new(device.metal_device(), count);
    let post_buf = GpuBuffer::<u32>::new(device.metal_device(), count);

    let pipeline = kernels.get("generate_random_connectivity").unwrap();
    let command_buffer = device.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    encoder.set_compute_pipeline_state(pipeline);
    encoder.set_buffer(0, Some(&pre_buf.buffer), 0);
    encoder.set_buffer(1, Some(&post_buf.buffer), 0);
    let pre_u32 = pre_size as u32;
    let post_u32 = post_size as u32;
    let count_u32 = count as u32;
    let seed: u32 = 42;
    encoder.set_bytes(2, 4, &pre_u32 as *const u32 as *const _);
    encoder.set_bytes(3, 4, &post_u32 as *const u32 as *const _);
    encoder.set_bytes(4, 4, &count_u32 as *const u32 as *const _);
    encoder.set_bytes(5, 4, &seed as *const u32 as *const _);
    dispatch_1d(encoder, pipeline, count);
    encoder.end_encoding();
    command_buffer.commit();
    command_buffer.wait_until_completed();

    let pre_data = pre_buf.read();
    let post_data = post_buf.read();

    for i in 0..count {
        assert!(
            (pre_data[i] as usize) < pre_size,
            "pre[{}] = {} >= {}",
            i, pre_data[i], pre_size
        );
        assert!(
            (post_data[i] as usize) < post_size,
            "post[{}] = {} >= {}",
            i, post_data[i], post_size
        );
    }
}

#[test]
fn gpu_random_connectivity_count_exact() {
    // new_gpu() calculates expected count and allocates exactly that many slots
    let (device, kernels) = setup();
    let pre_pop = brain_gpu::GpuPopulation::new(&device, &make_pop_config("pre", 1000));
    let post_pop = brain_gpu::GpuPopulation::new(&device, &make_pop_config("post", 1000));

    let config = SynapseConfig::new(
        "test",
        "pre",
        "post",
        Connectivity::Random { probability: 0.1 },
    );
    let group = GpuSynapseGroup::new_gpu(&device, &kernels, &config, &pre_pop, &post_pop, 42)
        .expect("new_gpu");

    // Expected: 1000 * 1000 * 0.1 = 100,000
    assert_eq!(group.count, 100_000);
}

// ────────────────────────────────────────────────────────────────
// AllToAll Connectivity
// ────────────────────────────────────────────────────────────────

#[test]
fn gpu_all_to_all_correct() {
    let (device, kernels) = setup();
    let pre_pop = brain_gpu::GpuPopulation::new(&device, &make_pop_config("pre", 10));
    let post_pop = brain_gpu::GpuPopulation::new(&device, &make_pop_config("post", 20));

    let config = SynapseConfig::new("test", "pre", "post", Connectivity::AllToAll);
    let group = GpuSynapseGroup::new_gpu(&device, &kernels, &config, &pre_pop, &post_pop, 42)
        .expect("new_gpu");

    assert_eq!(group.count, 200); // 10 * 20
    let pre = group.pre_indices.read();
    let post = group.post_indices.read();

    // Verify each (i, j) pair exists
    let mut seen = vec![vec![false; 20]; 10];
    for k in 0..200 {
        seen[pre[k] as usize][post[k] as usize] = true;
    }
    for i in 0..10 {
        for j in 0..20 {
            assert!(seen[i][j], "Missing pair ({}, {})", i, j);
        }
    }
}

// ────────────────────────────────────────────────────────────────
// OneToOne Connectivity
// ────────────────────────────────────────────────────────────────

#[test]
fn gpu_one_to_one_correct() {
    let (device, kernels) = setup();
    let pre_pop = brain_gpu::GpuPopulation::new(&device, &make_pop_config("pre", 50));
    let post_pop = brain_gpu::GpuPopulation::new(&device, &make_pop_config("post", 50));

    let config = SynapseConfig::new("test", "pre", "post", Connectivity::OneToOne);
    let group = GpuSynapseGroup::new_gpu(&device, &kernels, &config, &pre_pop, &post_pop, 42)
        .expect("new_gpu");

    assert_eq!(group.count, 50);
    let pre = group.pre_indices.read();
    let post = group.post_indices.read();

    for i in 0..50 {
        assert_eq!(pre[i], i as u32);
        assert_eq!(post[i], i as u32);
    }
}

// ────────────────────────────────────────────────────────────────
// GPU Positions
// ────────────────────────────────────────────────────────────────

#[test]
fn gpu_positions_in_range() {
    let (device, kernels) = setup();
    let count = 10_000usize;

    let pos_x = GpuBuffer::<f32>::new(device.metal_device(), count);
    let pos_y = GpuBuffer::<f32>::new(device.metal_device(), count);
    let pos_z = GpuBuffer::<f32>::new(device.metal_device(), count);

    let pipeline = kernels.get("generate_positions").unwrap();
    let command_buffer = device.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    encoder.set_compute_pipeline_state(pipeline);
    encoder.set_buffer(0, Some(&pos_x.buffer), 0);
    encoder.set_buffer(1, Some(&pos_y.buffer), 0);
    encoder.set_buffer(2, Some(&pos_z.buffer), 0);
    let count_u32 = count as u32;
    let seed: u32 = 42;
    encoder.set_bytes(3, 4, &count_u32 as *const u32 as *const _);
    encoder.set_bytes(4, 4, &seed as *const u32 as *const _);
    dispatch_1d(encoder, pipeline, count);
    encoder.end_encoding();
    command_buffer.commit();
    command_buffer.wait_until_completed();

    let x = pos_x.read();
    let y = pos_y.read();
    let z = pos_z.read();

    for i in 0..count {
        assert!(x[i] >= 0.0 && x[i] < 1.0, "x[{}] = {} out of range", i, x[i]);
        assert!(y[i] >= 0.0 && y[i] < 1.0, "y[{}] = {} out of range", i, y[i]);
        assert!(z[i] >= 0.0 && z[i] < 1.0, "z[{}] = {} out of range", i, z[i]);
    }

    // Check they're not all the same (basic randomness check)
    let unique_x: std::collections::HashSet<u32> = x.iter().map(|v| v.to_bits()).collect();
    assert!(unique_x.len() > count / 2, "Positions not random enough");
}

// ────────────────────────────────────────────────────────────────
// GPU Distances
// ────────────────────────────────────────────────────────────────

#[test]
fn gpu_distances_match_cpu() {
    let (device, kernels) = setup();
    let n = 100usize;
    let syn_count = 500usize;

    // Create position buffers and fill with known values
    let pre_x = GpuBuffer::from_slice(device.metal_device(), &vec![0.1f32; n]);
    let pre_y = GpuBuffer::from_slice(device.metal_device(), &vec![0.2f32; n]);
    let pre_z = GpuBuffer::from_slice(device.metal_device(), &vec![0.3f32; n]);
    let post_x = GpuBuffer::from_slice(device.metal_device(), &vec![0.5f32; n]);
    let post_y = GpuBuffer::from_slice(device.metal_device(), &vec![0.6f32; n]);
    let post_z = GpuBuffer::from_slice(device.metal_device(), &vec![0.7f32; n]);

    // Pre/post indices: all point to neuron 0 for simplicity
    let pre_idx = GpuBuffer::from_slice(device.metal_device(), &vec![0u32; syn_count]);
    let post_idx = GpuBuffer::from_slice(device.metal_device(), &vec![0u32; syn_count]);
    let distances = GpuBuffer::<f32>::new(device.metal_device(), syn_count);

    let pipeline = kernels.get("compute_distances_init").unwrap();
    let command_buffer = device.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    encoder.set_compute_pipeline_state(pipeline);
    encoder.set_buffer(0, Some(&distances.buffer), 0);
    encoder.set_buffer(1, Some(&pre_idx.buffer), 0);
    encoder.set_buffer(2, Some(&post_idx.buffer), 0);
    encoder.set_buffer(3, Some(&pre_x.buffer), 0);
    encoder.set_buffer(4, Some(&pre_y.buffer), 0);
    encoder.set_buffer(5, Some(&pre_z.buffer), 0);
    encoder.set_buffer(6, Some(&post_x.buffer), 0);
    encoder.set_buffer(7, Some(&post_y.buffer), 0);
    encoder.set_buffer(8, Some(&post_z.buffer), 0);
    let n_u32 = syn_count as u32;
    encoder.set_bytes(9, 4, &n_u32 as *const u32 as *const _);
    dispatch_1d(encoder, pipeline, syn_count);
    encoder.end_encoding();
    command_buffer.commit();
    command_buffer.wait_until_completed();

    let dist = distances.read();
    // Expected: sqrt((0.5-0.1)² + (0.6-0.2)² + (0.7-0.3)²) = sqrt(0.16+0.16+0.16) = sqrt(0.48)
    let expected = (0.48f32).sqrt();
    for i in 0..syn_count {
        assert!(
            (dist[i] - expected).abs() < 1e-5,
            "dist[{}] = {}, expected {}",
            i, dist[i], expected
        );
    }
}

// ────────────────────────────────────────────────────────────────
// count_nonzero
// ────────────────────────────────────────────────────────────────

#[test]
fn gpu_count_nonzero_matches_cpu() {
    let (device, kernels) = setup();
    // Create buffer with known nonzero pattern
    let mut data = vec![0u32; 1000];
    data[10] = 1;
    data[50] = 1;
    data[100] = 1;
    data[500] = 1;
    data[999] = 1;
    let buf = GpuBuffer::from_slice(device.metal_device(), &data);
    let result = GpuBuffer::<u32>::new(device.metal_device(), 1);
    result.set(0, 0); // zero the counter

    let pipeline = kernels.get("count_nonzero_init").unwrap();
    let command_buffer = device.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    encoder.set_compute_pipeline_state(pipeline);
    encoder.set_buffer(0, Some(&buf.buffer), 0);
    encoder.set_buffer(1, Some(&result.buffer), 0);
    let count: u32 = 1000;
    encoder.set_bytes(2, 4, &count as *const u32 as *const _);
    dispatch_1d(encoder, pipeline, 1000);
    encoder.end_encoding();
    command_buffer.commit();
    command_buffer.wait_until_completed();

    assert_eq!(result.get(0), 5);
}

// ────────────────────────────────────────────────────────────────
// from_config_gpu
// ────────────────────────────────────────────────────────────────

#[test]
fn gpu_from_config_builds_same_topology() {
    let (device, kernels) = setup();

    let config = NetworkConfig {
        name: "test".to_string(),
        dt: 1.0,
        default_model: NeuronModelType::Izhikevich,
        populations: vec![
            make_pop_config("input", 100),
            make_pop_config("middle", 500),
            make_pop_config("output", 100),
        ],
        synapses: vec![
            SynapseConfig::new(
                "in_mid",
                "input",
                "middle",
                Connectivity::Random { probability: 0.05 },
            ),
            SynapseConfig::new(
                "mid_out",
                "middle",
                "output",
                Connectivity::Random { probability: 0.05 },
            ),
            SynapseConfig::new(
                "recurrent",
                "middle",
                "middle",
                Connectivity::Random { probability: 0.02 },
            ),
        ],
        learning: LearningConfig::default(),
    };

    // Build with GPU path
    let gpu_net = GpuNetwork::from_config_gpu(&device, &kernels, &config, 42)
        .expect("from_config_gpu");

    // Build with CPU path
    let cpu_net = GpuNetwork::from_config(&device, &config)
        .expect("from_config");

    // Same topology (synapse counts match expected)
    assert_eq!(gpu_net.populations.len(), cpu_net.populations.len());
    assert_eq!(gpu_net.synapses.len(), cpu_net.synapses.len());

    // GPU path: exact count from (total_possible * probability) as usize
    // in→mid: 100*500*0.05 = 2500
    assert_eq!(gpu_net.synapses[0].count, 2500);
    // mid→out: 500*100*0.05 = 2500
    assert_eq!(gpu_net.synapses[1].count, 2500);
    // recurrent: 500*500*0.02 = 4999 (f64 truncation: 250000 * 0.02 = 4999.999...)
    let recurrent = gpu_net.synapses[2].count;
    assert!(
        recurrent == 4999 || recurrent == 5000,
        "Recurrent count {} not in expected range",
        recurrent
    );
}

// ────────────────────────────────────────────────────────────────
// Performance acceptance test
// ────────────────────────────────────────────────────────────────

#[test]
fn gpu_500k_builds_under_10_seconds() {
    let (device, kernels) = setup();

    let config = NetworkConfig {
        name: "scale_test".to_string(),
        dt: 1.0,
        default_model: NeuronModelType::Izhikevich,
        populations: vec![
            make_pop_config("input", 2000),
            make_pop_config("middle", 500_000),
            make_pop_config("output", 2000),
        ],
        synapses: vec![
            SynapseConfig::new(
                "in_mid",
                "input",
                "middle",
                Connectivity::Random { probability: 0.05 },
            )
            .with_weight(0.1),
            SynapseConfig::new(
                "mid_out",
                "middle",
                "output",
                Connectivity::Random { probability: 0.05 },
            )
            .with_weight(0.1),
            SynapseConfig::new(
                "recurrent",
                "middle",
                "middle",
                // cpn=1000 at 500K = 0.002 probability
                Connectivity::Random { probability: 0.002 },
            )
            .with_weight(0.05),
        ],
        learning: LearningConfig::default(),
    };

    let start = std::time::Instant::now();
    let net = GpuNetwork::from_config_gpu(&device, &kernels, &config, 42)
        .expect("from_config_gpu 500K");
    let elapsed = start.elapsed();

    println!(
        "500K network built in {:.2}s: {} neurons, {} synapses",
        elapsed.as_secs_f64(),
        net.total_neurons(),
        net.total_synapses(),
    );

    // in→mid: 2000*500000*0.05 = 50M
    // mid→out: 500000*2000*0.05 = 50M
    // recurrent: 500000*500000*0.002 = 500M
    // total ≈ 600M synapses
    assert!(net.total_synapses() > 500_000_000, "Expected 500M+ synapses");
    assert!(elapsed.as_secs() < 10, "Build took too long: {:.2}s", elapsed.as_secs_f64());
}
