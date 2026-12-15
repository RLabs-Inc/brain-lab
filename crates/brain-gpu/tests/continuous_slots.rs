//! Continuous-network slots must participate regardless of their original range.
use brain_gpu::{
    ContinuousBrain, FlatSynapseConfig, GpuDevice, GrowthParams, KernelRegistry, ZoneConfig,
};

fn setup() -> (GpuDevice, KernelRegistry, ContinuousBrain) {
    let mut d = GpuDevice::new().unwrap();
    let k = KernelRegistry::new(&mut d).unwrap();
    let b = ContinuousBrain::new(
        &d,
        &k,
        &ZoneConfig::new(10, 80, 10),
        &FlatSynapseConfig {
            connections_per_neuron: 10,
            capacity_multiplier: 2.0,
            ..Default::default()
        },
        Default::default(),
        Default::default(),
        42,
        Some(1.2),
    )
    .unwrap();
    (d, k, b)
}

#[test]
fn growth_without_pruning_is_visible_to_stats_and_compaction() {
    let (d, k, mut b) = setup();
    b.ensure_sparse_valid(&d, &k).unwrap();
    b.trace.as_mut_slice()[..b.neuron_count].fill(0.5);
    let growth = GrowthParams {
        activity_threshold: 0.01,
        distance_cost: 0.0,
        initial_weight: 0.2,
        weight_variance: 0.0,
        max_grow: 100,
    };
    assert_eq!(b.grow_synapses(&d, &k, &growth, 42).unwrap(), 100);
    assert!(b.transmit_dispatch(&d, &k, true).is_err());
    b.ensure_sparse_valid(&d, &k).unwrap();
    let snap = b.sample_state();
    assert_eq!(snap.active_synapses, 1100);
    assert_eq!(b.count_active_synapses(&d, &k).unwrap(), 1100);
    assert_eq!(b.sparse.as_ref().unwrap().active_count, 1100);
    assert!((snap.weight_stats.mean - 70.0 / 1100.0).abs() < 1e-6);
}

#[test]
fn zero_threshold_growth_skips_vacancies_but_reaches_newborns() {
    let (d, k, mut b) = setup();
    b.active.fill(0);
    let alive = b.alive.as_ref().unwrap();
    alive.set(8, 0);
    let newborn = b.neuron_capacity - 1;
    alive.set(newborn, 1);
    let growth = GrowthParams {
        activity_threshold: 0.0,
        distance_cost: 0.0,
        max_grow: b.synapse_capacity as u32,
        ..Default::default()
    };
    let grown = b.grow_synapses(&d, &k, &growth, 42).unwrap();
    let alive = b.alive.as_ref().unwrap();
    let mut reached_newborn = false;
    for i in 0..b.synapse_capacity {
        if b.active.get(i) != 0 {
            for endpoint in [b.pre_indices.get(i), b.post_indices.get(i)] {
                assert_eq!(alive.get(endpoint as usize), 1, "vacant slot {endpoint}");
                reached_newborn |= endpoint as usize == newborn;
            }
        }
    }
    assert!(reached_newborn);
    assert_eq!(grown, b.count_active_synapses(&d, &k).unwrap());
}

#[test]
fn masked_and_indexed_dispatch_visit_the_same_live_slots() {
    for sparse in [false, true] {
        let (d, k, mut b) = setup();
        let tail = b.synapse_capacity - 1;
        b.active.fill(0);
        // The first slot is a pruned copy of the only live connection.
        for i in [0, tail] {
            b.pre_indices.set(i, 0);
            b.post_indices.set(i, 11);
            b.weights.set(i, 0.5);
        }
        b.active.set(tail, 1);
        b.fired.set(0, 1);
        b.trace.set(11, 1.0);
        if sparse {
            b.ensure_sparse_valid(&d, &k).unwrap();
        }
        b.transmit_dispatch(&d, &k, sparse).unwrap();
        assert_eq!(b.i_ext.get(11), 0.5);
        b.stdp_dispatch(&d, &k, sparse).unwrap();
        b.eligibility_dispatch(&d, &k, sparse).unwrap();
        assert!((b.weights.get(tail) - 0.488).abs() < 1e-6);
        assert!(b.eligibility.get(tail) < 0.0);
        b.eligibility.set(0, 1.0);
        b.apply_reward_dispatch(&d, &k, 1.0, sparse).unwrap();
        assert!(b.weights.get(tail) < 0.488);
        assert_eq!(b.weights.get(0), 0.5);
        assert_eq!(b.eligibility.get(0), 1.0);
        b.reset(&d, &k, 0.25).unwrap();
        assert_eq!(b.weights.get(tail), 0.25);
    }
}

#[test]
fn newborn_and_sensory_projection_participate_in_the_tick() {
    let (d, k, b) = setup();
    let newborn = b.neuron_capacity - 1;
    let tail = b.synapse_capacity - 1;
    b.alive.as_ref().unwrap().set(newborn, 1);
    b.active.fill(0);
    for (i, pre, post) in [
        (0, 0, 1),
        (1, 12, 0),
        (2, 11, 80),
        (3, 1, 99),
        (tail, 1, newborn as u32),
    ] {
        b.active.set(i, 1);
        b.pre_indices.set(i, pre);
        b.post_indices.set(i, post);
        b.weights.set(i, 0.05);
    }
    b.set_input_weight(&d, &k, 0.9).unwrap();
    assert_eq!(&b.weights.as_slice()[..4], &[0.05, 0.05, 0.05, 0.9]);
    assert_eq!(b.weights.get(tail), 0.9);
    assert!(b.set_input_weight(&d, &k, f32::NAN).is_err());
    b.fired.set(1, 1);
    b.transmit(&d, &k).unwrap();
    assert_eq!(b.i_ext.get(newborn), 0.9);
    b.reset_currents(&d, &k).unwrap();
    assert_eq!(b.i_ext.get(newborn), 0.0);
    b.inject_input(&[newborn as u32, (newborn - 1) as u32], 250.0);
    b.tick_neurons(&d, &k).unwrap();
    b.reset_currents(&d, &k).unwrap();
    b.tick_neurons(&d, &k).unwrap();
    b.update_traces(&d, &k, 0.95).unwrap();
    assert_eq!(b.zone_sizes(), [10, 81, 10]);
    assert_eq!(b.zone_spikes(), [0, 1, 0]);
    assert_eq!(b.trace.get(newborn), 1.0);
}
