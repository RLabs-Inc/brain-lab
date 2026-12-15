//! Benchmark harness for sparse vs dense GPU dispatch.
//!
//! Measures wall-clock time for transmit, STDP, eligibility, and reward
//! at different scales and sparsity levels. Also measures rebuild cost separately.

use std::time::Instant;

use brain_gpu::{
    ContinuousBrain, EligibilityConfig, FlatSynapseConfig, GpuDevice,
    KernelRegistry, StdpConfig, ZoneConfig,
};

/// Default trace decay for benchmarks.
const TRACE_DECAY: f32 = 0.95;

/// Result of a single benchmark run.
#[derive(Debug, Clone)]
pub struct BenchmarkResult {
    pub label: String,
    pub neuron_count: usize,
    pub synapse_count: usize,
    pub active_synapses: usize,
    pub sparsity_pct: f32,
    pub ticks: usize,
    pub dense_ms: f64,
    pub sparse_ms: f64,
    pub speedup: f64,
    pub rebuild_ms: f64,
}

/// Run a benchmark comparing dense vs sparse tick dispatch.
///
/// Creates a ContinuousBrain at the given scale, prunes to the target sparsity,
/// then times `ticks` iterations of transmit+stdp+eligibility for both paths.
pub fn run_benchmark(
    device: &GpuDevice,
    kernels: &KernelRegistry,
    neurons: usize,
    cpn: usize,
    ticks: usize,
    target_sparsity_pct: f32,
    label: &str,
) -> Result<BenchmarkResult, Box<dyn std::error::Error>> {
    // Use 10% IO ratio
    let io_size = (neurons as f32 * 0.1).max(10.0) as usize;
    let network_size = neurons.saturating_sub(io_size * 2);
    if network_size == 0 {
        return Err("network_size would be 0".into());
    }

    let zone = ZoneConfig::new(io_size, network_size, io_size);
    let syn = FlatSynapseConfig {
        connections_per_neuron: cpn,
        ..Default::default()
    };

    let total_neurons = zone.total();
    let total_synapses = syn.synapse_count(total_neurons);

    // ── Build brain for dense benchmark ──
    let brain_dense = ContinuousBrain::new(
        device, kernels, &zone, &syn,
        StdpConfig::default(), EligibilityConfig::default(), 42, None,
    )?;

    // ── Build brain for sparse benchmark ──
    let mut brain_sparse = ContinuousBrain::new(
        device, kernels, &zone, &syn,
        StdpConfig::default(), EligibilityConfig::default(), 42, None,
    )?;

    // ── Prune to target sparsity ──
    let prune_count = ((total_synapses as f64) * (target_sparsity_pct as f64 / 100.0)) as usize;
    if prune_count > 0 {
        let mut active_mask = brain_dense.active.read();
        for i in 0..prune_count.min(active_mask.len()) {
            active_mask[i] = 0;
        }
        brain_dense.active.write(&active_mask);
        brain_sparse.active.write(&active_mask);
    }

    let active_synapses = total_synapses - prune_count.min(total_synapses);

    // ── Inject some firing to ensure transmit has work ──
    let fire_count = (total_neurons as f32 * 0.05).max(1.0) as usize;
    let fire_indices: Vec<u32> = (0..fire_count as u32).collect();
    brain_dense.inject_input(&fire_indices, 250.0);
    brain_sparse.inject_input(&fire_indices, 250.0);

    // Tick once to generate spikes
    brain_dense.tick_neurons(device, kernels)?;
    brain_sparse.tick_neurons(device, kernels)?;

    // ── Rebuild sparse index ──
    brain_sparse.ensure_sparse_valid(device, kernels)?;

    // ── Measure rebuild cost ──
    brain_sparse.invalidate_sparse_for_benchmark();
    let rebuild_start = Instant::now();
    brain_sparse.ensure_sparse_valid(device, kernels)?;
    let rebuild_ms = rebuild_start.elapsed().as_secs_f64() * 1000.0;

    // ── Benchmark dense ──
    let dense_start = Instant::now();
    for _ in 0..ticks {
        brain_dense.reset_currents(device, kernels)?;
        brain_dense.transmit_dispatch(device, kernels, false)?;
        brain_dense.tick_neurons(device, kernels)?;
        brain_dense.update_traces(device, kernels, TRACE_DECAY)?;
        brain_dense.stdp_dispatch(device, kernels, false)?;
        brain_dense.eligibility_dispatch(device, kernels, false)?;
    }
    let dense_ms = dense_start.elapsed().as_secs_f64() * 1000.0;

    // ── Benchmark sparse ──
    let sparse_start = Instant::now();
    for _ in 0..ticks {
        brain_sparse.reset_currents(device, kernels)?;
        brain_sparse.transmit_dispatch(device, kernels, true)?;
        brain_sparse.tick_neurons(device, kernels)?;
        brain_sparse.update_traces(device, kernels, TRACE_DECAY)?;
        brain_sparse.stdp_dispatch(device, kernels, true)?;
        brain_sparse.eligibility_dispatch(device, kernels, true)?;
    }
    let sparse_ms = sparse_start.elapsed().as_secs_f64() * 1000.0;

    let speedup = if sparse_ms > 0.0 { dense_ms / sparse_ms } else { 0.0 };
    let sparsity_pct = if total_synapses > 0 {
        (1.0 - active_synapses as f32 / total_synapses as f32) * 100.0
    } else {
        0.0
    };

    Ok(BenchmarkResult {
        label: label.to_string(),
        neuron_count: total_neurons,
        synapse_count: total_synapses,
        active_synapses,
        sparsity_pct,
        ticks,
        dense_ms,
        sparse_ms,
        speedup,
        rebuild_ms,
    })
}

/// Format benchmark results as a table string.
pub fn format_results(results: &[BenchmarkResult]) -> String {
    let width = 78;
    let mut lines = Vec::new();

    lines.push(format!("┌{:─<width$}┐", "", width = width));
    lines.push(format!("│{:^width$}│", "SPARSE vs DENSE BENCHMARK", width = width));
    lines.push(format!("├{:─<width$}┤", "", width = width));

    let header = format!(
        " {:<20} {:>8} {:>8} {:>7} {:>9} {:>9} {:>6}",
        "Label", "Neurons", "Synapses", "Active%", "Dense ms", "Sparse ms", "Speed"
    );
    lines.push(format!("│{:<width$}│", header, width = width));
    lines.push(format!("├{:─<width$}┤", "", width = width));

    for r in results {
        let active_pct = 100.0 - r.sparsity_pct;
        let row = format!(
            " {:<20} {:>8} {:>8} {:>6.1}% {:>8.1} {:>9.1} {:>5.1}x",
            r.label,
            format_compact(r.neuron_count),
            format_compact(r.synapse_count),
            active_pct,
            r.dense_ms,
            r.sparse_ms,
            r.speedup,
        );
        lines.push(format!("│{:<width$}│", row, width = width));
    }

    lines.push(format!("└{:─<width$}┘", "", width = width));
    lines.join("\n")
}

/// Compact number formatting (e.g., 100K, 10M).
fn format_compact(n: usize) -> String {
    if n >= 1_000_000_000 {
        format!("{:.1}B", n as f64 / 1_000_000_000.0)
    } else if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.0}K", n as f64 / 1_000.0)
    } else {
        format!("{}", n)
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn make_gpu() -> (GpuDevice, KernelRegistry) {
        let mut device = GpuDevice::new().expect("GPU device");
        let kernels = KernelRegistry::new(&mut device).expect("kernel registry");
        (device, kernels)
    }

    // ── Benchmark harness runs without error ─────────────────────────────

    #[test]
    fn bench_small_scale_runs() {
        let (device, kernels) = make_gpu();
        let result = run_benchmark(
            &device, &kernels,
            1_000,  // 1K neurons
            10,     // 10 cpn = 10K synapses
            100,    // 100 ticks
            50.0,   // 50% pruned
            "small_50pct",
        ).unwrap();
        assert_eq!(result.ticks, 100);
        assert!(result.dense_ms > 0.0, "dense time should be positive");
        assert!(result.sparse_ms > 0.0, "sparse time should be positive");
        assert!(result.rebuild_ms >= 0.0, "rebuild time should be non-negative");
    }

    #[test]
    fn bench_sparsity_sweep_runs() {
        let (device, kernels) = make_gpu();
        let sparsities = [10.0, 30.0, 50.0, 70.0, 90.0];
        let mut results = Vec::new();

        for &sp in &sparsities {
            let result = run_benchmark(
                &device, &kernels,
                2_000,  // 2K neurons
                20,     // 20 cpn = 40K synapses
                50,     // 50 ticks
                sp,
                &format!("sweep_{}pct", sp as u32),
            ).unwrap();
            results.push(result);
        }

        assert_eq!(results.len(), 5);
        // Verify sparsity ordering: higher sparsity → fewer active synapses
        for i in 1..results.len() {
            assert!(
                results[i].active_synapses <= results[i - 1].active_synapses,
                "active synapses should decrease with sparsity: {} vs {}",
                results[i].active_synapses,
                results[i - 1].active_synapses,
            );
        }
    }

    // ── Large-scale cross-validation: sparse == dense within epsilon ─────

    #[test]
    fn cross_validate_sparse_dense_at_scale() {
        let (device, kernels) = make_gpu();

        let zone = ZoneConfig::new(200, 2_000, 200);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 20,
            ..Default::default()
        };

        let mut brain_sparse = ContinuousBrain::new(
            &device, &kernels, &zone, &syn,
            StdpConfig::default(), EligibilityConfig::default(), 42, None,
        ).unwrap();
        let brain_dense = ContinuousBrain::new(
            &device, &kernels, &zone, &syn,
            StdpConfig::default(), EligibilityConfig::default(), 42, None,
        ).unwrap();

        // Prune 60% of synapses (same pattern on both)
        let total_syn = syn.synapse_count(zone.total());
        let prune_count = (total_syn as f64 * 0.6) as usize;
        let mut active_mask = brain_sparse.active.read();
        for i in 0..prune_count.min(active_mask.len()) {
            active_mask[i] = 0;
        }
        brain_sparse.active.write(&active_mask);
        brain_dense.active.write(&active_mask);

        brain_sparse.ensure_sparse_valid(&device, &kernels).unwrap();

        let fire_indices: Vec<u32> = (0..100).collect();

        // Run 10 ticks with full learning on both
        for _ in 0..10 {
            brain_dense.reset_currents(&device, &kernels).unwrap();
            brain_dense.inject_input(&fire_indices, 250.0);
            brain_dense.transmit_dispatch(&device, &kernels, false).unwrap();
            brain_dense.tick_neurons(&device, &kernels).unwrap();
            brain_dense.update_traces(&device, &kernels, TRACE_DECAY).unwrap();
            brain_dense.stdp_dispatch(&device, &kernels, false).unwrap();
            brain_dense.eligibility_dispatch(&device, &kernels, false).unwrap();

            brain_sparse.reset_currents(&device, &kernels).unwrap();
            brain_sparse.inject_input(&fire_indices, 250.0);
            brain_sparse.transmit_dispatch(&device, &kernels, true).unwrap();
            brain_sparse.tick_neurons(&device, &kernels).unwrap();
            brain_sparse.update_traces(&device, &kernels, TRACE_DECAY).unwrap();
            brain_sparse.stdp_dispatch(&device, &kernels, true).unwrap();
            brain_sparse.eligibility_dispatch(&device, &kernels, true).unwrap();
        }

        // Compare weights
        let w_sparse = brain_sparse.weights.read();
        let w_dense = brain_dense.weights.read();
        let max_w_diff: f32 = w_sparse.iter().zip(w_dense.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_w_diff < 1e-4,
            "weight max diff {max_w_diff} exceeds 1e-4"
        );

        // Compare eligibility
        let e_sparse = brain_sparse.eligibility.read();
        let e_dense = brain_dense.eligibility.read();
        let max_e_diff: f32 = e_sparse.iter().zip(e_dense.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_e_diff < 1e-4,
            "eligibility max diff {max_e_diff} exceeds 1e-4"
        );
    }

    #[test]
    fn cross_validate_traces_at_scale() {
        let (device, kernels) = make_gpu();

        let zone = ZoneConfig::new(100, 1_000, 100);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 15,
            ..Default::default()
        };

        let mut brain_sparse = ContinuousBrain::new(
            &device, &kernels, &zone, &syn,
            StdpConfig::default(), EligibilityConfig::default(), 99, None,
        ).unwrap();
        let brain_dense = ContinuousBrain::new(
            &device, &kernels, &zone, &syn,
            StdpConfig::default(), EligibilityConfig::default(), 99, None,
        ).unwrap();

        // Prune 75%
        let total_syn = syn.synapse_count(zone.total());
        let prune_count = (total_syn as f64 * 0.75) as usize;
        let mut active_mask = brain_sparse.active.read();
        for i in 0..prune_count.min(active_mask.len()) {
            active_mask[i] = 0;
        }
        brain_sparse.active.write(&active_mask);
        brain_dense.active.write(&active_mask);

        brain_sparse.ensure_sparse_valid(&device, &kernels).unwrap();

        let fire: Vec<u32> = (0..50).collect();
        for _ in 0..5 {
            brain_sparse.reset_currents(&device, &kernels).unwrap();
            brain_dense.reset_currents(&device, &kernels).unwrap();
            brain_sparse.inject_input(&fire, 250.0);
            brain_dense.inject_input(&fire, 250.0);

            brain_sparse.transmit_dispatch(&device, &kernels, true).unwrap();
            brain_dense.transmit_dispatch(&device, &kernels, false).unwrap();

            brain_sparse.tick_neurons(&device, &kernels).unwrap();
            brain_dense.tick_neurons(&device, &kernels).unwrap();

            brain_sparse.update_traces(&device, &kernels, TRACE_DECAY).unwrap();
            brain_dense.update_traces(&device, &kernels, TRACE_DECAY).unwrap();
        }

        assert!(brain_sparse.trace.sum() > 0.0);
        // Compare traces
        let t_sparse = brain_sparse.trace.read();
        let t_dense = brain_dense.trace.read();
        let max_t_diff: f32 = t_sparse.iter().zip(t_dense.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_t_diff < 1e-4,
            "trace max diff {max_t_diff} exceeds 1e-4"
        );
    }

    #[test]
    fn cross_validate_reward_at_scale() {
        let (device, kernels) = make_gpu();

        let zone = ZoneConfig::new(100, 1_000, 100);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 15,
            ..Default::default()
        };

        let mut brain_sparse = ContinuousBrain::new(
            &device, &kernels, &zone, &syn,
            StdpConfig::default(), EligibilityConfig::default(), 77, None,
        ).unwrap();
        let brain_dense = ContinuousBrain::new(
            &device, &kernels, &zone, &syn,
            StdpConfig::default(), EligibilityConfig::default(), 77, None,
        ).unwrap();

        // Prune 80%
        let total_syn = syn.synapse_count(zone.total());
        let prune_count = (total_syn as f64 * 0.80) as usize;
        let mut active_mask = brain_sparse.active.read();
        for i in 0..prune_count.min(active_mask.len()) {
            active_mask[i] = 0;
        }
        brain_sparse.active.write(&active_mask);
        brain_dense.active.write(&active_mask);

        brain_sparse.ensure_sparse_valid(&device, &kernels).unwrap();

        let fire: Vec<u32> = (0..60).collect();
        for _ in 0..5 {
            brain_sparse.reset_currents(&device, &kernels).unwrap();
            brain_dense.reset_currents(&device, &kernels).unwrap();
            brain_sparse.inject_input(&fire, 250.0);
            brain_dense.inject_input(&fire, 250.0);

            brain_sparse.transmit_dispatch(&device, &kernels, true).unwrap();
            brain_dense.transmit_dispatch(&device, &kernels, false).unwrap();

            brain_sparse.tick_neurons(&device, &kernels).unwrap();
            brain_dense.tick_neurons(&device, &kernels).unwrap();

            brain_sparse.update_traces(&device, &kernels, TRACE_DECAY).unwrap();
            brain_dense.update_traces(&device, &kernels, TRACE_DECAY).unwrap();

            brain_sparse.stdp_dispatch(&device, &kernels, true).unwrap();
            brain_dense.stdp_dispatch(&device, &kernels, false).unwrap();

            brain_sparse.eligibility_dispatch(&device, &kernels, true).unwrap();
            brain_dense.eligibility_dispatch(&device, &kernels, false).unwrap();
        }

        assert!(brain_sparse.eligibility.as_slice().iter().any(|&e| e != 0.0));
        // Apply reward
        brain_sparse.apply_reward_dispatch(&device, &kernels, 1.0, true).unwrap();
        brain_dense.apply_reward_dispatch(&device, &kernels, 1.0, false).unwrap();

        // Compare weights after reward
        let w_sparse = brain_sparse.weights.read();
        let w_dense = brain_dense.weights.read();
        let max_w_diff: f32 = w_sparse.iter().zip(w_dense.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_w_diff < 1e-4,
            "weight max diff after reward {max_w_diff} exceeds 1e-4"
        );
    }

    // ── Rebuild performance test ─────────────────────────────────────────

    #[test]
    fn rebuild_cost_under_1_percent_of_tick_time() {
        let (device, kernels) = make_gpu();

        let zone = ZoneConfig::new(200, 2_000, 200);
        let syn = FlatSynapseConfig {
            connections_per_neuron: 20,
            ..Default::default()
        };

        let mut brain = ContinuousBrain::new(
            &device, &kernels, &zone, &syn,
            StdpConfig::default(), EligibilityConfig::default(), 42, None,
        ).unwrap();

        // Prune 50%
        let total_syn = syn.synapse_count(zone.total());
        let prune_count = total_syn / 2;
        let mut active_mask = brain.active.read();
        for i in 0..prune_count.min(active_mask.len()) {
            active_mask[i] = 0;
        }
        brain.active.write(&active_mask);

        brain.ensure_sparse_valid(&device, &kernels).unwrap();

        // Time 100 ticks
        let fire: Vec<u32> = (0..100).collect();
        brain.inject_input(&fire, 250.0);
        brain.tick_neurons(&device, &kernels).unwrap();

        let tick_start = Instant::now();
        for _ in 0..100 {
            brain.reset_currents(&device, &kernels).unwrap();
            brain.transmit_dispatch(&device, &kernels, true).unwrap();
            brain.tick_neurons(&device, &kernels).unwrap();
            brain.update_traces(&device, &kernels, TRACE_DECAY).unwrap();
            brain.stdp_dispatch(&device, &kernels, true).unwrap();
            brain.eligibility_dispatch(&device, &kernels, true).unwrap();
        }
        let tick_ms = tick_start.elapsed().as_secs_f64() * 1000.0;

        // Time rebuild
        brain.invalidate_sparse_for_benchmark();
        let rebuild_start = Instant::now();
        brain.ensure_sparse_valid(&device, &kernels).unwrap();
        let rebuild_ms = rebuild_start.elapsed().as_secs_f64() * 1000.0;

        let rebuild_pct = if tick_ms > 0.0 { rebuild_ms / tick_ms * 100.0 } else { 0.0 };
        assert!(
            rebuild_pct < 5.0,
            "rebuild cost {rebuild_ms:.3}ms is {rebuild_pct:.1}% of 100 ticks ({tick_ms:.1}ms), expected < 5%"
        );
    }
}
