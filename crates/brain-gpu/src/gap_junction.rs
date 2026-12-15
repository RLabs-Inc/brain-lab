//! GPU-accelerated gap junctions (electrical synapses)
//!
//! Gap junctions are bidirectional electrical connections between neurons.
//! Unlike chemical synapses: current flows both ways, proportional to
//! voltage difference (Ohm's law: I = g * (V_b - V_a)).
//!
//! Plasticity: conductance adapts via gLTP (spike-triggered potentiation)
//! and gLTD (burst-triggered depression), maintaining the network at the
//! edge of synchrony.

use metal::{MTLSize, ComputePipelineState, ComputeCommandEncoderRef};
use crate::{GpuDevice, GpuBuffer};

/// A group of gap junctions on the GPU.
///
/// Each gap junction connects a pair of neurons (neuron_a, neuron_b)
/// with a conductance value. Current flows bidirectionally based on
/// the voltage difference between the pair.
pub struct GpuGapJunctionGroup {
    /// Number of gap junctions in this group
    pub count: usize,

    /// First neuron in each pair
    pub neuron_a: GpuBuffer<u32>,
    /// Second neuron in each pair
    pub neuron_b: GpuBuffer<u32>,
    /// Conductance for each junction
    pub conductance: GpuBuffer<f32>,

    /// Minimum conductance (clamp floor)
    pub g_min: f32,
    /// Maximum conductance (clamp ceiling)
    pub g_max: f32,
}

impl GpuGapJunctionGroup {
    /// Create a new gap junction group from explicit index pairs.
    ///
    /// All junctions start with `initial_g` conductance.
    /// `neuron_a_indices` and `neuron_b_indices` must have the same length.
    pub fn new(
        device: &GpuDevice,
        neuron_a_indices: &[u32],
        neuron_b_indices: &[u32],
        initial_g: f32,
        g_min: f32,
        g_max: f32,
    ) -> Self {
        assert_eq!(
            neuron_a_indices.len(),
            neuron_b_indices.len(),
            "neuron_a and neuron_b index arrays must have the same length"
        );

        let count = neuron_a_indices.len();
        let metal_device = device.metal_device();

        Self {
            count,
            neuron_a: GpuBuffer::from_slice(metal_device, neuron_a_indices),
            neuron_b: GpuBuffer::from_slice(metal_device, neuron_b_indices),
            conductance: GpuBuffer::filled(metal_device, count, initial_g),
            g_min,
            g_max,
        }
    }

    /// Initialize conductance values via the gap_junction_init GPU kernel.
    ///
    /// Sets all conductances to `initial_g`. Useful for resetting after
    /// plasticity has modified values.
    pub fn encode_init(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        initial_g: f32,
    ) {
        encoder.set_compute_pipeline_state(pipeline);

        encoder.set_buffer(0, Some(&self.conductance.buffer), 0);
        encoder.set_bytes(1, 4, &initial_g as *const f32 as *const _);
        let num = self.count as u32;
        encoder.set_bytes(2, 4, &num as *const u32 as *const _);

        let threads = pipeline.max_total_threads_per_threadgroup().min(self.count as u64);
        let groups = (self.count as u64).div_ceil(threads);
        encoder.dispatch_thread_groups(
            MTLSize::new(groups, 1, 1),
            MTLSize::new(threads, 1, 1),
        );
    }

    /// Encode bidirectional gap junction transmission.
    ///
    /// For each junction: I_a += g * (V_b - V_a), I_b += g * (V_a - V_b).
    /// Uses atomic adds since multiple junctions may target the same neuron.
    ///
    /// `voltage`: membrane potential buffer (all neurons)
    /// `current`: external current buffer (all neurons) — receives gap junction current
    pub fn encode_transmit(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        voltage: &GpuBuffer<f32>,
        current: &GpuBuffer<f32>,
    ) {
        if self.count == 0 {
            return;
        }

        encoder.set_compute_pipeline_state(pipeline);

        encoder.set_buffer(0, Some(&voltage.buffer), 0);
        encoder.set_buffer(1, Some(&current.buffer), 0);
        encoder.set_buffer(2, Some(&self.neuron_a.buffer), 0);
        encoder.set_buffer(3, Some(&self.neuron_b.buffer), 0);
        encoder.set_buffer(4, Some(&self.conductance.buffer), 0);
        let num = self.count as u32;
        encoder.set_bytes(5, 4, &num as *const u32 as *const _);

        let threads = pipeline.max_total_threads_per_threadgroup().min(self.count as u64);
        let groups = (self.count as u64).div_ceil(threads);
        encoder.dispatch_thread_groups(
            MTLSize::new(groups, 1, 1),
            MTLSize::new(threads, 1, 1),
        );
    }

    /// Encode gap junction plasticity update.
    ///
    /// - gLTP: if either neuron spikes, conductance increases by `ltp_rate`
    /// - gLTD: if both neurons have high traces (bursting), conductance decreases
    ///   proportional to burst intensity above `burst_threshold`
    /// - Conductance clamped to [g_min, g_max]
    ///
    /// `fired`: spike flags for all neurons
    /// `trace`: activity traces for burst detection (pre_trace or post_trace)
    #[allow(clippy::too_many_arguments)]
    pub fn encode_plasticity(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        fired: &GpuBuffer<u32>,
        trace: &GpuBuffer<f32>,
        ltp_rate: f32,
        ltd_rate: f32,
        burst_threshold: f32,
    ) {
        if self.count == 0 {
            return;
        }

        encoder.set_compute_pipeline_state(pipeline);

        encoder.set_buffer(0, Some(&self.conductance.buffer), 0);
        encoder.set_buffer(1, Some(&fired.buffer), 0);
        encoder.set_buffer(2, Some(&trace.buffer), 0);
        encoder.set_buffer(3, Some(&self.neuron_a.buffer), 0);
        encoder.set_buffer(4, Some(&self.neuron_b.buffer), 0);
        encoder.set_bytes(5, 4, &ltp_rate as *const f32 as *const _);
        encoder.set_bytes(6, 4, &ltd_rate as *const f32 as *const _);
        encoder.set_bytes(7, 4, &burst_threshold as *const f32 as *const _);
        encoder.set_bytes(8, 4, &self.g_min as *const f32 as *const _);
        encoder.set_bytes(9, 4, &self.g_max as *const f32 as *const _);
        let num = self.count as u32;
        encoder.set_bytes(10, 4, &num as *const u32 as *const _);

        let threads = pipeline.max_total_threads_per_threadgroup().min(self.count as u64);
        let groups = (self.count as u64).div_ceil(threads);
        encoder.dispatch_thread_groups(
            MTLSize::new(groups, 1, 1),
            MTLSize::new(threads, 1, 1),
        );
    }

    /// Reset conductance to initial value (CPU-side).
    pub fn reset_conductance(&self, initial_g: f32) {
        self.conductance.fill(initial_g);
    }
}
