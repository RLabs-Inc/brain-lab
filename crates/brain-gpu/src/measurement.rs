//! Measurement — GPU-accelerated honest differential scoring
//!
//! Dispatches the measurement.metal kernels:
//! - `find_max_trace` — parallel reduction for max trace value (fixed-point atomic)
//! - `sum_target_traces` — sum normalized traces for target character's neurons
//! - `sum_other_traces` — sum normalized traces for ALL other characters' neurons
//! - `compute_anticipation_score` — single-thread avg(target) - avg(other) from sums
//! - `compute_differential_score` — threadgroup reduction for direct correct/incorrect differential
//!
//! C_diff = avg(traces[correct_char_neurons]) - avg(traces[ALL_other_char_neurons])
//!
//! Measured during SEPARATE test phase (no reward applied).
//! Traces zeroed before test phase begins.
//!
//! "Honest measurement means comparing correct against ALL others,
//!  not against one randomly-selected other character" — Session 39

use std::collections::HashMap;

use metal::MTLSize;

use crate::{GpuBuffer, GpuDevice, KernelRegistry, TokenEncoder};
use brain_core::Result;

/// Measurement infrastructure for honest differential scoring.
///
/// Builds char→neuron index mappings from a TokenEncoder, holds GPU scratch
/// buffers for kernel dispatch, and manages prepare_target() for per-character
/// buffer setup.
pub struct MeasurementState {
    // Character → neuron index mapping (from TokenEncoder base patterns)
    char_indices: HashMap<char, Vec<u32>>,
    /// Total neurons in the I/O layer
    io_size: usize,
    /// Neurons per token
    neurons_per_token: usize,

    // GPU scratch buffers (single-element atomics / results)
    /// Max trace value as fixed-point ×1,000,000 (atomic_uint)
    max_trace_fixed: GpuBuffer<u32>,
    /// Sum of target traces as fixed-point (atomic_uint)
    target_sum: GpuBuffer<u32>,
    /// Count of target neurons processed (atomic_uint)
    target_count: GpuBuffer<u32>,
    /// Sum of other (non-target) traces as fixed-point (atomic_uint)
    other_sum: GpuBuffer<u32>,
    /// Count of other neurons processed (atomic_uint)
    other_count: GpuBuffer<u32>,
    /// Output: differential score (single f32)
    result: GpuBuffer<f32>,

    // Per-character GPU index buffers (re-populated by prepare_target)
    /// Target character's neuron indices (neurons_per_token length)
    target_indices_buf: GpuBuffer<u32>,
    /// Bitmap over io_size: 1 if target neuron, 0 otherwise
    is_target_bitmap: GpuBuffer<u32>,
    /// All incorrect (non-target) character neuron indices concatenated
    incorrect_indices_buf: GpuBuffer<u32>,
    /// Number of incorrect indices currently populated
    incorrect_count: usize,

    // Sorted vocabulary for deterministic iteration
    vocabulary: Vec<char>,
}

impl MeasurementState {
    /// Build measurement state from a TokenEncoder.
    ///
    /// Extracts the char→neuron base pattern mapping and allocates GPU scratch
    /// buffers for all measurement kernel dispatches.
    pub fn from_encoder(device: &GpuDevice, encoder: &TokenEncoder) -> Self {
        let metal = device.metal_device();
        let io_size = encoder.io_size();
        let neurons_per_token = encoder.neurons_per_token();
        let vocabulary = encoder.vocabulary();

        // Copy base patterns from encoder
        let mut char_indices = HashMap::new();
        for &ch in &vocabulary {
            if let Some(base) = encoder.get_base(ch) {
                char_indices.insert(ch, base.clone());
            }
        }

        // Total incorrect indices = all chars except one target = (vocab_size - 1) * npt
        let max_incorrect = (vocabulary.len().saturating_sub(1)) * neurons_per_token;

        Self {
            char_indices,
            io_size,
            neurons_per_token,

            // Single-element scratch buffers
            max_trace_fixed: GpuBuffer::zeros(metal, 1),
            target_sum: GpuBuffer::zeros(metal, 1),
            target_count: GpuBuffer::zeros(metal, 1),
            other_sum: GpuBuffer::zeros(metal, 1),
            other_count: GpuBuffer::zeros(metal, 1),
            result: GpuBuffer::zeros(metal, 1),

            // Index buffers
            target_indices_buf: GpuBuffer::zeros(metal, neurons_per_token.max(1)),
            is_target_bitmap: GpuBuffer::zeros(metal, io_size.max(1)),
            incorrect_indices_buf: GpuBuffer::zeros(metal, max_incorrect.max(1)),
            incorrect_count: 0,

            vocabulary,
        }
    }

    /// Get the neuron indices for a character.
    pub fn get_indices(&self, ch: char) -> Option<&Vec<u32>> {
        self.char_indices.get(&ch)
    }

    /// All characters in the vocabulary, sorted.
    pub fn vocabulary(&self) -> &[char] {
        &self.vocabulary
    }

    /// Total neurons in the I/O layer.
    pub fn io_size(&self) -> usize {
        self.io_size
    }

    /// Neurons per token.
    pub fn neurons_per_token(&self) -> usize {
        self.neurons_per_token
    }

    /// Prepare GPU buffers for measuring a specific target character.
    ///
    /// Uploads:
    /// - `target_indices_buf`: the target char's neuron indices
    /// - `is_target_bitmap`: io_size bitmap with 1s at target neuron positions
    /// - `incorrect_indices_buf`: all OTHER chars' neuron indices concatenated
    ///
    /// Must be called before dispatching sum_target_traces, sum_other_traces,
    /// or compute_differential_score.
    pub fn prepare_target(&mut self, target: char) -> bool {
        let target_indices = match self.char_indices.get(&target) {
            Some(indices) => indices.clone(),
            None => return false,
        };

        // Upload target indices
        self.target_indices_buf.write(&target_indices);

        // Build is_target bitmap
        self.is_target_bitmap.fill(0u32);
        {
            let bitmap = self.is_target_bitmap.as_mut_slice();
            for &idx in &target_indices {
                if (idx as usize) < self.io_size {
                    bitmap[idx as usize] = 1;
                }
            }
        }

        // Build incorrect indices (all chars except target)
        let mut incorrect: Vec<u32> = Vec::new();
        for &ch in &self.vocabulary {
            if ch == target {
                continue;
            }
            if let Some(indices) = self.char_indices.get(&ch) {
                incorrect.extend_from_slice(indices);
            }
        }
        self.incorrect_count = incorrect.len();

        // Pad to buffer size if needed (buffer was allocated for max possible)
        let buf_size = self.incorrect_indices_buf.count;
        if incorrect.len() <= buf_size {
            self.incorrect_indices_buf.write(&incorrect);
        }

        true
    }

    /// Dispatch `find_max_trace` kernel — parallel reduction for max trace value.
    ///
    /// Uses fixed-point ×1,000,000 atomic max for GPU-safe comparison.
    /// Result stored in self.max_trace_fixed.
    pub fn gpu_find_max_trace(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        traces: &GpuBuffer<f32>,
    ) -> Result<f32> {
        self.max_trace_fixed.fill(0u32);

        let pipeline = kernels.get("find_max_trace")?;
        let command_buffer = device.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&traces.buffer), 0);
        encoder.set_buffer(1, Some(&self.max_trace_fixed.buffer), 0);
        let count = traces.count as u32;
        encoder.set_bytes(2, 4, &count as *const u32 as *const _);

        let threads = pipeline.max_total_threads_per_threadgroup().min(traces.count as u64);
        let groups = (traces.count as u64).div_ceil(threads);
        encoder.dispatch_thread_groups(
            MTLSize::new(groups, 1, 1),
            MTLSize::new(threads, 1, 1),
        );

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        let max_fixed = self.max_trace_fixed.get(0);
        Ok(max_fixed as f32 / 1_000_000.0)
    }

    /// Dispatch `sum_target_traces` kernel — sum normalized traces for target char's neurons.
    ///
    /// Must call prepare_target() and gpu_find_max_trace() first.
    /// Result stored in self.target_sum and self.target_count.
    pub fn gpu_sum_target_traces(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        traces: &GpuBuffer<f32>,
    ) -> Result<(f32, u32)> {
        self.target_sum.fill(0u32);
        self.target_count.fill(0u32);

        let pipeline = kernels.get("sum_target_traces")?;
        let command_buffer = device.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&traces.buffer), 0);
        encoder.set_buffer(1, Some(&self.target_indices_buf.buffer), 0);
        encoder.set_buffer(2, Some(&self.target_sum.buffer), 0);
        encoder.set_buffer(3, Some(&self.target_count.buffer), 0);
        let max_fixed = self.max_trace_fixed.get(0);
        encoder.set_bytes(4, 4, &max_fixed as *const u32 as *const _);
        let num_targets = self.neurons_per_token as u32;
        encoder.set_bytes(5, 4, &num_targets as *const u32 as *const _);

        let threads = pipeline.max_total_threads_per_threadgroup().min(self.neurons_per_token as u64);
        let groups = (self.neurons_per_token as u64).div_ceil(threads);
        encoder.dispatch_thread_groups(
            MTLSize::new(groups, 1, 1),
            MTLSize::new(threads, 1, 1),
        );

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        let sum_fixed = self.target_sum.get(0);
        let count = self.target_count.get(0);
        Ok((sum_fixed as f32 / 1_000_000.0, count))
    }

    /// Dispatch `sum_other_traces` kernel — sum normalized traces for all non-target neurons.
    ///
    /// Must call prepare_target() and gpu_find_max_trace() first.
    /// Uses the is_target_bitmap to skip target neurons.
    /// Result stored in self.other_sum and self.other_count.
    pub fn gpu_sum_other_traces(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        traces: &GpuBuffer<f32>,
    ) -> Result<(f32, u32)> {
        self.other_sum.fill(0u32);
        self.other_count.fill(0u32);

        let pipeline = kernels.get("sum_other_traces")?;
        let command_buffer = device.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&traces.buffer), 0);
        encoder.set_buffer(1, Some(&self.is_target_bitmap.buffer), 0);
        encoder.set_buffer(2, Some(&self.other_sum.buffer), 0);
        encoder.set_buffer(3, Some(&self.other_count.buffer), 0);
        let max_fixed = self.max_trace_fixed.get(0);
        encoder.set_bytes(4, 4, &max_fixed as *const u32 as *const _);
        let total_count = self.io_size as u32;
        encoder.set_bytes(5, 4, &total_count as *const u32 as *const _);

        let threads = pipeline.max_total_threads_per_threadgroup().min(self.io_size as u64);
        let groups = (self.io_size as u64).div_ceil(threads);
        encoder.dispatch_thread_groups(
            MTLSize::new(groups, 1, 1),
            MTLSize::new(threads, 1, 1),
        );

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        let sum_fixed = self.other_sum.get(0);
        let count = self.other_count.get(0);
        Ok((sum_fixed as f32 / 1_000_000.0, count))
    }

    /// Dispatch `compute_differential_score` kernel — single-dispatch threadgroup reduction.
    ///
    /// Computes C_diff = avg(traces[correct]) - avg(traces[incorrect]) entirely on GPU
    /// using threadgroup-local max finding, normalization, and sum reduction.
    ///
    /// Must call prepare_target() first.
    /// Dispatched as exactly 1 threadgroup of 256 threads (kernel uses hardcoded stride=256).
    pub fn gpu_compute_differential_score(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        traces: &GpuBuffer<f32>,
    ) -> Result<f32> {
        self.result.fill(0.0f32);

        let pipeline = kernels.get("compute_differential_score")?;
        let command_buffer = device.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&traces.buffer), 0);
        encoder.set_buffer(1, Some(&self.target_indices_buf.buffer), 0);
        encoder.set_buffer(2, Some(&self.incorrect_indices_buf.buffer), 0);
        encoder.set_buffer(3, Some(&self.result.buffer), 0);
        let num_correct = self.neurons_per_token as u32;
        encoder.set_bytes(4, 4, &num_correct as *const u32 as *const _);
        let num_incorrect = self.incorrect_count as u32;
        encoder.set_bytes(5, 4, &num_incorrect as *const u32 as *const _);
        let total_neurons = self.io_size as u32;
        encoder.set_bytes(6, 4, &total_neurons as *const u32 as *const _);

        // Single threadgroup of 256 threads (kernel uses hardcoded stride=256)
        encoder.dispatch_thread_groups(
            MTLSize::new(1, 1, 1),
            MTLSize::new(256, 1, 1),
        );

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        Ok(self.result.get(0))
    }

    /// Multi-step measurement pipeline using the 4-kernel approach.
    ///
    /// 1. find_max_trace — normalize all traces
    /// 2. sum_target_traces — accumulate target char's trace activity
    /// 3. sum_other_traces — accumulate all other chars' trace activity
    /// 4. compute_anticipation_score — avg(target) - avg(other)
    ///
    /// Must call prepare_target() first.
    pub fn gpu_anticipation_score(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        traces: &GpuBuffer<f32>,
    ) -> Result<f32> {
        // Reset all scratch buffers
        self.max_trace_fixed.fill(0u32);
        self.target_sum.fill(0u32);
        self.target_count.fill(0u32);
        self.other_sum.fill(0u32);
        self.other_count.fill(0u32);
        self.result.fill(0.0f32);

        let command_buffer = device.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        // Step 1: find_max_trace
        {
            let pipeline = kernels.get("find_max_trace")?;
            encoder.set_compute_pipeline_state(pipeline);
            encoder.set_buffer(0, Some(&traces.buffer), 0);
            encoder.set_buffer(1, Some(&self.max_trace_fixed.buffer), 0);
            let count = traces.count as u32;
            encoder.set_bytes(2, 4, &count as *const u32 as *const _);

            let threads = pipeline.max_total_threads_per_threadgroup().min(traces.count as u64);
            let groups = (traces.count as u64).div_ceil(threads);
            encoder.dispatch_thread_groups(
                MTLSize::new(groups, 1, 1),
                MTLSize::new(threads, 1, 1),
            );
        }

        // Step 2: sum_target_traces
        {
            let pipeline = kernels.get("sum_target_traces")?;
            encoder.set_compute_pipeline_state(pipeline);
            encoder.set_buffer(0, Some(&traces.buffer), 0);
            encoder.set_buffer(1, Some(&self.target_indices_buf.buffer), 0);
            encoder.set_buffer(2, Some(&self.target_sum.buffer), 0);
            encoder.set_buffer(3, Some(&self.target_count.buffer), 0);
            // max_fixed is buffer(4) as constant — but it's a buffer from step 1
            encoder.set_buffer(4, Some(&self.max_trace_fixed.buffer), 0);
            let num_targets = self.neurons_per_token as u32;
            encoder.set_bytes(5, 4, &num_targets as *const u32 as *const _);

            let threads = pipeline.max_total_threads_per_threadgroup().min(self.neurons_per_token as u64);
            let groups = (self.neurons_per_token as u64).div_ceil(threads);
            encoder.dispatch_thread_groups(
                MTLSize::new(groups, 1, 1),
                MTLSize::new(threads, 1, 1),
            );
        }

        // Step 3: sum_other_traces
        {
            let pipeline = kernels.get("sum_other_traces")?;
            encoder.set_compute_pipeline_state(pipeline);
            encoder.set_buffer(0, Some(&traces.buffer), 0);
            encoder.set_buffer(1, Some(&self.is_target_bitmap.buffer), 0);
            encoder.set_buffer(2, Some(&self.other_sum.buffer), 0);
            encoder.set_buffer(3, Some(&self.other_count.buffer), 0);
            encoder.set_buffer(4, Some(&self.max_trace_fixed.buffer), 0);
            let total_count = self.io_size as u32;
            encoder.set_bytes(5, 4, &total_count as *const u32 as *const _);

            let threads = pipeline.max_total_threads_per_threadgroup().min(self.io_size as u64);
            let groups = (self.io_size as u64).div_ceil(threads);
            encoder.dispatch_thread_groups(
                MTLSize::new(groups, 1, 1),
                MTLSize::new(threads, 1, 1),
            );
        }

        // Step 4: compute_anticipation_score (single thread)
        {
            let pipeline = kernels.get("compute_anticipation_score")?;
            encoder.set_compute_pipeline_state(pipeline);
            encoder.set_buffer(0, Some(&self.target_sum.buffer), 0);
            encoder.set_buffer(1, Some(&self.target_count.buffer), 0);
            encoder.set_buffer(2, Some(&self.other_sum.buffer), 0);
            encoder.set_buffer(3, Some(&self.other_count.buffer), 0);
            encoder.set_buffer(4, Some(&self.result.buffer), 0);

            encoder.dispatch_thread_groups(
                MTLSize::new(1, 1, 1),
                MTLSize::new(1, 1, 1),
            );
        }

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        Ok(self.result.get(0))
    }

    // ── Session I: Differentials + Validation ────────────────────

    /// Measure C_diff for a character: avg(correct) - avg(ALL others).
    ///
    /// This is the honest measurement from Session 39. It compares the target
    /// character's neuron traces against ALL other characters combined — not
    /// against one randomly-selected alternative.
    ///
    /// Returns C_diff as a single f32. Positive means the network is
    /// anticipating the correct character; negative means it's confused.
    pub fn measure_char_differential(
        &mut self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        traces: &GpuBuffer<f32>,
        target: char,
    ) -> Result<f32> {
        if !self.prepare_target(target) {
            return Err(brain_core::BrainError::InvalidConfig(format!(
                "Unknown character '{target}' not in vocabulary"
            )));
        }
        self.gpu_compute_differential_score(device, kernels, traces)
    }

    /// Measure D_diff at an ambiguity point: avg(expected) - avg(alternative).
    ///
    /// Unlike C_diff which compares one char against ALL others, D_diff compares
    /// exactly two specific characters — useful at disambiguation points like
    /// "th" → 'e' or 'a'.
    ///
    /// Uses the same `compute_differential_score` GPU kernel but with only the
    /// alternative character's neurons as the "incorrect" set.
    pub fn measure_disambiguation(
        &mut self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        traces: &GpuBuffer<f32>,
        expected: char,
        alternative: char,
    ) -> Result<f32> {
        let expected_indices = self.char_indices.get(&expected).cloned().ok_or_else(|| {
            brain_core::BrainError::InvalidConfig(format!(
                "Unknown character '{expected}' not in vocabulary"
            ))
        })?;
        let alt_indices = self.char_indices.get(&alternative).cloned().ok_or_else(|| {
            brain_core::BrainError::InvalidConfig(format!(
                "Unknown character '{alternative}' not in vocabulary"
            ))
        })?;

        // Upload expected as "correct" indices
        self.target_indices_buf.write(&expected_indices);

        // Upload alternative as the only "incorrect" set
        self.incorrect_indices_buf.write(&alt_indices);
        self.incorrect_count = alt_indices.len();

        self.result.fill(0.0f32);

        let pipeline = kernels.get("compute_differential_score")?;
        let command_buffer = device.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&traces.buffer), 0);
        encoder.set_buffer(1, Some(&self.target_indices_buf.buffer), 0);
        encoder.set_buffer(2, Some(&self.incorrect_indices_buf.buffer), 0);
        encoder.set_buffer(3, Some(&self.result.buffer), 0);
        let num_correct = expected_indices.len() as u32;
        encoder.set_bytes(4, 4, &num_correct as *const u32 as *const _);
        let num_incorrect = alt_indices.len() as u32;
        encoder.set_bytes(5, 4, &num_incorrect as *const u32 as *const _);
        let total_neurons = self.io_size as u32;
        encoder.set_bytes(6, 4, &total_neurons as *const u32 as *const _);

        // Single threadgroup of 256 threads (kernel uses hardcoded stride=256)
        encoder.dispatch_thread_groups(
            MTLSize::new(1, 1, 1),
            MTLSize::new(256, 1, 1),
        );

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        Ok(self.result.get(0))
    }

    /// CPU reference: predict character scores from trace values.
    ///
    /// Computes the average trace for each character's neuron group on CPU,
    /// returns sorted (char, score) pairs in descending order of score.
    /// This duplicates TokenEncoder::predict_from_traces but works directly
    /// from MeasurementState's char_indices (no encoder dependency needed).
    pub fn cpu_predict_from_traces(&self, traces: &[f32]) -> Vec<(char, f32)> {
        let mut predictions: Vec<(char, f32)> = self
            .char_indices
            .iter()
            .map(|(&ch, indices)| {
                let sum: f32 = indices
                    .iter()
                    .filter_map(|&idx| traces.get(idx as usize))
                    .sum();
                let count = indices
                    .iter()
                    .filter(|&&idx| (idx as usize) < traces.len())
                    .count();
                let avg = if count > 0 { sum / count as f32 } else { 0.0 };
                (ch, avg)
            })
            .collect();
        predictions.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        predictions
    }

    /// CPU reference: compute C_diff for a character.
    ///
    /// C_diff = avg(traces[correct_char_neurons]) - avg(traces[ALL_other_char_neurons])
    ///
    /// This is the CPU-side equivalent of measure_char_differential().
    /// Used for cross-validation: GPU and CPU must agree in sign.
    pub fn cpu_char_differential(&self, traces: &[f32], target: char) -> Option<f32> {
        let target_indices = self.char_indices.get(&target)?;

        // Average trace for target character's neurons
        let target_sum: f32 = target_indices
            .iter()
            .filter_map(|&idx| traces.get(idx as usize))
            .sum();
        let target_count = target_indices
            .iter()
            .filter(|&&idx| (idx as usize) < traces.len())
            .count();
        let target_avg = if target_count > 0 {
            target_sum / target_count as f32
        } else {
            0.0
        };

        // Average trace for ALL other characters' neurons combined
        let mut other_sum: f32 = 0.0;
        let mut other_count: usize = 0;
        for (&ch, indices) in &self.char_indices {
            if ch == target {
                continue;
            }
            for &idx in indices {
                if let Some(&val) = traces.get(idx as usize) {
                    other_sum += val;
                    other_count += 1;
                }
            }
        }
        let other_avg = if other_count > 0 {
            other_sum / other_count as f32
        } else {
            0.0
        };

        Some(target_avg - other_avg)
    }

    /// Cross-validate GPU and CPU C_diff computations.
    ///
    /// Runs both GPU (measure_char_differential) and CPU (cpu_char_differential)
    /// and returns true if they agree in sign.
    ///
    /// Both zero → agreement (true). Opposite signs → disagreement (false).
    pub fn cross_validate(
        &mut self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        traces: &GpuBuffer<f32>,
        target: char,
    ) -> Result<bool> {
        let gpu_diff = self.measure_char_differential(device, kernels, traces, target)?;
        let trace_data = traces.read();
        let cpu_diff = self.cpu_char_differential(&trace_data, target).ok_or_else(|| {
            brain_core::BrainError::InvalidConfig(format!(
                "Unknown character '{target}' not in vocabulary"
            ))
        })?;

        // Agree in sign: both positive, both negative, or both ~zero
        let threshold = 1e-6;
        let agrees = if gpu_diff.abs() < threshold && cpu_diff.abs() < threshold {
            true // Both effectively zero
        } else {
            gpu_diff.signum() == cpu_diff.signum()
        };

        Ok(agrees)
    }

    /// Zero a trace buffer — test phase protocol.
    ///
    /// Must be called before measuring to ensure clean measurement.
    /// "Traces zeroed before test phase begins" — BRAIN_SPEC.md
    pub fn zero_traces(traces: &GpuBuffer<f32>) {
        traces.fill(0.0f32);
    }
}
