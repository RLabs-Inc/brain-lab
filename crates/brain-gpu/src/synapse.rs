//! GPU-accelerated synapse groups

use metal::{MTLSize, ComputePipelineState, ComputeCommandEncoderRef};
use brain_core::{Connectivity, LearningConfig, Neurochemistry, Result, SynapseConfig};
use crate::{GpuDevice, GpuBuffer, GpuPopulation, KernelRegistry};
use rand::Rng;

/// A group of synapses on the GPU
pub struct GpuSynapseGroup {
    pub name: String,
    pub count: usize,
    pub pre_pop_size: usize,
    pub post_pop_size: usize,

    // Connectivity (GPU arrays)
    pub pre_indices: GpuBuffer<u32>,
    pub post_indices: GpuBuffer<u32>,

    // Weights (learnable)
    pub weights: GpuBuffer<f32>,

    // Weight bounds (for STDP)
    pub w_min: f32,
    pub w_max: f32,

    // STDP traces and eligibility
    pub pre_trace: GpuBuffer<f32>,
    pub post_trace: GpuBuffer<f32>,
    pub eligibility: GpuBuffer<f32>,

    // Gain modulation
    pub gain: f32,

    // STDP parameters
    pub a_plus: f32,
    pub a_minus: f32,
    pub trace_decay: f32,
    pub elig_decay: f32,

    // Learning enabled
    pub plastic: bool,

    // Structural plasticity (optional — initialized via with_plasticity)
    pub active: Option<GpuBuffer<u32>>,      // 1=exists, 0=pruned
    pub activity: Option<GpuBuffer<f32>>,    // Usage tracking
    pub distance: Option<GpuBuffer<f32>>,    // Pre-post 3D distance

    // Brain v2: STP (optional — initialized via init_v2_buffers or init_stp)
    pub facilitation: Option<GpuBuffer<f32>>,  // Release probability (u)
    pub depression: Option<GpuBuffer<f32>>,    // Resource depletion (x)

    // Brain v2: Delays (optional — initialized via init_delays)
    pub delay: Option<GpuBuffer<u32>>,         // Per-synapse delay (timesteps)
}

impl GpuSynapseGroup {
    /// Both legacy network constructors start with synapse defaults. Apply
    /// the selected reward rule's timing parameters before the first spike.
    pub(crate) fn configure_reward_stdp(&mut self, learning: &LearningConfig) {
        if learning.rule.uses_reward() {
            let params = &learning.reward_stdp;
            self.a_plus = params.stdp.a_plus;
            self.a_minus = params.stdp.a_minus;
            self.trace_decay = params.stdp.trace_decay;
            self.elig_decay = params.eligibility_decay;
        }
    }

    /// Create a new synapse group
    pub fn new(
        device: &GpuDevice,
        config: &SynapseConfig,
        pre_pop: &GpuPopulation,
        post_pop: &GpuPopulation,
    ) -> Self {
        let metal_device = device.metal_device();

        let (pre_indices, post_indices) = build_connectivity(
            &config.connectivity,
            pre_pop.count,
            post_pop.count,
        );

        let count = pre_indices.len();

        // Weight bounds based on pre-neuron type (Dale's Law)
        let (w_min, w_max) = config.weight_bounds.unwrap_or_else(|| {
            if pre_pop.is_excitatory {
                (0.0, 1.0)
            } else {
                (-1.0, 0.0)
            }
        });

        // Initial weights (respect sign from Dale's Law)
        let sign = if pre_pop.is_excitatory { 1.0 } else { -1.0 };
        let weights: Vec<f32> = vec![config.initial_weight * sign; count];

        Self {
            name: config.name.clone(),
            count,
            pre_pop_size: pre_pop.count,
            post_pop_size: post_pop.count,

            pre_indices: GpuBuffer::from_slice(metal_device, &pre_indices),
            post_indices: GpuBuffer::from_slice(metal_device, &post_indices),
            weights: GpuBuffer::from_slice(metal_device, &weights),

            w_min,
            w_max,

            pre_trace: GpuBuffer::zeros(metal_device, pre_pop.count),
            post_trace: GpuBuffer::zeros(metal_device, post_pop.count),
            eligibility: GpuBuffer::zeros(metal_device, count),

            gain: config.gain,

            a_plus: 0.01,
            a_minus: 0.012,
            trace_decay: 0.95,
            elig_decay: 0.95,

            plastic: config.plastic,

            active: None,
            activity: None,
            distance: None,

            facilitation: None,
            depression: None,

            delay: None,
        }
    }

    /// Create a synapse group with structural plasticity buffers initialized.
    ///
    /// All synapses start as active=1. Activity and distance initialized to zero
    /// (call `compute_distances()` to populate distances from 3D positions).
    pub fn with_plasticity(
        device: &GpuDevice,
        config: &SynapseConfig,
        pre_pop: &GpuPopulation,
        post_pop: &GpuPopulation,
    ) -> Self {
        let mut group = Self::new(device, config, pre_pop, post_pop);
        let metal_device = device.metal_device();

        // All synapses start active
        group.active = Some(GpuBuffer::filled(metal_device, group.count, 1u32));
        // Activity tracking starts at zero
        group.activity = Some(GpuBuffer::zeros(metal_device, group.count));
        // Distance starts at zero (populate with compute_distances)
        group.distance = Some(GpuBuffer::zeros(metal_device, group.count));

        group
    }

    /// Create a synapse group with GPU-generated connectivity.
    ///
    /// All buffers allocated directly on GPU via `GpuBuffer::new()` (no CPU Vec).
    /// Dispatches Metal kernels to fill connectivity, weights, and traces.
    /// This is the fast path for large networks (500K+ neurons).
    pub fn new_gpu(
        device: &GpuDevice,
        kernels: &KernelRegistry,
        config: &SynapseConfig,
        pre_pop: &GpuPopulation,
        post_pop: &GpuPopulation,
        seed: u32,
    ) -> Result<Self> {
        let metal_device = device.metal_device();
        let pre_size = pre_pop.count;
        let post_size = post_pop.count;

        // Calculate synapse count based on connectivity pattern
        let count = match &config.connectivity {
            Connectivity::AllToAll => pre_size * post_size,
            Connectivity::OneToOne => pre_size.min(post_size),
            Connectivity::Random { probability } => {
                let total = pre_size as u64 * post_size as u64;
                (total as f64 * *probability as f64) as usize
            }
            Connectivity::SmallWorld { k, .. } => {
                let n = pre_size.min(post_size);
                n * k
            }
            Connectivity::Custom { pre_indices, .. } => pre_indices.len(),
            _ => {
                let total = pre_size as u64 * post_size as u64;
                (total as f64 * 0.1) as usize
            }
        };

        if count == 0 {
            // Fallback to CPU path for degenerate case
            return Ok(Self::new(device, config, pre_pop, post_pop));
        }

        // Allocate GPU buffers — no CPU Vec, just Metal shared memory
        let pre_indices = GpuBuffer::<u32>::new(metal_device, count);
        let post_indices = GpuBuffer::<u32>::new(metal_device, count);
        let weights = GpuBuffer::<f32>::new(metal_device, count);
        let pre_trace = GpuBuffer::<f32>::new(metal_device, pre_size);
        let post_trace = GpuBuffer::<f32>::new(metal_device, post_size);
        let eligibility = GpuBuffer::<f32>::new(metal_device, count);

        // Weight value
        let sign: f32 = if pre_pop.is_excitatory { 1.0 } else { -1.0 };
        let initial_w = config.initial_weight * sign;

        // Weight bounds (Dale's Law)
        let (w_min, w_max) = config.weight_bounds.unwrap_or_else(|| {
            if pre_pop.is_excitatory { (0.0, 1.0) } else { (-1.0, 0.0) }
        });

        // === Dispatch all initialization in one command buffer ===
        let command_buffer = device.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        // 1. Generate connectivity
        let count_u32 = count as u32;
        let pre_size_u32 = pre_size as u32;
        let post_size_u32 = post_size as u32;

        match &config.connectivity {
            Connectivity::Random { .. } => {
                let pipeline = kernels.get("generate_random_connectivity")?;
                encoder.set_compute_pipeline_state(pipeline);
                encoder.set_buffer(0, Some(&pre_indices.buffer), 0);
                encoder.set_buffer(1, Some(&post_indices.buffer), 0);
                encoder.set_bytes(2, 4, &pre_size_u32 as *const u32 as *const _);
                encoder.set_bytes(3, 4, &post_size_u32 as *const u32 as *const _);
                encoder.set_bytes(4, 4, &count_u32 as *const u32 as *const _);
                encoder.set_bytes(5, 4, &seed as *const u32 as *const _);
                dispatch_1d(encoder, pipeline, count);
            }
            Connectivity::AllToAll => {
                let pipeline = kernels.get("generate_all_to_all")?;
                encoder.set_compute_pipeline_state(pipeline);
                encoder.set_buffer(0, Some(&pre_indices.buffer), 0);
                encoder.set_buffer(1, Some(&post_indices.buffer), 0);
                encoder.set_bytes(2, 4, &post_size_u32 as *const u32 as *const _);
                encoder.set_bytes(3, 4, &count_u32 as *const u32 as *const _);
                dispatch_1d(encoder, pipeline, count);
            }
            Connectivity::OneToOne => {
                let pipeline = kernels.get("generate_one_to_one")?;
                encoder.set_compute_pipeline_state(pipeline);
                encoder.set_buffer(0, Some(&pre_indices.buffer), 0);
                encoder.set_buffer(1, Some(&post_indices.buffer), 0);
                encoder.set_bytes(2, 4, &count_u32 as *const u32 as *const _);
                dispatch_1d(encoder, pipeline, count);
            }
            Connectivity::SmallWorld { k, p } => {
                let k_u32 = *k as u32;
                // Phase 1: ring lattice
                let ring_pipeline = kernels.get("generate_small_world_ring")?;
                encoder.set_compute_pipeline_state(ring_pipeline);
                encoder.set_buffer(0, Some(&pre_indices.buffer), 0);
                encoder.set_buffer(1, Some(&post_indices.buffer), 0);
                let n_u32 = pre_size.min(post_size) as u32;
                encoder.set_bytes(2, 4, &n_u32 as *const u32 as *const _);
                encoder.set_bytes(3, 4, &k_u32 as *const u32 as *const _);
                encoder.set_bytes(4, 4, &count_u32 as *const u32 as *const _);
                dispatch_1d(encoder, ring_pipeline, count);

                // Phase 2: rewire
                let rewire_pipeline = kernels.get("rewire_small_world")?;
                encoder.set_compute_pipeline_state(rewire_pipeline);
                encoder.set_buffer(0, Some(&post_indices.buffer), 0);
                encoder.set_bytes(1, 4, &n_u32 as *const u32 as *const _);
                encoder.set_bytes(2, 4, p as *const f32 as *const _);
                encoder.set_bytes(3, 4, &count_u32 as *const u32 as *const _);
                let rewire_seed = seed.wrapping_add(0x12345678);
                encoder.set_bytes(4, 4, &rewire_seed as *const u32 as *const _);
                dispatch_1d(encoder, rewire_pipeline, count);
            }
            Connectivity::Custom { pre_indices: pre_idx, post_indices: post_idx } => {
                // Custom: upload from CPU (these are user-provided, typically small)
                pre_indices.write(pre_idx);
                post_indices.write(post_idx);
            }
            _ => {
                // Fallback: random with 10%
                let pipeline = kernels.get("generate_random_connectivity")?;
                encoder.set_compute_pipeline_state(pipeline);
                encoder.set_buffer(0, Some(&pre_indices.buffer), 0);
                encoder.set_buffer(1, Some(&post_indices.buffer), 0);
                encoder.set_bytes(2, 4, &pre_size_u32 as *const u32 as *const _);
                encoder.set_bytes(3, 4, &post_size_u32 as *const u32 as *const _);
                encoder.set_bytes(4, 4, &count_u32 as *const u32 as *const _);
                encoder.set_bytes(5, 4, &seed as *const u32 as *const _);
                dispatch_1d(encoder, pipeline, count);
            }
        }

        // 2. Fill weights with initial value
        encode_fill_f32(encoder, kernels.get("fill_f32")?, &weights, initial_w, count);

        // 3. Zero traces and eligibility
        encode_fill_f32(encoder, kernels.get("fill_f32")?, &pre_trace, 0.0, pre_size);
        encode_fill_f32(encoder, kernels.get("fill_f32")?, &post_trace, 0.0, post_size);
        encode_fill_f32(encoder, kernels.get("fill_f32")?, &eligibility, 0.0, count);

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        Ok(Self {
            name: config.name.clone(),
            count,
            pre_pop_size: pre_pop.count,
            post_pop_size: post_pop.count,
            pre_indices,
            post_indices,
            weights,
            w_min,
            w_max,
            pre_trace,
            post_trace,
            eligibility,
            gain: config.gain,
            a_plus: 0.01,
            a_minus: 0.012,
            trace_decay: 0.95,
            elig_decay: 0.95,
            plastic: config.plastic,
            active: None,
            activity: None,
            distance: None,
            facilitation: None,
            depression: None,
            delay: None,
        })
    }

    /// Encode GPU distance computation for all synapses.
    pub fn encode_compute_distances(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        pre_pop: &GpuPopulation,
        post_pop: &GpuPopulation,
    ) {
        let distance = self.distance.as_ref().expect("distance buffer not initialized");
        let pre_x = pre_pop.pos_x.as_ref().expect("pre missing pos_x");
        let pre_y = pre_pop.pos_y.as_ref().expect("pre missing pos_y");
        let pre_z = pre_pop.pos_z.as_ref().expect("pre missing pos_z");
        let post_x = post_pop.pos_x.as_ref().expect("post missing pos_x");
        let post_y = post_pop.pos_y.as_ref().expect("post missing pos_y");
        let post_z = post_pop.pos_z.as_ref().expect("post missing pos_z");

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&distance.buffer), 0);
        encoder.set_buffer(1, Some(&self.pre_indices.buffer), 0);
        encoder.set_buffer(2, Some(&self.post_indices.buffer), 0);
        encoder.set_buffer(3, Some(&pre_x.buffer), 0);
        encoder.set_buffer(4, Some(&pre_y.buffer), 0);
        encoder.set_buffer(5, Some(&pre_z.buffer), 0);
        encoder.set_buffer(6, Some(&post_x.buffer), 0);
        encoder.set_buffer(7, Some(&post_y.buffer), 0);
        encoder.set_buffer(8, Some(&post_z.buffer), 0);
        let n = self.count as u32;
        encoder.set_bytes(9, 4, &n as *const u32 as *const _);
        dispatch_1d(encoder, pipeline, self.count);
    }

    /// Encode GPU zero-pruned-weights operation.
    pub fn encode_zero_pruned_weights(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
    ) {
        self.encode_zero_pruned(encoder, pipeline, &self.weights);
    }

    pub(crate) fn encode_zero_pruned(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        values: &GpuBuffer<f32>,
    ) {
        if self.count == 0 {
            return;
        }
        if let Some(active) = &self.active {
            encoder.set_compute_pipeline_state(pipeline);
            encoder.set_buffer(0, Some(&values.buffer), 0);
            encoder.set_buffer(1, Some(&active.buffer), 0);
            let n = self.count as u32;
            encoder.set_bytes(2, 4, &n as *const u32 as *const _);
            dispatch_1d(encoder, pipeline, self.count);
        }
    }

    /// Compute distances from pre/post population 3D positions.
    ///
    /// Requires both populations to have positions (pos_x/y/z) and
    /// the distance buffer to be initialized (via with_plasticity).
    /// Computes Euclidean distance for each synapse: sqrt(dx² + dy² + dz²).
    pub fn compute_distances(
        &self,
        pre_pop: &GpuPopulation,
        post_pop: &GpuPopulation,
    ) {
        let distance = self.distance.as_ref().expect("distance buffer not initialized");
        let pre_x = pre_pop.pos_x.as_ref().expect("pre population missing pos_x");
        let pre_y = pre_pop.pos_y.as_ref().expect("pre population missing pos_y");
        let pre_z = pre_pop.pos_z.as_ref().expect("pre population missing pos_z");
        let post_x = post_pop.pos_x.as_ref().expect("post population missing pos_x");
        let post_y = post_pop.pos_y.as_ref().expect("post population missing pos_y");
        let post_z = post_pop.pos_z.as_ref().expect("post population missing pos_z");

        let pre_idx = self.pre_indices.as_slice();
        let post_idx = self.post_indices.as_slice();
        let px = pre_x.as_slice();
        let py = pre_y.as_slice();
        let pz = pre_z.as_slice();
        let qx = post_x.as_slice();
        let qy = post_y.as_slice();
        let qz = post_z.as_slice();

        let dist = distance.as_mut_slice();
        for i in 0..self.count {
            let pi = pre_idx[i] as usize;
            let qi = post_idx[i] as usize;
            let dx = px[pi] - qx[qi];
            let dy = py[pi] - qy[qi];
            let dz = pz[pi] - qz[qi];
            dist[i] = (dx * dx + dy * dy + dz * dz).sqrt();
        }
    }

    /// Encode synaptic transmission kernel
    pub fn encode_transmit(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        pre_fired: &GpuBuffer<u32>,
        post_current: &GpuBuffer<f32>,
    ) {
        encoder.set_compute_pipeline_state(pipeline);

        encoder.set_buffer(0, Some(&pre_fired.buffer), 0);
        encoder.set_buffer(1, Some(&self.pre_indices.buffer), 0);
        encoder.set_buffer(2, Some(&self.post_indices.buffer), 0);
        encoder.set_buffer(3, Some(&self.weights.buffer), 0);
        encoder.set_buffer(4, Some(&post_current.buffer), 0);
        encoder.set_bytes(5, 4, &self.gain as *const f32 as *const _);
        let count = self.count as u32;
        encoder.set_bytes(6, 4, &count as *const u32 as *const _);

        let threads_per_group = pipeline.max_total_threads_per_threadgroup().min(self.count as u64);
        let thread_groups = (self.count as u64).div_ceil(threads_per_group);

        encoder.dispatch_thread_groups(
            MTLSize::new(thread_groups, 1, 1),
            MTLSize::new(threads_per_group, 1, 1),
        );
    }

    /// Encode trace update kernel
    pub fn encode_update_traces(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        pre_fired: &GpuBuffer<u32>,
        post_fired: &GpuBuffer<u32>,
    ) {
        if !self.plastic {
            return;
        }

        encoder.set_compute_pipeline_state(pipeline);

        // Update pre traces
        encoder.set_buffer(0, Some(&self.pre_trace.buffer), 0);
        encoder.set_buffer(1, Some(&pre_fired.buffer), 0);
        encoder.set_bytes(2, 4, &self.trace_decay as *const f32 as *const _);
        let count = self.pre_pop_size as u32;
        encoder.set_bytes(3, 4, &count as *const u32 as *const _);

        let threads = pipeline.max_total_threads_per_threadgroup().min(self.pre_pop_size as u64);
        let groups = (self.pre_pop_size as u64).div_ceil(threads);
        encoder.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(threads, 1, 1));

        // Update post traces
        encoder.set_buffer(0, Some(&self.post_trace.buffer), 0);
        encoder.set_buffer(1, Some(&post_fired.buffer), 0);
        let count = self.post_pop_size as u32;
        encoder.set_bytes(3, 4, &count as *const u32 as *const _);

        let threads = pipeline.max_total_threads_per_threadgroup().min(self.post_pop_size as u64);
        let groups = (self.post_pop_size as u64).div_ceil(threads);
        encoder.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(threads, 1, 1));
    }

    /// Encode STDP weight update
    pub fn encode_stdp(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        pre_fired: &GpuBuffer<u32>,
        post_fired: &GpuBuffer<u32>,
    ) {
        if !self.plastic {
            return;
        }

        encoder.set_compute_pipeline_state(pipeline);

        encoder.set_buffer(0, Some(&self.weights.buffer), 0);
        encoder.set_buffer(1, Some(&self.pre_trace.buffer), 0);
        encoder.set_buffer(2, Some(&self.post_trace.buffer), 0);
        encoder.set_buffer(3, Some(&pre_fired.buffer), 0);
        encoder.set_buffer(4, Some(&post_fired.buffer), 0);
        encoder.set_buffer(5, Some(&self.pre_indices.buffer), 0);
        encoder.set_buffer(6, Some(&self.post_indices.buffer), 0);
        encoder.set_bytes(7, 4, &self.a_plus as *const f32 as *const _);
        encoder.set_bytes(8, 4, &self.a_minus as *const f32 as *const _);
        encoder.set_bytes(9, 4, &self.w_min as *const f32 as *const _);
        encoder.set_bytes(10, 4, &self.w_max as *const f32 as *const _);
        let count = self.count as u32;
        encoder.set_bytes(11, 4, &count as *const u32 as *const _);

        let threads = pipeline.max_total_threads_per_threadgroup().min(self.count as u64);
        let groups = (self.count as u64).div_ceil(threads);
        encoder.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(threads, 1, 1));
    }

    /// Record local spike timing without changing weights. A later scalar or
    /// chemical reward can then use the decaying eligibility.
    pub(crate) fn encode_update_eligibility(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        mask_pipeline: &ComputePipelineState,
        pre_fired: &GpuBuffer<u32>,
        post_fired: &GpuBuffer<u32>,
    ) {
        if !self.plastic || self.count == 0 {
            return;
        }

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&self.eligibility.buffer), 0);
        encoder.set_buffer(1, Some(&self.pre_trace.buffer), 0);
        encoder.set_buffer(2, Some(&self.post_trace.buffer), 0);
        encoder.set_buffer(3, Some(&pre_fired.buffer), 0);
        encoder.set_buffer(4, Some(&post_fired.buffer), 0);
        encoder.set_buffer(5, Some(&self.pre_indices.buffer), 0);
        encoder.set_buffer(6, Some(&self.post_indices.buffer), 0);
        encoder.set_bytes(7, 4, &self.elig_decay as *const f32 as *const _);
        encoder.set_bytes(8, 4, &self.a_plus as *const f32 as *const _);
        encoder.set_bytes(9, 4, &self.a_minus as *const f32 as *const _);
        let count = self.count as u32;
        encoder.set_bytes(10, 4, &count as *const u32 as *const _);
        dispatch_1d(encoder, pipeline, self.count);

        // A pruned slot retains its old endpoint indices. Discard any credit
        // there before reward can turn it back into a transmitting connection.
        self.encode_zero_pruned(encoder, mask_pipeline, &self.eligibility);
    }

    /// Encode reward application
    pub fn encode_apply_reward(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        reward: f32,
        learning_rate: f32,
    ) {
        if !self.plastic || reward.abs() < 0.001 {
            return;
        }

        encoder.set_compute_pipeline_state(pipeline);

        encoder.set_buffer(0, Some(&self.weights.buffer), 0);
        encoder.set_buffer(1, Some(&self.eligibility.buffer), 0);
        encoder.set_bytes(2, 4, &reward as *const f32 as *const _);
        encoder.set_bytes(3, 4, &self.w_min as *const f32 as *const _);
        encoder.set_bytes(4, 4, &self.w_max as *const f32 as *const _);
        encoder.set_bytes(5, 4, &learning_rate as *const f32 as *const _);
        let count = self.count as u32;
        encoder.set_bytes(6, 4, &count as *const u32 as *const _);

        let threads = pipeline.max_total_threads_per_threadgroup().min(self.count as u64);
        let groups = (self.count as u64).div_ceil(threads);
        encoder.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(threads, 1, 1));
    }

    /// Encode multi-chemical reward application kernel.
    ///
    /// Modulation formula (in shader):
    ///   ach * da * (1 + ne * ne_multiplier) * (1 - serotonin * serotonin_multiplier)
    /// Applied as: weight += eligibility * modulation, then eligibility decays.
    pub fn encode_apply_chemical_reward(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        chemicals: &Neurochemistry,
        ne_multiplier: f32,
        serotonin_multiplier: f32,
    ) {
        if !self.plastic || self.count == 0 {
            return;
        }

        encoder.set_compute_pipeline_state(pipeline);

        encoder.set_buffer(0, Some(&self.weights.buffer), 0);
        encoder.set_buffer(1, Some(&self.eligibility.buffer), 0);

        encoder.set_bytes(2, 4, &chemicals.dopamine as *const f32 as *const _);
        encoder.set_bytes(3, 4, &chemicals.norepinephrine as *const f32 as *const _);
        encoder.set_bytes(4, 4, &chemicals.acetylcholine as *const f32 as *const _);
        encoder.set_bytes(5, 4, &chemicals.serotonin as *const f32 as *const _);

        encoder.set_bytes(6, 4, &self.w_min as *const f32 as *const _);
        encoder.set_bytes(7, 4, &self.w_max as *const f32 as *const _);
        encoder.set_bytes(8, 4, &self.elig_decay as *const f32 as *const _);

        let count = self.count as u32;
        encoder.set_bytes(9, 4, &count as *const u32 as *const _);

        encoder.set_bytes(10, 4, &ne_multiplier as *const f32 as *const _);
        encoder.set_bytes(11, 4, &serotonin_multiplier as *const f32 as *const _);

        let threads = pipeline.max_total_threads_per_threadgroup().min(self.count as u64);
        let groups = (self.count as u64).div_ceil(threads);
        encoder.dispatch_thread_groups(
            MTLSize::new(groups, 1, 1),
            MTLSize::new(threads, 1, 1),
        );
    }

    /// Zero weights of pruned (inactive) synapses.
    ///
    /// After structural pruning sets active[i]=0, this ensures the weight is also 0
    /// so the standard transmit kernel produces no current for pruned synapses
    /// (weight * gain = 0).
    pub fn zero_pruned_weights(&self) {
        if let Some(active) = &self.active {
            let active_slice = active.as_slice();
            let weight_slice = self.weights.as_mut_slice();
            for i in 0..self.count {
                if active_slice[i] == 0 {
                    weight_slice[i] = 0.0;
                }
            }
        }
    }

    /// Initialize neutral v2 STP buffers (facilitation=1.0, depression=1.0).
    ///
    /// With these values, the STP-modulated effective weight equals the base weight:
    /// w_eff = w * 1.0 * 1.0 = w. This is the no-op STP state used when
    /// inhibitory neurons are enabled but STP is not yet active.
    pub fn init_v2_buffers(&mut self, metal_device: &metal::Device) {
        if self.facilitation.is_none() {
            self.facilitation = Some(GpuBuffer::filled(metal_device, self.count, 1.0f32));
        }
        if self.depression.is_none() {
            self.depression = Some(GpuBuffer::filled(metal_device, self.count, 1.0f32));
        }
    }

    /// Encode the synapse_transmit_v2_no_delay kernel.
    ///
    /// Like standard transmit but with:
    /// 1. Inhibition: neuron_type determines sign (exc=+1, inh=-1)
    /// 2. STP: effective weight = base_weight * facilitation * depression
    ///
    /// Requires neuron_type buffer from pre-population and facilitation/depression
    /// buffers on this synapse group (call init_v2_buffers first).
    pub fn encode_transmit_v2_no_delay(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        pre_fired: &GpuBuffer<u32>,
        post_current: &GpuBuffer<f32>,
        neuron_type: &GpuBuffer<u32>,
    ) {
        let facilitation = self.facilitation.as_ref()
            .expect("v2 requires facilitation buffer (call init_v2_buffers)");
        let depression = self.depression.as_ref()
            .expect("v2 requires depression buffer (call init_v2_buffers)");

        encoder.set_compute_pipeline_state(pipeline);

        encoder.set_buffer(0, Some(&pre_fired.buffer), 0);
        encoder.set_buffer(1, Some(&self.pre_indices.buffer), 0);
        encoder.set_buffer(2, Some(&self.post_indices.buffer), 0);
        encoder.set_buffer(3, Some(&self.weights.buffer), 0);
        encoder.set_buffer(4, Some(&post_current.buffer), 0);
        encoder.set_buffer(5, Some(&neuron_type.buffer), 0);
        encoder.set_buffer(6, Some(&facilitation.buffer), 0);
        encoder.set_buffer(7, Some(&depression.buffer), 0);
        encoder.set_bytes(8, 4, &self.gain as *const f32 as *const _);
        let count = self.count as u32;
        encoder.set_bytes(9, 4, &count as *const u32 as *const _);

        let threads_per_group = pipeline.max_total_threads_per_threadgroup().min(self.count as u64);
        let thread_groups = (self.count as u64).div_ceil(threads_per_group);

        encoder.dispatch_thread_groups(
            MTLSize::new(thread_groups, 1, 1),
            MTLSize::new(threads_per_group, 1, 1),
        );
    }

    /// Initialize STP buffers to Tsodyks-Markram resting state via GPU kernel.
    ///
    /// Sets facilitation = U_base (resting release probability) and
    /// depression = 1.0 (full vesicle resources). This is the proper STP
    /// initial state, unlike init_v2_buffers which sets neutral values (1.0, 1.0).
    ///
    /// Allocates buffers if not already present, then dispatches stp_init kernel.
    pub fn init_stp(
        &mut self,
        device: &GpuDevice,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        u_base: f32,
    ) {
        let metal_device = device.metal_device();

        // Allocate buffers if not present
        if self.facilitation.is_none() {
            self.facilitation = Some(GpuBuffer::zeros(metal_device, self.count));
        }
        if self.depression.is_none() {
            self.depression = Some(GpuBuffer::zeros(metal_device, self.count));
        }

        let facilitation = self.facilitation.as_ref().unwrap();
        let depression = self.depression.as_ref().unwrap();

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&facilitation.buffer), 0);
        encoder.set_buffer(1, Some(&depression.buffer), 0);
        encoder.set_bytes(2, 4, &u_base as *const f32 as *const _);
        let count = self.count as u32;
        encoder.set_bytes(3, 4, &count as *const u32 as *const _);

        let threads = pipeline.max_total_threads_per_threadgroup().min(self.count as u64);
        let groups = (self.count as u64).div_ceil(threads);
        encoder.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(threads, 1, 1));
    }

    /// Encode STP update kernel (Tsodyks-Markram dynamics).
    ///
    /// Called after neuron tick, before trace update. Updates facilitation and
    /// depression for each synapse based on pre-synaptic spikes:
    /// - Between spikes: facilitation recovers to U_base (slow, tau_f=1500ms),
    ///   depression recovers to 1.0 (fast, tau_d=200ms)
    /// - On spike: facilitation jumps up, depression jumps down
    #[allow(clippy::too_many_arguments)]
    pub fn encode_stp_update(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        pre_fired: &GpuBuffer<u32>,
        tau_f: f32,
        tau_d: f32,
        u_base: f32,
        dt: f32,
    ) {
        let facilitation = self.facilitation.as_ref()
            .expect("STP requires facilitation buffer (call init_stp)");
        let depression = self.depression.as_ref()
            .expect("STP requires depression buffer (call init_stp)");

        encoder.set_compute_pipeline_state(pipeline);

        encoder.set_buffer(0, Some(&facilitation.buffer), 0);
        encoder.set_buffer(1, Some(&depression.buffer), 0);
        encoder.set_buffer(2, Some(&pre_fired.buffer), 0);
        encoder.set_buffer(3, Some(&self.pre_indices.buffer), 0);
        encoder.set_bytes(4, 4, &tau_f as *const f32 as *const _);
        encoder.set_bytes(5, 4, &tau_d as *const f32 as *const _);
        encoder.set_bytes(6, 4, &u_base as *const f32 as *const _);
        encoder.set_bytes(7, 4, &dt as *const f32 as *const _);
        let count = self.count as u32;
        encoder.set_bytes(8, 4, &count as *const u32 as *const _);

        let threads = pipeline.max_total_threads_per_threadgroup().min(self.count as u64);
        let groups = (self.count as u64).div_ceil(threads);
        encoder.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(threads, 1, 1));
    }

    /// Initialize delay buffers from pre/post distance using the GPU kernel.
    ///
    /// Allocates the delay buffer if not present, then dispatches
    /// compute_delay_from_distance to set per-synapse delays based on 3D distance.
    /// Requires the distance buffer to be populated (call compute_distances first).
    ///
    /// `max_delay_ms`: maximum axonal delay in milliseconds.
    /// `dt`: simulation timestep in ms.
    /// `min_delay`: minimum delay in timesteps (>= 1).
    /// `max_delay_steps`: maximum delay in timesteps.
    #[allow(clippy::too_many_arguments)]
    pub fn init_delays(
        &mut self,
        device: &GpuDevice,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        max_delay_ms: f32,
        dt: f32,
        min_delay: u32,
        max_delay_steps: u32,
    ) {
        let metal_device = device.metal_device();

        // Allocate delay buffer if not present
        if self.delay.is_none() {
            self.delay = Some(GpuBuffer::zeros(metal_device, self.count));
        }

        let delay_buf = self.delay.as_ref().unwrap();
        let distance = self.distance.as_ref()
            .expect("distance buffer required (call compute_distances first)");

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&delay_buf.buffer), 0);
        encoder.set_buffer(1, Some(&distance.buffer), 0);
        encoder.set_bytes(2, 4, &max_delay_ms as *const f32 as *const _);
        encoder.set_bytes(3, 4, &dt as *const f32 as *const _);
        encoder.set_bytes(4, 4, &min_delay as *const u32 as *const _);
        encoder.set_bytes(5, 4, &max_delay_steps as *const u32 as *const _);
        let num_synapses = self.count as u32;
        encoder.set_bytes(6, 4, &num_synapses as *const u32 as *const _);

        let threads = pipeline.max_total_threads_per_threadgroup().min(self.count as u64);
        let groups = (self.count as u64).div_ceil(threads);
        encoder.dispatch_thread_groups(
            MTLSize::new(groups, 1, 1),
            MTLSize::new(threads, 1, 1),
        );
    }

    /// Encode the full synapse_transmit_v2 kernel (inhibition + STP + delays).
    ///
    /// Reads from the spike history circular buffer using per-synapse delays
    /// instead of the current fired[] buffer. Requires:
    /// - neuron_type buffer (from pre-population)
    /// - facilitation/depression buffers (STP)
    /// - delay buffer (from init_delays)
    /// - spike_history buffer (from pre-population)
    #[allow(clippy::too_many_arguments)]
    pub fn encode_transmit_v2(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        post_current: &GpuBuffer<f32>,
        neuron_type: &GpuBuffer<u32>,
        spike_history: &GpuBuffer<u32>,
        history_length: u32,
        current_step: u32,
        pre_pop_size: u32,
    ) {
        let facilitation = self.facilitation.as_ref()
            .expect("v2 requires facilitation buffer");
        let depression = self.depression.as_ref()
            .expect("v2 requires depression buffer");
        let delay_buf = self.delay.as_ref()
            .expect("v2 with delays requires delay buffer (call init_delays)");

        encoder.set_compute_pipeline_state(pipeline);

        encoder.set_buffer(0, Some(&self.pre_indices.buffer), 0);
        encoder.set_buffer(1, Some(&self.post_indices.buffer), 0);
        encoder.set_buffer(2, Some(&self.weights.buffer), 0);
        encoder.set_buffer(3, Some(&post_current.buffer), 0);
        encoder.set_buffer(4, Some(&neuron_type.buffer), 0);
        encoder.set_buffer(5, Some(&facilitation.buffer), 0);
        encoder.set_buffer(6, Some(&depression.buffer), 0);
        encoder.set_buffer(7, Some(&spike_history.buffer), 0);
        encoder.set_buffer(8, Some(&delay_buf.buffer), 0);
        encoder.set_bytes(9, 4, &history_length as *const u32 as *const _);
        encoder.set_bytes(10, 4, &current_step as *const u32 as *const _);
        encoder.set_bytes(11, 4, &self.gain as *const f32 as *const _);
        let num_synapses = self.count as u32;
        encoder.set_bytes(12, 4, &num_synapses as *const u32 as *const _);
        encoder.set_bytes(13, 4, &pre_pop_size as *const u32 as *const _);

        let threads = pipeline.max_total_threads_per_threadgroup().min(self.count as u64);
        let groups = (self.count as u64).div_ceil(threads);
        encoder.dispatch_thread_groups(
            MTLSize::new(groups, 1, 1),
            MTLSize::new(threads, 1, 1),
        );
    }

    /// Reset STP buffers to resting state (CPU-side).
    ///
    /// Facilitation returns to u_base, depression returns to 1.0.
    pub fn reset_stp(&self, u_base: f32) {
        if let Some(ref f) = self.facilitation {
            f.fill(u_base);
        }
        if let Some(ref d) = self.depression {
            d.fill(1.0);
        }
    }

    /// Get average weight
    pub fn avg_weight(&self) -> f32 {
        let weights = self.weights.as_slice();
        weights.iter().sum::<f32>() / weights.len() as f32
    }

    /// Reset learning state
    pub fn reset_learning(&mut self) {
        self.pre_trace.fill(0.0);
        self.post_trace.fill(0.0);
        self.eligibility.fill(0.0);
    }
}

/// Build connectivity indices based on pattern
fn build_connectivity(
    connectivity: &Connectivity,
    pre_size: usize,
    post_size: usize,
) -> (Vec<u32>, Vec<u32>) {
    match connectivity {
        Connectivity::AllToAll => {
            let total = pre_size * post_size;
            let mut pre = Vec::with_capacity(total);
            let mut post = Vec::with_capacity(total);
            for i in 0..pre_size {
                for j in 0..post_size {
                    pre.push(i as u32);
                    post.push(j as u32);
                }
            }
            (pre, post)
        }

        Connectivity::OneToOne => {
            let size = pre_size.min(post_size);
            let indices: Vec<u32> = (0..size as u32).collect();
            (indices.clone(), indices)
        }

        Connectivity::Random { probability } => {
            let mut rng = rand::thread_rng();
            let total_possible = pre_size as u64 * post_size as u64;
            let expected_count = (total_possible as f64 * *probability as f64) as usize;

            // For large networks, sample directly instead of iterating all pairs.
            // Threshold: if total_possible > 100M, use sampling (O(synapses) vs O(n^2)).
            if total_possible > 100_000_000 {
                let mut pre = Vec::with_capacity(expected_count);
                let mut post = Vec::with_capacity(expected_count);
                for _ in 0..expected_count {
                    pre.push(rng.gen_range(0..pre_size as u32));
                    post.push(rng.gen_range(0..post_size as u32));
                }
                (pre, post)
            } else {
                let mut pre = Vec::with_capacity(expected_count);
                let mut post = Vec::with_capacity(expected_count);
                for i in 0..pre_size {
                    for j in 0..post_size {
                        if rng.gen::<f32>() < *probability {
                            pre.push(i as u32);
                            post.push(j as u32);
                        }
                    }
                }
                (pre, post)
            }
        }

        Connectivity::SmallWorld { k, p } => {
            // Watts-Strogatz small-world network
            let mut rng = rand::thread_rng();
            let n = pre_size.min(post_size);
            let mut pre = Vec::new();
            let mut post = Vec::new();

            // Create ring lattice
            for i in 0..n {
                for j in 1..=*k / 2 {
                    let neighbor = (i + j) % n;
                    pre.push(i as u32);
                    post.push(neighbor as u32);
                    pre.push(neighbor as u32);
                    post.push(i as u32);
                }
            }

            // Rewire with probability p
            for target in &mut post {
                if rng.gen::<f32>() < *p {
                    *target = rng.gen_range(0..n as u32);
                }
            }

            (pre, post)
        }

        Connectivity::Custom { pre_indices, post_indices } => {
            (pre_indices.clone(), post_indices.clone())
        }

        _ => {
            // Default to random for unimplemented patterns
            let mut rng = rand::thread_rng();
            let mut pre = Vec::new();
            let mut post = Vec::new();
            for i in 0..pre_size {
                for j in 0..post_size {
                    if rng.gen::<f32>() < 0.1 {
                        pre.push(i as u32);
                        post.push(j as u32);
                    }
                }
            }
            (pre, post)
        }
    }
}

// ─────────────────────────────────────────────────────────────
// GPU dispatch helpers
// ─────────────────────────────────────────────────────────────

/// Dispatch a 1D compute kernel with appropriate threadgroup sizing.
/// Assumes the pipeline and buffers are already set on the encoder.
pub fn dispatch_1d(
    encoder: &ComputeCommandEncoderRef,
    pipeline: &ComputePipelineState,
    count: usize,
) {
    let threads_per_group = pipeline.max_total_threads_per_threadgroup().min(count as u64);
    let thread_groups = (count as u64).div_ceil(threads_per_group);
    encoder.dispatch_thread_groups(
        MTLSize::new(thread_groups, 1, 1),
        MTLSize::new(threads_per_group, 1, 1),
    );
}

/// Encode a fill_f32 dispatch into an existing command encoder.
pub fn encode_fill_f32(
    encoder: &ComputeCommandEncoderRef,
    pipeline: &ComputePipelineState,
    buf: &GpuBuffer<f32>,
    value: f32,
    count: usize,
) {
    encoder.set_compute_pipeline_state(pipeline);
    encoder.set_buffer(0, Some(&buf.buffer), 0);
    encoder.set_bytes(1, 4, &value as *const f32 as *const _);
    let n = count as u32;
    encoder.set_bytes(2, 4, &n as *const u32 as *const _);
    dispatch_1d(encoder, pipeline, count);
}

/// Encode a fill_u32 dispatch into an existing command encoder.
pub fn encode_fill_u32(
    encoder: &ComputeCommandEncoderRef,
    pipeline: &ComputePipelineState,
    buf: &GpuBuffer<u32>,
    value: u32,
    count: usize,
) {
    encoder.set_compute_pipeline_state(pipeline);
    encoder.set_buffer(0, Some(&buf.buffer), 0);
    encoder.set_bytes(1, 4, &value as *const u32 as *const _);
    let n = count as u32;
    encoder.set_bytes(2, 4, &n as *const u32 as *const _);
    dispatch_1d(encoder, pipeline, count);
}
