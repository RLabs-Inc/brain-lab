//! GPU-accelerated neural network

use brain_core::{NetworkConfig, LearningRuleType, Neurochemistry, ChemicalProfile, NeurogenesisParams, PlasticityParams, BrainV2Config, TdState, Result, BrainError};
use crate::{GpuDevice, GpuBuffer, GpuPopulation, GpuSynapseGroup, GpuGapJunctionGroup, KernelRegistry, StructuralPlasticity};
use crate::neurogenesis::{NeurogenesisManager, NeurogenesisResult};
use spark_signals::{signal, Signal};

/// Result of a multi-wave cascade
#[derive(Debug, Clone)]
pub struct CascadeResult {
    /// Total spikes across all waves
    pub total_spikes: u64,
    /// Number of waves executed
    pub waves: usize,
    /// Overall firing rate (spikes / neurons / waves)
    pub firing_rate: f32,
}

/// Current injection specification
pub struct Injection {
    /// Population index to inject into
    pub pop_idx: usize,
    /// Neuron indices within the population
    pub neuron_indices: Vec<u32>,
    /// Current values for each neuron
    pub currents: Vec<f32>,
}

/// A complete neural network on the GPU
pub struct GpuNetwork {
    pub name: String,
    pub populations: Vec<GpuPopulation>,
    pub synapses: Vec<GpuSynapseGroup>,

    // Connectivity map: synapse_index -> (pre_pop_index, post_pop_index)
    connections: Vec<(usize, usize)>,

    // Learning configuration
    pub learning_rule: LearningRuleType,
    pub learning_rate: f32,
    pub learning_enabled: bool,

    // Global reward signal
    pub reward: Signal<f32>,
    reward_decay: f32,

    // TD prediction error state
    pub td_state: Option<TdState>,

    // Chemical modulation multipliers (parameterized kernel)
    pub ne_multiplier: f32,
    pub serotonin_multiplier: f32,

    // Brain v2 mode
    pub v2_enabled: bool,

    // STP (Short-Term Plasticity) state
    pub stp_enabled: bool,
    pub tau_f: f32,
    pub tau_d: f32,
    pub u_base: f32,

    // Synaptic delays state
    pub delays_enabled: bool,
    pub history_length: u32,
    pub max_delay_ms: f32,

    // Gap junctions (electrical synapses)
    pub gap_junctions: Vec<GpuGapJunctionGroup>,
    /// Population index that each gap junction group operates on
    gap_junction_pops: Vec<usize>,
    pub gap_junctions_enabled: bool,
    /// gLTP rate for gap junction plasticity
    pub gj_ltp_rate: f32,
    /// gLTD rate for gap junction plasticity
    pub gj_ltd_rate: f32,
    /// Burst threshold for gap junction depression
    pub gj_burst_threshold: f32,

    // Oscillation state
    pub oscillations_enabled: bool,
    pub theta_freq: f32,
    pub gamma_freq: f32,
    pub theta_amp: f32,
    pub gamma_amp: f32,
    pub theta_duty: f32,
    pub gamma_duty: f32,

    // Simulation state
    pub timestep: u64,
    pub dt: f32,
}

impl GpuNetwork {
    /// Create a network from configuration
    pub fn from_config(
        device: &GpuDevice,
        config: &NetworkConfig,
    ) -> Result<Self> {
        config.validate().map_err(BrainError::InvalidConfig)?;

        // Create populations
        let mut populations = Vec::new();
        for pop_config in &config.populations {
            populations.push(GpuPopulation::new(device, pop_config));
        }

        // Create synapse groups
        let mut synapses = Vec::new();
        let mut connections = Vec::new();

        for syn_config in &config.synapses {
            let pre_idx = config
                .population_index(&syn_config.pre_population)
                .ok_or_else(|| {
                    BrainError::PopulationNotFound(syn_config.pre_population.clone())
                })?;
            let post_idx = config
                .population_index(&syn_config.post_population)
                .ok_or_else(|| {
                    BrainError::PopulationNotFound(syn_config.post_population.clone())
                })?;

            let mut synapse = GpuSynapseGroup::new(
                device,
                syn_config,
                &populations[pre_idx],
                &populations[post_idx],
            );
            synapse.configure_reward_stdp(&config.learning);
            synapses.push(synapse);
            connections.push((pre_idx, post_idx));
        }

        Ok(Self {
            name: config.name.clone(),
            populations,
            synapses,
            connections,
            learning_rule: config.learning.rule,
            learning_rate: config.learning.learning_rate,
            learning_enabled: config.learning.enabled,
            reward: signal(0.0f32),
            reward_decay: config.learning.reward_stdp.reward_decay,
            td_state: None,
            ne_multiplier: 2.0,
            serotonin_multiplier: 0.7,
            v2_enabled: false,
            stp_enabled: false,
            tau_f: 1500.0,
            tau_d: 200.0,
            u_base: 0.2,
            delays_enabled: false,
            history_length: 0,
            max_delay_ms: 0.0,
            gap_junctions: Vec::new(),
            gap_junction_pops: Vec::new(),
            gap_junctions_enabled: false,
            gj_ltp_rate: 0.001,
            gj_ltd_rate: 0.005,
            gj_burst_threshold: 0.5,
            oscillations_enabled: false,
            theta_freq: 7.0,
            gamma_freq: 40.0,
            theta_amp: 5.0,
            gamma_amp: 2.0,
            theta_duty: 0.15,
            gamma_duty: 0.2,
            timestep: 0,
            dt: config.dt,
        })
    }

    /// Create a network from configuration using GPU-accelerated construction.
    ///
    /// All connectivity, weights, and traces are generated on GPU via Metal kernels.
    /// No CPU Vec allocation for synapse data. This is the fast path for large networks.
    pub fn from_config_gpu(
        device: &GpuDevice,
        kernels: &KernelRegistry,
        config: &NetworkConfig,
        seed: u32,
    ) -> Result<Self> {
        config.validate().map_err(BrainError::InvalidConfig)?;

        // Create populations (small — always fast)
        // If capacity is set, use neurogenesis-aware constructor
        let mut populations = Vec::new();
        for pop_config in &config.populations {
            if let Some(capacity) = pop_config.capacity {
                populations.push(GpuPopulation::new_with_neurogenesis(
                    device, pop_config, capacity,
                ));
            } else {
                populations.push(GpuPopulation::new(device, pop_config));
            }
        }

        // Create synapse groups via GPU
        let mut synapses = Vec::new();
        let mut connections = Vec::new();

        for (syn_idx, syn_config) in config.synapses.iter().enumerate() {
            let pre_idx = config
                .population_index(&syn_config.pre_population)
                .ok_or_else(|| {
                    BrainError::PopulationNotFound(syn_config.pre_population.clone())
                })?;
            let post_idx = config
                .population_index(&syn_config.post_population)
                .ok_or_else(|| {
                    BrainError::PopulationNotFound(syn_config.post_population.clone())
                })?;

            // Different seed per synapse group for independent randomness
            let group_seed = seed.wrapping_add((syn_idx as u32).wrapping_mul(0x9E3779B9));

            let mut synapse = GpuSynapseGroup::new_gpu(
                device,
                kernels,
                syn_config,
                &populations[pre_idx],
                &populations[post_idx],
                group_seed,
            )?;
            synapse.configure_reward_stdp(&config.learning);
            synapses.push(synapse);
            connections.push((pre_idx, post_idx));
        }

        Ok(Self {
            name: config.name.clone(),
            populations,
            synapses,
            connections,
            learning_rule: config.learning.rule,
            learning_rate: config.learning.learning_rate,
            learning_enabled: config.learning.enabled,
            reward: signal(0.0f32),
            reward_decay: config.learning.reward_stdp.reward_decay,
            td_state: None,
            ne_multiplier: 2.0,
            serotonin_multiplier: 0.7,
            v2_enabled: false,
            stp_enabled: false,
            tau_f: 1500.0,
            tau_d: 200.0,
            u_base: 0.2,
            delays_enabled: false,
            history_length: 0,
            max_delay_ms: 0.0,
            gap_junctions: Vec::new(),
            gap_junction_pops: Vec::new(),
            gap_junctions_enabled: false,
            gj_ltp_rate: 0.001,
            gj_ltd_rate: 0.005,
            gj_burst_threshold: 0.5,
            oscillations_enabled: false,
            theta_freq: 7.0,
            gamma_freq: 40.0,
            theta_amp: 5.0,
            gamma_amp: 2.0,
            theta_duty: 0.15,
            gamma_duty: 0.2,
            timestep: 0,
            dt: config.dt,
        })
    }

    /// Reset network state using GPU fill kernels (no CPU allocation).
    pub fn reset_gpu(&mut self, device: &GpuDevice, kernels: &KernelRegistry) -> Result<()> {
        let fill_f32 = kernels.get("fill_f32")?;
        let fill_u32 = kernels.get("fill_u32")?;

        let command_buffer = device.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        for pop in &self.populations {
            crate::synapse::encode_fill_f32(encoder, fill_f32, &pop.v, -65.0, pop.count);
            crate::synapse::encode_fill_f32(encoder, fill_f32, &pop.i_ext, 0.0, pop.count);
            crate::synapse::encode_fill_u32(encoder, fill_u32, &pop.fired, 0, pop.count);
            if let Some(ref u) = pop.u {
                // u reset = b * v_init
                let b_val = match &pop.params {
                    crate::population::PopulationParams::Izhikevich { b, .. } => b.get(0),
                    _ => 0.2,
                };
                crate::synapse::encode_fill_f32(encoder, fill_f32, u, -65.0 * b_val, pop.count);
            }
            if let Some(ref history) = pop.spike_history {
                let total = pop.count * pop.history_length as usize;
                crate::synapse::encode_fill_u32(encoder, fill_u32, history, 0, total);
            }
        }

        for syn in &self.synapses {
            crate::synapse::encode_fill_f32(encoder, fill_f32, &syn.pre_trace, 0.0, syn.pre_pop_size);
            crate::synapse::encode_fill_f32(encoder, fill_f32, &syn.post_trace, 0.0, syn.post_pop_size);
            // Don't zero eligibility — let it decay naturally (matches CPU reset)
        }

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        self.timestep = 0;
        if let Some(ref mut td) = self.td_state {
            td.expected_reward = 0.0;
        }

        Ok(())
    }

    /// Send reward signal
    pub fn send_reward(&self, amount: f32) {
        let current = self.reward.get();
        self.reward.set(current + amount);
    }

    /// Get current reward level
    pub fn get_reward(&self) -> f32 {
        self.reward.get()
    }

    /// Perform one simulation step with CORRECT cascade order:
    /// reset_currents → transmit → tick → count → traces → eligibility
    pub fn step(&mut self, device: &GpuDevice, kernels: &KernelRegistry) -> Result<()> {
        self.step_internal(device, kernels, true)
    }

    /// Internal step with optional reset (for inject_and_cascade first wave)
    fn step_internal(
        &mut self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        do_reset: bool,
    ) -> Result<()> {
        let command_buffer = device.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        // Get kernels
        let neuron_kernel = match self.populations.first() {
            Some(pop) => kernels.get(pop.model.kernel_name())?,
            None => return Ok(()),
        };
        let transmit_kernel = kernels.get("synapse_transmit")?;
        let reset_kernel = kernels.get("reset_current")?;
        let trace_kernel = kernels.get("update_traces")?;
        let stdp_kernel = kernels.get("stdp_update")?;
        let reward_kernel = kernels.get("apply_reward")?;

        // PHASE 1: Reset currents (BEFORE transmit — Session 35 lesson)
        // Skipped on first wave of inject_and_cascade to preserve injected current
        if do_reset {
            for population in &self.populations {
                population.encode_reset_current(encoder, reset_kernel);
            }
        }

        // PHASE 1.5: Gap junction transmission (bidirectional electrical coupling)
        if self.gap_junctions_enabled {
            let gj_kernel = kernels.get("gap_junction_transmit")?;
            for (gj_idx, gj_group) in self.gap_junctions.iter().enumerate() {
                let pop_idx = self.gap_junction_pops[gj_idx];
                let pop = &self.populations[pop_idx];
                gj_group.encode_transmit(encoder, gj_kernel, &pop.v, &pop.i_ext);
            }
        }

        // PHASE 2: Transmit spikes
        if self.v2_enabled && self.delays_enabled {
            // Full v2: inhibition + STP + delays (reads from spike_history)
            let v2_kernel = kernels.get("synapse_transmit_v2")?;
            for (syn_idx, &(pre_idx, post_idx)) in self.connections.iter().enumerate() {
                let synapse = &self.synapses[syn_idx];
                let pre_pop = &self.populations[pre_idx];
                let post_pop = &self.populations[post_idx];

                let neuron_type = pre_pop.neuron_type.as_ref()
                    .expect("v2 mode requires neuron types (call enable_v2)");
                let spike_history = pre_pop.spike_history.as_ref()
                    .expect("delays require spike history (call enable_delays)");

                synapse.encode_transmit_v2(
                    encoder,
                    v2_kernel,
                    &post_pop.i_ext,
                    neuron_type,
                    spike_history,
                    self.history_length,
                    self.timestep as u32,
                    pre_pop.count as u32,
                );
            }
        } else if self.v2_enabled {
            // v2 without delays: inhibition + STP (reads from fired[])
            let v2_kernel = kernels.get("synapse_transmit_v2_no_delay")?;
            for (syn_idx, &(pre_idx, post_idx)) in self.connections.iter().enumerate() {
                let synapse = &self.synapses[syn_idx];
                let pre_pop = &self.populations[pre_idx];
                let post_pop = &self.populations[post_idx];

                let neuron_type = pre_pop.neuron_type.as_ref()
                    .expect("v2 mode requires neuron types (call enable_v2)");

                synapse.encode_transmit_v2_no_delay(
                    encoder,
                    v2_kernel,
                    &pre_pop.fired,
                    &post_pop.i_ext,
                    neuron_type,
                );
            }
        } else {
            for (syn_idx, &(pre_idx, post_idx)) in self.connections.iter().enumerate() {
                let synapse = &self.synapses[syn_idx];
                let pre_pop = &self.populations[pre_idx];
                let post_pop = &self.populations[post_idx];

                synapse.encode_transmit(
                    encoder,
                    transmit_kernel,
                    &pre_pop.fired,
                    &post_pop.i_ext,
                );
            }
        }

        // PHASE 3: Integrate neurons
        if self.oscillations_enabled {
            let v2_tick_kernel = kernels.get("izhikevich_tick_v2")?;
            for population in &self.populations {
                population.encode_tick_v2(
                    encoder,
                    v2_tick_kernel,
                    self.dt,
                    self.timestep as u32,
                    self.theta_freq,
                    self.gamma_freq,
                    self.theta_amp,
                    self.gamma_amp,
                    self.theta_duty,
                    self.gamma_duty,
                );
            }
        } else {
            for population in &self.populations {
                population.encode_tick(encoder, neuron_kernel, self.dt);
            }
        }

        // PHASE 3.5: Update spike history (for delayed transmission)
        if self.delays_enabled {
            let history_kernel = kernels.get("update_spike_history")?;
            for population in &self.populations {
                population.encode_update_spike_history(
                    encoder,
                    history_kernel,
                    self.timestep as u32,
                );
            }
        }

        // PHASE 3.6: STP update (Tsodyks-Markram facilitation/depression recovery)
        if self.stp_enabled {
            let stp_kernel = kernels.get("stp_update")?;
            for (syn_idx, &(pre_idx, _post_idx)) in self.connections.iter().enumerate() {
                let synapse = &self.synapses[syn_idx];
                let pre_pop = &self.populations[pre_idx];

                synapse.encode_stp_update(
                    encoder,
                    stp_kernel,
                    &pre_pop.fired,
                    self.tau_f,
                    self.tau_d,
                    self.u_base,
                    self.dt,
                );
            }
        }

        // PHASE 4: Update STDP traces
        if self.learning_enabled {
            for (syn_idx, &(pre_idx, post_idx)) in self.connections.iter().enumerate() {
                let synapse = &self.synapses[syn_idx];
                let pre_pop = &self.populations[pre_idx];
                let post_pop = &self.populations[post_idx];

                synapse.encode_update_traces(
                    encoder,
                    trace_kernel,
                    &pre_pop.fired,
                    &post_pop.fired,
                );
            }
        }

        // PHASE 5: Apply learning (eligibility + reward)
        if self.learning_enabled {
            let reward_val = self.reward.get();

            match self.learning_rule {
                LearningRuleType::STDP => {
                    for (syn_idx, &(pre_idx, post_idx)) in self.connections.iter().enumerate() {
                        let synapse = &self.synapses[syn_idx];
                        let pre_pop = &self.populations[pre_idx];
                        let post_pop = &self.populations[post_idx];

                        synapse.encode_stdp(
                            encoder,
                            stdp_kernel,
                            &pre_pop.fired,
                            &post_pop.fired,
                        );
                    }
                }
                LearningRuleType::RewardSTDP => {
                    let eligibility_kernel = kernels.get("update_eligibility")?;
                    let mask_kernel = kernels.get("zero_pruned_weights_init")?;
                    for (syn_idx, &(pre_idx, post_idx)) in self.connections.iter().enumerate() {
                        let synapse = &self.synapses[syn_idx];
                        let pre_pop = &self.populations[pre_idx];
                        let post_pop = &self.populations[post_idx];

                        synapse.encode_update_eligibility(
                            encoder,
                            eligibility_kernel,
                            mask_kernel,
                            &pre_pop.fired,
                            &post_pop.fired,
                        );

                        if reward_val.abs() > 0.001 {
                            synapse.encode_apply_reward(
                                encoder,
                                reward_kernel,
                                reward_val,
                                self.learning_rate,
                            );
                            if synapse.w_min > 0.0 || synapse.w_max < 0.0 {
                                synapse.encode_zero_pruned_weights(encoder, mask_kernel);
                            }
                        }
                    }

                    // Decay reward
                    self.reward.set(reward_val * self.reward_decay);
                }
                _ => {}
            }
        }

        // Execute GPU work
        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        // PHASE 6: Update reactive signals
        for population in &mut self.populations {
            population.update_spike_signal();
        }

        self.timestep += 1;
        Ok(())
    }

    /// Multi-wave cascade until quiescence or max_waves reached.
    ///
    /// Each wave: reset_currents → transmit → tick → count → traces → eligibility
    /// Stops when no spikes occur or max_waves is reached.
    pub fn cascade(
        &mut self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        max_waves: usize,
    ) -> Result<CascadeResult> {
        self.cascade_internal(device, kernels, max_waves, true, 1)
    }

    /// Internal cascade with control over first-wave reset and minimum wave count.
    ///
    /// `min_waves`: minimum waves before quiescence check applies. The Izhikevich
    /// model uses a 2-step firing mechanism (step N integrates past threshold,
    /// step N+1 detects v>=30 and fires), so inject_and_cascade needs min_waves=2
    /// to ensure the injection wave's threshold crossings are detected.
    fn cascade_internal(
        &mut self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        max_waves: usize,
        reset_first_wave: bool,
        min_waves: usize,
    ) -> Result<CascadeResult> {
        let mut total_spikes: u64 = 0;
        let mut waves = 0;
        let total_neurons = self.total_neurons();

        for wave in 0..max_waves {
            let do_reset = if wave == 0 { reset_first_wave } else { true };
            self.step_internal(device, kernels, do_reset)?;
            waves += 1;

            let wave_spikes = self.total_spikes() as u64;
            total_spikes += wave_spikes;

            // Quiescence: no spikes this wave (only after min_waves)
            if wave_spikes == 0 && waves >= min_waves {
                break;
            }
        }

        let firing_rate = if total_neurons > 0 && waves > 0 {
            total_spikes as f32 / total_neurons as f32 / waves as f32
        } else {
            0.0
        };

        Ok(CascadeResult {
            total_spikes,
            waves,
            firing_rate,
        })
    }

    /// Inject currents then cascade until quiescence.
    ///
    /// The first wave skips the current reset so injected values survive
    /// to be integrated by the neuron tick kernel.
    pub fn inject_and_cascade(
        &mut self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        inputs: &[Injection],
        max_waves: usize,
    ) -> Result<CascadeResult> {
        // Inject currents into specified populations (CPU-side write to shared memory)
        for injection in inputs {
            if injection.pop_idx >= self.populations.len() {
                return Err(BrainError::InvalidConfig(format!(
                    "Population index {} out of range",
                    injection.pop_idx
                )));
            }
            let pop = &self.populations[injection.pop_idx];
            let indices: Vec<usize> = injection.neuron_indices.iter().map(|&i| i as usize).collect();
            pop.inject_sparse_current(&indices, &injection.currents);
        }

        // Cascade with skip-reset on first wave (preserves injected current).
        // min_waves=2 because Izhikevich needs 2 steps: wave 0 integrates past
        // threshold, wave 1 detects v>=30 and fires.
        self.cascade_internal(device, kernels, max_waves, false, 2)
    }

    /// Total neuron count
    pub fn total_neurons(&self) -> usize {
        self.populations.iter().map(|p| p.count).sum()
    }

    /// Total synapse count
    pub fn total_synapses(&self) -> usize {
        self.synapses.iter().map(|s| s.count).sum()
    }

    /// Total spikes this timestep
    pub fn total_spikes(&self) -> u32 {
        self.populations.iter().map(|p| p.get_spike_count()).sum()
    }

    /// Run structural plasticity on a synapse group: prune → density check → grow.
    #[allow(clippy::too_many_arguments)]
    ///
    /// The synapse group at `group_idx` must have been created with `with_plasticity()`.
    /// Pre and post populations are looked up from the network's connectivity map.
    ///
    /// Returns (pruned_count, grown_count, final_density).
    pub fn structural_update(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        group_idx: usize,
        params: &PlasticityParams,
        plasticity: &StructuralPlasticity,
        seed: u32,
    ) -> Result<(u32, u32, f32)> {
        if group_idx >= self.synapses.len() {
            return Err(BrainError::InvalidConfig(format!(
                "Synapse group index {} out of range (have {})",
                group_idx,
                self.synapses.len()
            )));
        }

        let (pre_idx, post_idx) = self.connections[group_idx];
        let group = &self.synapses[group_idx];
        let pre_pop = &self.populations[pre_idx];
        let post_pop = &self.populations[post_idx];

        plasticity.structural_update(
            device, kernels, group, pre_pop, post_pop, params, seed,
        )
    }

    /// Run neurogenesis on a population: birth, death, disconnect, wire.
    ///
    /// The population at `pop_idx` must have been created with `new_with_neurogenesis()`.
    /// Synapse groups connected to this population are used for death pressure computation
    /// and disconnect/wire operations.
    ///
    /// `traces` is the per-neuron activity buffer (capacity-sized).
    /// `group_idx` identifies which synapse group to operate on.
    #[allow(clippy::too_many_arguments)]
    pub fn neurogenesis_update(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        pop_idx: usize,
        group_idx: usize,
        params: &NeurogenesisParams,
        manager: &mut NeurogenesisManager,
        traces: &GpuBuffer<f32>,
        alive_count: usize,
        seed: u32,
    ) -> Result<NeurogenesisResult> {
        if pop_idx >= self.populations.len() {
            return Err(BrainError::InvalidConfig(format!(
                "Population index {} out of range (have {})",
                pop_idx,
                self.populations.len()
            )));
        }
        if group_idx >= self.synapses.len() {
            return Err(BrainError::InvalidConfig(format!(
                "Synapse group index {} out of range (have {})",
                group_idx,
                self.synapses.len()
            )));
        }

        let pop = &self.populations[pop_idx];
        let group = &self.synapses[group_idx];

        let kernel_params = crate::neurogenesis::KernelParams::default();
        manager.neurogenesis_update(device, kernels, pop, group, traces, params, alive_count, seed, &kernel_params)
    }

    /// Apply multi-chemical reward to a specific synapse group.
    ///
    /// Dispatches the apply_multi_chemical_reward kernel which modulates weights
    /// via eligibility traces using the parameterized formula:
    /// modulation = ach * da * (1 + ne * ne_multiplier) * (1 - serotonin * serotonin_multiplier)
    pub fn apply_chemical_reward(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        group_idx: usize,
        chemicals: &Neurochemistry,
    ) -> Result<()> {
        if group_idx >= self.synapses.len() {
            return Err(BrainError::InvalidConfig(format!(
                "Synapse group index {} out of range (have {})",
                group_idx,
                self.synapses.len()
            )));
        }

        let synapse = &self.synapses[group_idx];
        if self.learning_rule.uses_reward() && !self.learning_enabled {
            return Ok(());
        }
        let pipeline = kernels.get("apply_multi_chemical_reward")?;
        let command_buffer = device.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        // A structural update may have removed an eligible connection since
        // the last spike. Drop that credit before applying a delayed reward.
        let mask = if self.learning_rule.uses_reward() && synapse.active.is_some() {
            Some(kernels.get("zero_pruned_weights_init")?)
        } else {
            None
        };
        if let Some(mask) = mask {
            synapse.encode_zero_pruned(encoder, mask, &synapse.eligibility);
        }
        synapse.encode_apply_chemical_reward(
            encoder, pipeline, chemicals,
            self.ne_multiplier, self.serotonin_multiplier,
        );
        // A custom nonzero weight floor can otherwise revive a pruned slot
        // even when the reward kernel reads zero eligibility.
        if let Some(mask) = mask {
            if synapse.w_min > 0.0 || synapse.w_max < 0.0 {
                synapse.encode_zero_pruned_weights(encoder, mask);
            }
        }

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        Ok(())
    }

    /// Apply multi-chemical reward to ALL synapse groups with per-group profiles.
    ///
    /// Each group's profile scales the global chemical signal before applying.
    /// Critical lesson (Session 36): ALL groups must receive chemicals — training
    /// only recurrent groups is insufficient for learning.
    pub fn apply_all_chemical_reward(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        chemicals: &Neurochemistry,
        profiles: &[ChemicalProfile],
    ) -> Result<()> {
        if profiles.is_empty() && !self.synapses.is_empty() {
            return Err(BrainError::InvalidConfig(
                "Chemical reward needs at least one synapse profile".into(),
            ));
        }
        for group_idx in 0..self.synapses.len() {
            // Use group's profile, cycling if more groups than profiles
            let profile = profiles[group_idx % profiles.len()];
            let scaled = profile.apply(chemicals);
            self.apply_chemical_reward(device, kernels, group_idx, &scaled)?;
        }

        Ok(())
    }

    /// Enable Brain v2 mode with inhibitory neuron types.
    ///
    /// Initializes:
    /// 1. Neuron type buffers on all populations (top 20% = inhibitory by default)
    /// 2. Fast-spiking Izhikevich params for inhibitory neurons (a=0.1, b=0.2, c=-65, d=2)
    /// 3. Neutral STP buffers on all synapse groups (facilitation=1.0, depression=1.0)
    ///
    /// `excitatory_ratio`: fraction of neurons that are excitatory (default 0.8 = 80%).
    pub fn enable_v2(
        &mut self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        excitatory_ratio: f32,
    ) -> Result<()> {
        let metal_device = device.metal_device();
        let pipeline = kernels.get("init_neuron_types")?;

        // Allocate neuron_type buffers and dispatch init kernel for each population
        for pop in &mut self.populations {
            pop.neuron_type = Some(GpuBuffer::zeros(metal_device, pop.count));
        }

        let command_buffer = device.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        for pop in &self.populations {
            let inhibitory_start = (pop.count as f32 * excitatory_ratio) as u32;
            pop.encode_init_neuron_types(encoder, pipeline, inhibitory_start);
        }

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        // Set fast-spiking params for inhibitory neurons (CPU-side)
        for pop in &self.populations {
            let inhibitory_start = (pop.count as f32 * excitatory_ratio) as usize;
            pop.set_fast_spiking_params(inhibitory_start);
        }

        // Initialize neutral STP buffers on all synapse groups
        for syn in &mut self.synapses {
            syn.init_v2_buffers(metal_device);
        }

        self.v2_enabled = true;
        Ok(())
    }

    /// Enable Short-Term Plasticity (Tsodyks-Markram dynamics).
    ///
    /// Initializes facilitation and depression buffers on all synapse groups
    /// to their proper resting state via the stp_init GPU kernel:
    /// - facilitation = U_base (resting release probability, default 0.2)
    /// - depression = 1.0 (full vesicle resources)
    ///
    /// Requires v2 mode to be enabled first (for neuron types and v2 transmit).
    /// STP update runs after tick in each cascade wave, modifying effective
    /// synaptic weights: w_eff = w_base * facilitation * depression.
    pub fn enable_stp(
        &mut self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        tau_f: f32,
        tau_d: f32,
        u_base: f32,
    ) -> Result<()> {
        let pipeline = kernels.get("stp_init")?;

        let command_buffer = device.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        for syn in &mut self.synapses {
            syn.init_stp(device, encoder, pipeline, u_base);
        }

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        self.stp_enabled = true;
        self.tau_f = tau_f;
        self.tau_d = tau_d;
        self.u_base = u_base;
        Ok(())
    }

    /// Enable synaptic delays with distance-based delay computation.
    ///
    /// Initializes spike history circular buffers on all populations and
    /// computes per-synapse delays from 3D distances. Requires:
    /// - v2 mode enabled (for neuron types and STP)
    /// - Distance buffers populated on synapse groups (via with_plasticity + compute_distances)
    ///
    /// `max_delay_ms`: maximum axonal delay in milliseconds (e.g., 10.0).
    /// `history_length`: circular buffer size in timesteps (must be > max_delay_steps).
    pub fn enable_delays(
        &mut self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        max_delay_ms: f32,
        history_length: u32,
    ) -> Result<()> {
        let init_history_pipeline = kernels.get("init_spike_history")?;
        let delay_pipeline = kernels.get("compute_delay_from_distance")?;

        let max_delay_steps = (max_delay_ms / self.dt).round() as u32;
        assert!(
            history_length > max_delay_steps,
            "history_length ({history_length}) must be > max_delay_steps ({max_delay_steps})"
        );

        // Initialize spike history on all populations
        let command_buffer = device.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        for pop in &mut self.populations {
            pop.init_spike_history(device, encoder, init_history_pipeline, history_length);
        }

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        // Compute delays from distance for synapse groups that have distance buffers;
        // for groups without distance data, use uniform minimum delay (1 timestep).
        let metal_device = device.metal_device();
        let command_buffer = device.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        for syn in &mut self.synapses {
            if syn.distance.is_some() {
                syn.init_delays(
                    device, encoder, delay_pipeline,
                    max_delay_ms, self.dt,
                    1, // min_delay: always at least 1 timestep
                    max_delay_steps,
                );
            } else if syn.delay.is_none() {
                // No distance data — use uniform delay of 1 timestep
                syn.delay = Some(GpuBuffer::filled(metal_device, syn.count, 1u32));
            }
        }

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        self.delays_enabled = true;
        self.history_length = history_length;
        self.max_delay_ms = max_delay_ms;
        Ok(())
    }

    /// Add a gap junction group to the network.
    ///
    /// `pop_idx` identifies which population the neurons belong to.
    /// The group's neuron_a and neuron_b indices refer to neurons within
    /// that population's voltage and current buffers.
    pub fn add_gap_junction_group(
        &mut self,
        group: GpuGapJunctionGroup,
        pop_idx: usize,
    ) -> Result<()> {
        if pop_idx >= self.populations.len() {
            return Err(BrainError::InvalidConfig(format!(
                "Population index {} out of range (have {})",
                pop_idx,
                self.populations.len()
            )));
        }
        self.gap_junctions.push(group);
        self.gap_junction_pops.push(pop_idx);
        Ok(())
    }

    /// Enable gap junction transmission and plasticity.
    ///
    /// Gap junctions must be added via `add_gap_junction_group` first.
    /// Optionally initializes conductance via the GPU kernel.
    pub fn enable_gap_junctions(
        &mut self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        ltp_rate: f32,
        ltd_rate: f32,
        burst_threshold: f32,
    ) -> Result<()> {
        let pipeline = kernels.get("gap_junction_init")?;

        let command_buffer = device.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        for gj in &self.gap_junctions {
            // Re-initialize conductance to the midpoint of [g_min, g_max]
            let initial_g = (gj.g_min + gj.g_max) / 2.0;
            gj.encode_init(encoder, pipeline, initial_g);
        }

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        self.gap_junctions_enabled = true;
        self.gj_ltp_rate = ltp_rate;
        self.gj_ltd_rate = ltd_rate;
        self.gj_burst_threshold = burst_threshold;
        Ok(())
    }

    /// Enable theta/gamma oscillatory dynamics.
    ///
    /// Switches neuron integration from izhikevich_tick to izhikevich_tick_v2
    /// which adds burst-like oscillatory currents (NOT sinusoidal):
    /// - Theta (~7 Hz): slow envelope with sharp ON pulses (duty cycle ~15%)
    /// - Gamma (~40 Hz): fast temporal structure nested within theta bursts
    ///
    /// Only affects Izhikevich populations. LIF populations will panic
    /// if oscillations are enabled (use with Izhikevich only).
    pub fn enable_oscillations(
        &mut self,
        theta_freq: f32,
        gamma_freq: f32,
        theta_amp: f32,
        gamma_amp: f32,
        theta_duty: f32,
        gamma_duty: f32,
    ) {
        self.oscillations_enabled = true;
        self.theta_freq = theta_freq;
        self.gamma_freq = gamma_freq;
        self.theta_amp = theta_amp;
        self.gamma_amp = gamma_amp;
        self.theta_duty = theta_duty;
        self.gamma_duty = gamma_duty;
    }

    /// Compute the current theta phase (0.0 to 1.0) based on timestep.
    ///
    /// Phase < theta_duty → ON (burst), >= theta_duty → OFF.
    pub fn theta_phase(&self) -> f32 {
        let time_ms = self.timestep as f32 * self.dt;
        let theta_period = 1000.0 / self.theta_freq;
        (time_ms % theta_period) / theta_period
    }

    /// Compute the current gamma phase (0.0 to 1.0) based on timestep.
    ///
    /// Phase < gamma_duty → ON (burst), >= gamma_duty → OFF.
    pub fn gamma_phase(&self) -> f32 {
        let time_ms = self.timestep as f32 * self.dt;
        let gamma_period = 1000.0 / self.gamma_freq;
        (time_ms % gamma_period) / gamma_period
    }

    /// Returns true if theta oscillation is in its ON (burst) phase.
    pub fn theta_is_on(&self) -> bool {
        self.theta_phase() < self.theta_duty
    }

    /// Returns true if gamma oscillation is in its ON (burst) phase.
    pub fn gamma_is_on(&self) -> bool {
        self.gamma_phase() < self.gamma_duty
    }

    /// Apply gap junction plasticity on all gap junction groups.
    ///
    /// Uses the activity trace from the first synapse group connected to
    /// the population, or falls back to the pre_trace of the first synapse.
    pub fn apply_gap_junction_plasticity(
        &self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
    ) -> Result<()> {
        if !self.gap_junctions_enabled || self.gap_junctions.is_empty() {
            return Ok(());
        }

        let pipeline = kernels.get("gap_junction_plasticity")?;

        let command_buffer = device.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        for (gj_idx, gj_group) in self.gap_junctions.iter().enumerate() {
            let pop_idx = self.gap_junction_pops[gj_idx];
            let pop = &self.populations[pop_idx];

            // Find a trace buffer for this population's neurons.
            // Use the pre_trace from the first synapse group whose pre-population matches.
            let trace = self.synapses.iter()
                .zip(self.connections.iter())
                .find(|(_, &(pre_idx, _))| pre_idx == pop_idx)
                .map(|(syn, _)| &syn.pre_trace);

            if let Some(trace) = trace {
                gj_group.encode_plasticity(
                    encoder,
                    pipeline,
                    &pop.fired,
                    trace,
                    self.gj_ltp_rate,
                    self.gj_ltd_rate,
                    self.gj_burst_threshold,
                );
            }
        }

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        Ok(())
    }

    /// Enable TD prediction error with the given learning rate.
    pub fn enable_td(&mut self, alpha: f32) {
        self.td_state = Some(TdState::new(alpha));
    }

    /// Compute TD-based reward from a measurement differential.
    ///
    /// Returns None if TD is not enabled. Otherwise computes the TD error,
    /// updates the expected reward baseline, and returns the Neurochemistry
    /// cocktail ready to be applied to synapse groups.
    pub fn td_reward(
        &mut self,
        actual_diff: f32,
        learning_phase: bool,
    ) -> Option<Neurochemistry> {
        self.td_state
            .as_mut()
            .map(|td| td.reward_from_td_error(actual_diff, learning_phase))
    }

    /// Enable v2 mechanisms from a BrainV2Config.
    ///
    /// Selectively enables each mechanism based on the config flags:
    /// - inhibitory_enabled → enable_v2 (neuron types + STP buffers)
    /// - stp_enabled → enable_stp (Tsodyks-Markram dynamics)
    /// - delays_enabled → enable_delays (spike history + distance-based delays)
    /// - oscillations_enabled → enable_oscillations (theta/gamma burst currents)
    /// - td_error_enabled → enable_td (TD prediction error)
    ///
    /// Gap junctions must be added separately before calling this method
    /// if gap_junctions_enabled is true.
    ///
    /// Note: inhibitory_enabled is a prerequisite for STP, delays, and oscillations
    /// since these all require v2 mode (neuron types).
    pub fn enable_from_v2_config(
        &mut self,
        device: &GpuDevice,
        kernels: &KernelRegistry,
        config: &BrainV2Config,
    ) -> Result<()> {
        if config.inhibitory_enabled {
            self.enable_v2(device, kernels, 0.8)?;
        }

        if config.stp_enabled {
            self.enable_stp(device, kernels, config.tau_f, config.tau_d, config.u_base)?;
        }

        if config.delays_enabled {
            self.enable_delays(device, kernels, config.max_delay_ms, config.history_length)?;
        }

        if config.oscillations_enabled {
            self.enable_oscillations(
                config.theta_freq,
                config.gamma_freq,
                config.theta_amp,
                config.gamma_amp,
                config.theta_duty,
                config.gamma_duty,
            );
        }

        if config.td_error_enabled {
            self.enable_td(0.02);
        }

        Ok(())
    }

    /// Reset the network
    pub fn reset(&mut self) {
        for pop in &mut self.populations {
            pop.reset();
        }
        for syn in &mut self.synapses {
            syn.reset_learning();
            if self.stp_enabled {
                syn.reset_stp(self.u_base);
            }
        }
        // Reset gap junction conductances to midpoint of [g_min, g_max]
        for gj in &self.gap_junctions {
            let initial_g = (gj.g_min + gj.g_max) / 2.0;
            gj.reset_conductance(initial_g);
        }
        self.reward.set(0.0);
        if let Some(td) = &mut self.td_state {
            td.expected_reward = 0.0;
        }
        self.timestep = 0;
    }

    /// Get population by name
    pub fn population(&self, name: &str) -> Option<&GpuPopulation> {
        self.populations.iter().find(|p| p.name == name)
    }

    /// Get mutable population by name
    pub fn population_mut(&mut self, name: &str) -> Option<&mut GpuPopulation> {
        self.populations.iter_mut().find(|p| p.name == name)
    }
}
