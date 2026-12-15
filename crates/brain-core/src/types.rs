//! Parameter structs for Brain Lab v2
//!
//! These capture 40+ sessions of hard-won knowledge from brain-rust.

/// Izhikevich neuron parameters
#[derive(Debug, Clone, Copy)]
pub struct IzhikevichParams {
    /// Recovery time constant
    pub a: f32,
    /// Subthreshold sensitivity
    pub b: f32,
    /// Post-spike reset voltage
    pub c: f32,
    /// Post-spike recovery boost
    pub d: f32,
}

impl IzhikevichParams {
    /// Regular spiking excitatory neuron (most common)
    pub fn regular_spiking() -> Self {
        Self { a: 0.02, b: 0.2, c: -65.0, d: 8.0 }
    }

    /// Fast spiking inhibitory interneuron
    pub fn fast_spiking() -> Self {
        Self { a: 0.1, b: 0.2, c: -65.0, d: 2.0 }
    }

    /// Intrinsically bursting
    pub fn intrinsically_bursting() -> Self {
        Self { a: 0.02, b: 0.2, c: -55.0, d: 4.0 }
    }

    /// Chattering
    pub fn chattering() -> Self {
        Self { a: 0.02, b: 0.2, c: -50.0, d: 2.0 }
    }

    /// Low-threshold spiking
    pub fn low_threshold_spiking() -> Self {
        Self { a: 0.02, b: 0.25, c: -65.0, d: 2.0 }
    }
}

impl Default for IzhikevichParams {
    fn default() -> Self {
        Self::regular_spiking()
    }
}

/// STDP learning parameters
#[derive(Debug, Clone, Copy)]
pub struct StdpParams {
    /// LTP rate (default: 0.005)
    pub a_plus: f32,
    /// LTD rate (default: 0.004)
    pub a_minus: f32,
    /// Min weight (0.0)
    pub w_min: f32,
    /// Max weight (1.0)
    pub w_max: f32,
    /// Eligibility decay (0.95)
    pub elig_decay: f32,
    /// Activity trace decay (0.95 — Session 35 sweet spot)
    pub trace_decay: f32,
}

impl Default for StdpParams {
    fn default() -> Self {
        Self {
            a_plus: 0.005,
            a_minus: 0.004,
            w_min: 0.0,
            w_max: 1.0,
            elig_decay: 0.95,
            trace_decay: 0.95,
        }
    }
}

/// Structural plasticity configuration
#[derive(Debug, Clone, Copy)]
pub struct PlasticityParams {
    /// Prune if weight below this threshold
    pub prune_weight_threshold: f32,
    /// Bottom N% by weight to prune
    pub prune_percentile: f32,
    /// Max distance for new synapse growth
    pub growth_distance_max: f32,
    /// Initial weight for newly grown synapses
    pub growth_initial_weight: f32,
    /// Target synapse density
    pub density_target: f32,
    /// Tolerance band around density target
    pub density_tolerance: f32,
    /// Steps between structural plasticity updates
    pub interval: u32,
}

impl PlasticityParams {
    /// Validate parameter values. Returns Err with description of invalid values.
    pub fn validate(&self) -> std::result::Result<(), String> {
        if self.prune_weight_threshold < 0.0 {
            return Err("prune_weight_threshold must be >= 0".into());
        }
        if !(0.0..=1.0).contains(&self.prune_percentile) {
            return Err("prune_percentile must be in [0.0, 1.0]".into());
        }
        if self.growth_distance_max < 0.0 {
            return Err("growth_distance_max must be >= 0".into());
        }
        if self.growth_initial_weight < 0.0 {
            return Err("growth_initial_weight must be >= 0".into());
        }
        if self.density_target < 0.0 || self.density_target > 1.0 {
            return Err("density_target must be in [0.0, 1.0]".into());
        }
        if self.density_tolerance < 0.0 {
            return Err("density_tolerance must be >= 0".into());
        }
        if self.interval == 0 {
            return Err("interval must be > 0".into());
        }
        Ok(())
    }
}

impl Default for PlasticityParams {
    fn default() -> Self {
        Self {
            prune_weight_threshold: 0.01,
            prune_percentile: 0.05,
            growth_distance_max: 0.3,
            growth_initial_weight: 0.1,
            density_target: 0.1,
            density_tolerance: 0.02,
            interval: 100,
        }
    }
}

/// Neurogenesis configuration
#[derive(Debug, Clone, Copy)]
pub struct NeurogenesisParams {
    /// Regional demand trigger for birth
    pub birth_threshold: f32,
    /// Bottom N% by activity for death
    pub death_percentile: f32,
    /// Max neurons born per step
    pub max_births_per_step: u32,
    /// Max neurons killed per step
    pub max_deaths_per_step: u32,
    /// Max distance for newborn wiring
    pub newborn_max_distance: f32,
    /// Initial weight for newborn connections
    pub newborn_initial_weight: f32,
    /// Connections per newborn neuron
    pub connections_per_newborn: u32,
    /// Steps between neurogenesis checks
    pub interval: u32,
    /// Weight threshold for death fitness (synapses below this are "weak")
    pub weight_threshold: f32,
    /// Minimum connection count for death fitness (neurons below this are "isolated")
    pub min_connection_count: f32,
    /// Ratio of outgoing vs incoming connections for newborns (0.0=all incoming, 1.0=all outgoing)
    pub outgoing_ratio: f32,
}

impl Default for NeurogenesisParams {
    fn default() -> Self {
        Self {
            birth_threshold: 0.5,
            death_percentile: 0.1,
            max_births_per_step: 100,
            max_deaths_per_step: 100,
            newborn_max_distance: 0.3,
            newborn_initial_weight: 0.1,
            connections_per_newborn: 10,
            interval: 500,
            weight_threshold: 0.3,
            min_connection_count: 3.0,
            outgoing_ratio: 0.5,
        }
    }
}

/// Brain v2 mechanism toggles
#[derive(Debug, Clone, Copy)]
pub struct BrainV2Config {
    /// Enable 20% inhibitory neurons
    pub inhibitory_enabled: bool,
    /// Enable short-term plasticity (facilitation/depression)
    pub stp_enabled: bool,
    /// Enable TD prediction error for dopamine
    pub td_error_enabled: bool,
    /// Enable per-group chemical profiles
    pub multi_group_reward: bool,
    /// Enable synaptic delays
    pub delays_enabled: bool,
    /// Enable gap junctions (electrical coupling)
    pub gap_junctions_enabled: bool,
    /// Enable theta/gamma oscillations
    pub oscillations_enabled: bool,
    /// Facilitation recovery time constant (~1500ms)
    pub tau_f: f32,
    /// Depression recovery time constant (~200ms)
    pub tau_d: f32,
    /// Base release probability (~0.2)
    pub u_base: f32,
    /// Theta frequency (~7 Hz)
    pub theta_freq: f32,
    /// Gamma frequency (~40 Hz)
    pub gamma_freq: f32,
    /// Theta amplitude (current units)
    pub theta_amp: f32,
    /// Gamma amplitude (current units)
    pub gamma_amp: f32,
    /// Theta duty cycle (0-1, fraction of period that's "ON", ~0.15)
    pub theta_duty: f32,
    /// Gamma duty cycle (0-1, fraction of period that's "ON", ~0.2)
    pub gamma_duty: f32,
    /// Max axonal delay in ms
    pub max_delay_ms: f32,
    /// Spike history buffer size
    pub history_length: u32,
}

impl Default for BrainV2Config {
    fn default() -> Self {
        Self {
            inhibitory_enabled: false,
            stp_enabled: false,
            td_error_enabled: false,
            multi_group_reward: false,
            delays_enabled: false,
            gap_junctions_enabled: false,
            oscillations_enabled: false,
            tau_f: 1500.0,
            tau_d: 200.0,
            u_base: 0.2,
            theta_freq: 7.0,
            gamma_freq: 40.0,
            theta_amp: 5.0,
            gamma_amp: 2.0,
            theta_duty: 0.15,
            gamma_duty: 0.2,
            max_delay_ms: 10.0,
            history_length: 11,
        }
    }
}

impl BrainV2Config {
    /// All v2 mechanisms enabled
    pub fn all_enabled() -> Self {
        Self {
            inhibitory_enabled: true,
            stp_enabled: true,
            td_error_enabled: true,
            multi_group_reward: true,
            delays_enabled: true,
            gap_junctions_enabled: true,
            oscillations_enabled: true,
            ..Default::default()
        }
    }

    /// Returns true if any v2 mechanism is enabled
    pub fn any_enabled(&self) -> bool {
        self.inhibitory_enabled
            || self.stp_enabled
            || self.td_error_enabled
            || self.multi_group_reward
            || self.delays_enabled
            || self.gap_junctions_enabled
            || self.oscillations_enabled
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn izhikevich_regular_spiking_params() {
        let p = IzhikevichParams::regular_spiking();
        assert_eq!(p.a, 0.02);
        assert_eq!(p.b, 0.2);
        assert_eq!(p.c, -65.0);
        assert_eq!(p.d, 8.0);
    }

    #[test]
    fn izhikevich_fast_spiking_params() {
        let p = IzhikevichParams::fast_spiking();
        assert_eq!(p.a, 0.1);
        assert_eq!(p.d, 2.0);
    }

    #[test]
    fn izhikevich_default_is_regular_spiking() {
        let def = IzhikevichParams::default();
        let rs = IzhikevichParams::regular_spiking();
        assert_eq!(def.a, rs.a);
        assert_eq!(def.b, rs.b);
        assert_eq!(def.c, rs.c);
        assert_eq!(def.d, rs.d);
    }

    #[test]
    fn stdp_params_defaults() {
        let p = StdpParams::default();
        assert_eq!(p.a_plus, 0.005);
        assert_eq!(p.a_minus, 0.004);
        assert_eq!(p.w_min, 0.0);
        assert_eq!(p.w_max, 1.0);
        assert_eq!(p.elig_decay, 0.95);
        assert_eq!(p.trace_decay, 0.95);
    }

    #[test]
    fn stdp_params_ltp_greater_than_ltd() {
        let p = StdpParams::default();
        assert!(p.a_plus > p.a_minus, "LTP should slightly exceed LTD for net potentiation");
    }

    #[test]
    fn brain_v2_config_default_all_disabled() {
        let c = BrainV2Config::default();
        assert!(!c.inhibitory_enabled);
        assert!(!c.stp_enabled);
        assert!(!c.td_error_enabled);
        assert!(!c.multi_group_reward);
        assert!(!c.delays_enabled);
        assert!(!c.gap_junctions_enabled);
        assert!(!c.oscillations_enabled);
        assert!(!c.any_enabled());
    }

    #[test]
    fn brain_v2_config_all_enabled() {
        let c = BrainV2Config::all_enabled();
        assert!(c.inhibitory_enabled);
        assert!(c.stp_enabled);
        assert!(c.td_error_enabled);
        assert!(c.multi_group_reward);
        assert!(c.delays_enabled);
        assert!(c.gap_junctions_enabled);
        assert!(c.oscillations_enabled);
        assert!(c.any_enabled());
    }

    #[test]
    fn brain_v2_config_any_enabled_partial() {
        let mut c = BrainV2Config::default();
        assert!(!c.any_enabled());
        c.inhibitory_enabled = true;
        assert!(c.any_enabled());
    }

    #[test]
    fn plasticity_params_defaults() {
        let p = PlasticityParams::default();
        assert!(p.prune_weight_threshold > 0.0);
        assert!(p.prune_percentile > 0.0 && p.prune_percentile < 1.0);
        assert!(p.growth_distance_max > 0.0);
        assert!(p.interval > 0);
    }

    #[test]
    fn neurogenesis_params_defaults() {
        let p = NeurogenesisParams::default();
        assert!(p.birth_threshold > 0.0);
        assert!(p.max_births_per_step > 0);
        assert!(p.max_deaths_per_step > 0);
        assert!(p.connections_per_newborn > 0);
        assert!(p.interval > 0);
        assert_eq!(p.weight_threshold, 0.3);
        assert_eq!(p.min_connection_count, 3.0);
    }
}
