//! Learning rule traits and types
//!
//! Learning rules define how synaptic weights change based on neural activity.
//! Different rules capture different aspects of biological learning:
//!
//! - **STDP**: Spike-timing dependent plasticity - classic Hebbian learning
//! - **Reward-STDP**: Three-factor learning with dopamine modulation
//! - **BCM**: Rate-based homeostatic learning
//! - **Oja**: Normalized Hebbian (prevents runaway weights)

use serde::{Deserialize, Serialize};

/// Types of learning rules
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LearningRuleType {
    /// No learning (static weights)
    None,

    /// Classic spike-timing dependent plasticity
    STDP,

    /// Reward-modulated STDP (three-factor)
    RewardSTDP,

    /// BCM (Bienenstock-Cooper-Munro) - rate-based homeostatic
    BCM,

    /// Oja's rule - normalized Hebbian
    Oja,

    /// Homeostatic plasticity (intrinsic excitability)
    Homeostatic,

    /// Custom learning rule
    Custom(u32),
}

impl LearningRuleType {
    pub fn kernel_name(&self) -> &'static str {
        match self {
            LearningRuleType::None => "noop",
            LearningRuleType::STDP => "stdp_update",
            LearningRuleType::RewardSTDP => "reward_stdp_update",
            LearningRuleType::BCM => "bcm_update",
            LearningRuleType::Oja => "oja_update",
            LearningRuleType::Homeostatic => "homeostatic_update",
            LearningRuleType::Custom(_) => "custom_learning_update",
        }
    }

    /// Does this rule use reward signals?
    pub fn uses_reward(&self) -> bool {
        matches!(self, LearningRuleType::RewardSTDP)
    }

    /// Does this rule use spike traces?
    pub fn uses_traces(&self) -> bool {
        matches!(
            self,
            LearningRuleType::STDP | LearningRuleType::RewardSTDP
        )
    }
}

/// Parameters for STDP learning
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct STDPParams {
    /// LTP amplitude (potentiation when post fires after pre)
    pub a_plus: f32,
    /// LTD amplitude (depression when pre fires after post)
    pub a_minus: f32,
    /// LTP time constant (ms)
    pub tau_plus: f32,
    /// LTD time constant (ms)
    pub tau_minus: f32,
    /// Trace decay rate per timestep
    pub trace_decay: f32,
}

impl Default for STDPParams {
    fn default() -> Self {
        Self {
            a_plus: 0.01,
            a_minus: 0.012, // Slightly asymmetric for stability
            tau_plus: 20.0,
            tau_minus: 20.0,
            trace_decay: 0.95,
        }
    }
}

/// Parameters for reward-modulated STDP
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RewardSTDPParams {
    /// Base STDP parameters
    pub stdp: STDPParams,
    /// Eligibility trace decay rate
    pub eligibility_decay: f32,
    /// Reward signal decay rate
    pub reward_decay: f32,
    /// Baseline reward (for computing reward prediction error)
    pub baseline: f32,
}

impl Default for RewardSTDPParams {
    fn default() -> Self {
        Self {
            stdp: STDPParams::default(),
            eligibility_decay: 0.95,
            reward_decay: 0.95,
            baseline: 0.0,
        }
    }
}

/// Parameters for BCM learning
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BCMParams {
    /// Learning rate
    pub learning_rate: f32,
    /// Threshold adaptation rate
    pub threshold_rate: f32,
    /// Target firing rate
    pub target_rate: f32,
}

impl Default for BCMParams {
    fn default() -> Self {
        Self {
            learning_rate: 0.001,
            threshold_rate: 0.0001,
            target_rate: 5.0, // Hz
        }
    }
}

/// Configuration for learning in a network
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LearningConfig {
    /// Learning rule type
    pub rule: LearningRuleType,

    /// STDP parameters (if applicable)
    #[serde(default)]
    pub stdp: STDPParams,

    /// Reward-STDP parameters (if applicable)
    #[serde(default)]
    pub reward_stdp: RewardSTDPParams,

    /// BCM parameters (if applicable)
    #[serde(default)]
    pub bcm: BCMParams,

    /// Global learning rate multiplier
    pub learning_rate: f32,

    /// Enable/disable learning globally
    pub enabled: bool,
}

impl Default for LearningConfig {
    fn default() -> Self {
        Self {
            rule: LearningRuleType::RewardSTDP,
            stdp: STDPParams::default(),
            reward_stdp: RewardSTDPParams::default(),
            bcm: BCMParams::default(),
            learning_rate: 1.0,
            enabled: true,
        }
    }
}

/// Trait for learning rule implementations
pub trait LearningRule: Send + Sync {
    /// Get the learning rule type
    fn rule_type(&self) -> LearningRuleType;

    /// Get the kernel function name
    fn kernel_name(&self) -> &'static str {
        self.rule_type().kernel_name()
    }

    /// Does this rule require reward signals?
    fn requires_reward(&self) -> bool {
        self.rule_type().uses_reward()
    }

    /// Does this rule require spike traces?
    fn requires_traces(&self) -> bool {
        self.rule_type().uses_traces()
    }
}
