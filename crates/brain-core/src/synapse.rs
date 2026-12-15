//! Synapse model traits and connectivity patterns
//!
//! Synapses define how neurons connect and transmit signals.
//! The key operation is **scatter-add**: when a presynaptic neuron fires,
//! current is added to all its postsynaptic targets.

use serde::{Deserialize, Serialize};

/// Connectivity patterns for creating synapses
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Connectivity {
    /// Every pre-neuron connects to every post-neuron
    AllToAll,

    /// One-to-one mapping (requires equal sizes)
    OneToOne,

    /// Random sparse connectivity with given probability
    Random {
        probability: f32,
    },

    /// Small-world network (Watts-Strogatz)
    /// k = number of nearest neighbors, p = rewiring probability
    SmallWorld {
        k: usize,
        p: f32,
    },

    /// Scale-free network (Barabási-Albert)
    /// m = edges to attach from new node
    ScaleFree {
        m: usize,
    },

    /// Distance-dependent connectivity (for spatial networks)
    /// sigma = spatial decay constant
    Spatial {
        sigma: f32,
    },

    /// From a connectome file (e.g., C. elegans wiring)
    Connectome {
        path: String,
    },

    /// Custom connectivity (pre_indices, post_indices)
    Custom {
        pre_indices: Vec<u32>,
        post_indices: Vec<u32>,
    },
}

impl Default for Connectivity {
    fn default() -> Self {
        Connectivity::Random { probability: 0.1 }
    }
}

/// Type of synapse (affects transmission dynamics)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SynapseType {
    /// Instantaneous current injection
    Current,
    /// Conductance-based (more realistic, includes reversal potential)
    Conductance,
    /// With short-term plasticity (facilitation/depression)
    ShortTermPlasticity,
}

impl SynapseType {
    pub fn kernel_name(&self) -> &'static str {
        match self {
            SynapseType::Current => "synapse_transmit",
            SynapseType::Conductance => "synapse_transmit_conductance",
            SynapseType::ShortTermPlasticity => "synapse_transmit_stp",
        }
    }
}

/// Configuration for a synapse group
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SynapseConfig {
    /// Name of this synapse group
    pub name: String,

    /// Source population name
    pub pre_population: String,

    /// Target population name
    pub post_population: String,

    /// Connectivity pattern
    pub connectivity: Connectivity,

    /// Synapse type
    pub synapse_type: SynapseType,

    /// Initial weight (sign determined by pre-neuron type)
    pub initial_weight: f32,

    /// Weight bounds (min, max) - enforces Dale's law
    pub weight_bounds: Option<(f32, f32)>,

    /// Transmission delay in timesteps (0 = instantaneous)
    pub delay: u32,

    /// Gain modulation factor (can be modulated by neuromodulators)
    pub gain: f32,

    /// Is this synapse plastic (can learn)?
    pub plastic: bool,
}

impl SynapseConfig {
    pub fn new(
        name: impl Into<String>,
        pre: impl Into<String>,
        post: impl Into<String>,
        connectivity: Connectivity,
    ) -> Self {
        Self {
            name: name.into(),
            pre_population: pre.into(),
            post_population: post.into(),
            connectivity,
            synapse_type: SynapseType::Current,
            initial_weight: 0.1,
            weight_bounds: None,
            delay: 0,
            gain: 1.0,
            plastic: true,
        }
    }

    pub fn with_weight(mut self, weight: f32) -> Self {
        self.initial_weight = weight;
        self
    }

    pub fn with_bounds(mut self, min: f32, max: f32) -> Self {
        self.weight_bounds = Some((min, max));
        self
    }

    pub fn with_delay(mut self, delay: u32) -> Self {
        self.delay = delay;
        self
    }

    pub fn static_weights(mut self) -> Self {
        self.plastic = false;
        self
    }
}

/// Trait for synapse model implementations
pub trait SynapseModel: Send + Sync {
    /// Get the synapse type
    fn synapse_type(&self) -> SynapseType;

    /// Get the transmission kernel name
    fn kernel_name(&self) -> &'static str {
        self.synapse_type().kernel_name()
    }

    /// Does this model support plasticity?
    fn supports_plasticity(&self) -> bool;
}
