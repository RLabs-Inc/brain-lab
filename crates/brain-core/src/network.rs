//! Network configuration and builder
//!
//! The network is the central structure that combines:
//! - Populations of neurons (with their models and parameters)
//! - Synapse groups (connections between populations)
//! - Learning rules (how weights change)
//!
//! Configuration can be done programmatically or loaded from TOML files.

use crate::{
    LearningConfig, LearningRuleType, NeuronModelType, NeuronSubtype, PopulationConfig,
    SynapseConfig,
};
use serde::{Deserialize, Serialize};
#[cfg(feature = "signals")]
use spark_signals::Signal;

/// Full network configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NetworkConfig {
    /// Network name
    pub name: String,

    /// Simulation timestep (ms)
    pub dt: f32,

    /// Default neuron model for all populations
    #[serde(default)]
    pub default_model: NeuronModelType,

    /// Population configurations
    pub populations: Vec<PopulationConfig>,

    /// Synapse configurations
    pub synapses: Vec<SynapseConfig>,

    /// Learning configuration
    #[serde(default)]
    pub learning: LearningConfig,
}

impl Default for NetworkConfig {
    fn default() -> Self {
        Self {
            name: "network".to_string(),
            dt: 1.0,
            default_model: NeuronModelType::Izhikevich,
            populations: Vec::new(),
            synapses: Vec::new(),
            learning: LearningConfig::default(),
        }
    }
}

impl NetworkConfig {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ..Default::default()
        }
    }

    /// Add a population to the network
    pub fn add_population(mut self, config: PopulationConfig) -> Self {
        self.populations.push(config);
        self
    }

    /// Add a synapse group to the network
    pub fn add_synapse(mut self, config: SynapseConfig) -> Self {
        self.synapses.push(config);
        self
    }

    /// Set the learning rule
    pub fn with_learning(mut self, learning: LearningConfig) -> Self {
        self.learning = learning;
        self
    }

    /// Set the timestep
    pub fn with_dt(mut self, dt: f32) -> Self {
        self.dt = dt;
        self
    }

    /// Total neuron count
    pub fn total_neurons(&self) -> usize {
        self.populations.iter().map(|p| p.count).sum()
    }

    /// Get population index by name
    pub fn population_index(&self, name: &str) -> Option<usize> {
        self.populations.iter().position(|p| p.name == name)
    }

    /// Validate the configuration
    pub fn validate(&self) -> Result<(), String> {
        // Check that all synapse source/target populations exist
        for syn in &self.synapses {
            if self.population_index(&syn.pre_population).is_none() {
                return Err(format!(
                    "Synapse '{}' references unknown pre-population '{}'",
                    syn.name, syn.pre_population
                ));
            }
            if self.population_index(&syn.post_population).is_none() {
                return Err(format!(
                    "Synapse '{}' references unknown post-population '{}'",
                    syn.name, syn.post_population
                ));
            }
        }

        // Check for at least one population
        if self.populations.is_empty() {
            return Err("Network must have at least one population".to_string());
        }

        Ok(())
    }
}

/// Builder for creating networks with common architectures
pub struct NetworkBuilder {
    config: NetworkConfig,
}

impl NetworkBuilder {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            config: NetworkConfig::new(name),
        }
    }

    /// Add a sensory layer
    pub fn sensory_layer(mut self, name: &str, size: usize) -> Self {
        self.config.populations.push(PopulationConfig::new(
            name,
            size,
            NeuronSubtype::RegularSpiking,
        ));
        self
    }

    /// Add a hidden layer with excitatory/inhibitory split
    pub fn hidden_layer(mut self, name: &str, size: usize, exc_ratio: f32) -> Self {
        let exc_count = (size as f32 * exc_ratio) as usize;
        let inh_count = size - exc_count;

        self.config.populations.push(PopulationConfig::new(
            format!("{}_exc", name),
            exc_count,
            NeuronSubtype::RegularSpiking,
        ));

        self.config.populations.push(PopulationConfig::new(
            format!("{}_inh", name),
            inh_count,
            NeuronSubtype::FastSpiking,
        ));

        self
    }

    /// Add a motor/output layer
    pub fn motor_layer(mut self, name: &str, size: usize) -> Self {
        self.config.populations.push(PopulationConfig::new(
            name,
            size,
            NeuronSubtype::RegularSpiking,
        ));
        self
    }

    /// Connect two layers with random connectivity
    pub fn connect(
        mut self,
        from: &str,
        to: &str,
        probability: f32,
        weight: f32,
    ) -> Self {
        use crate::Connectivity;
        self.config.synapses.push(SynapseConfig::new(
            format!("{}_to_{}", from, to),
            from,
            to,
            Connectivity::Random { probability },
        ).with_weight(weight));
        self
    }

    /// Add feedforward connections between consecutive hidden layers
    pub fn feedforward_connections(mut self, probability: f32, weight: f32) -> Self {
        use crate::Connectivity;

        // Find all hidden layer pairs (exc populations)
        let exc_pops: Vec<String> = self
            .config
            .populations
            .iter()
            .filter(|p| p.name.ends_with("_exc"))
            .map(|p| p.name.clone())
            .collect();

        for i in 0..exc_pops.len().saturating_sub(1) {
            let from = &exc_pops[i];
            let to = &exc_pops[i + 1];

            self.config.synapses.push(SynapseConfig::new(
                format!("{}_to_{}", from, to),
                from.clone(),
                to.clone(),
                Connectivity::Random { probability },
            ).with_weight(weight));
        }

        self
    }

    /// Set the learning rule
    pub fn with_learning(mut self, rule: LearningRuleType) -> Self {
        self.config.learning.rule = rule;
        self
    }

    /// Set the timestep
    pub fn with_dt(mut self, dt: f32) -> Self {
        self.config.dt = dt;
        self
    }

    /// Build the network configuration
    pub fn build(self) -> Result<NetworkConfig, String> {
        self.config.validate()?;
        Ok(self.config)
    }
}

/// Reactive signals for network state (for visualization)
#[cfg(feature = "signals")]
pub struct NetworkSignals {
    /// Total spikes this timestep
    pub total_spikes: Signal<u32>,
    /// Spikes per population
    pub population_spikes: Vec<Signal<u32>>,
    /// Current timestep
    pub timestep: Signal<u64>,
    /// Dopamine/reward signal
    pub dopamine: Signal<f32>,
    /// Average weight (for monitoring learning)
    pub avg_weight: Signal<f32>,
}

#[cfg(feature = "signals")]
impl NetworkSignals {
    pub fn new(num_populations: usize) -> Self {
        use spark_signals::signal;
        Self {
            total_spikes: signal(0),
            population_spikes: (0..num_populations).map(|_| signal(0u32)).collect(),
            timestep: signal(0),
            dopamine: signal(0.0),
            avg_weight: signal(0.0),
        }
    }
}
