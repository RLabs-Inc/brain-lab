//! Neuron model traits and types
//!
//! Different neuron models capture different aspects of biological neurons:
//! - **Izhikevich**: Rich dynamics, 20+ neuron types, biologically plausible
//! - **LIF** (Leaky Integrate-and-Fire): Simple, fast, good for large scale
//! - **AdEx** (Adaptive Exponential): Good balance of realism and speed
//! - **Hodgkin-Huxley**: Maximum biological accuracy, computationally expensive

use serde::{Deserialize, Serialize};

/// Identifies a neuron model type
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum NeuronModelType {
    #[default]
    /// Izhikevich model - rich dynamics, 20+ neuron types
    Izhikevich,
    /// Leaky Integrate-and-Fire - simple and fast
    LIF,
    /// Adaptive Exponential - good balance
    AdEx,
    /// Hodgkin-Huxley - maximum biological accuracy
    HodgkinHuxley,
    /// Custom model (user-defined kernel)
    Custom(u32),
}

impl NeuronModelType {
    /// Get the Metal kernel function name for this model
    pub fn kernel_name(&self) -> &'static str {
        match self {
            NeuronModelType::Izhikevich => "izhikevich_tick",
            NeuronModelType::LIF => "lif_tick",
            NeuronModelType::AdEx => "adex_tick",
            NeuronModelType::HodgkinHuxley => "hh_tick",
            NeuronModelType::Custom(_) => "custom_neuron_tick",
        }
    }
}

/// Neuron subtype within a model (e.g., Regular Spiking, Fast Spiking for Izhikevich)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NeuronSubtype {
    // Izhikevich subtypes (excitatory)
    RegularSpiking,
    IntrinsicallyBursting,
    Chattering,

    // Izhikevich subtypes (inhibitory)
    FastSpiking,
    LowThresholdSpiking,

    // Generic
    Excitatory,
    Inhibitory,

    // Custom parameters
    Custom,
}

impl NeuronSubtype {
    /// Is this an excitatory neuron type?
    pub fn is_excitatory(&self) -> bool {
        match self {
            NeuronSubtype::RegularSpiking
            | NeuronSubtype::IntrinsicallyBursting
            | NeuronSubtype::Chattering
            | NeuronSubtype::Excitatory => true,
            NeuronSubtype::FastSpiking
            | NeuronSubtype::LowThresholdSpiking
            | NeuronSubtype::Inhibitory => false,
            NeuronSubtype::Custom => true, // Default to excitatory
        }
    }

    /// Get Izhikevich parameters (a, b, c, d) for this subtype
    pub fn izhikevich_params(&self) -> (f32, f32, f32, f32) {
        match self {
            NeuronSubtype::RegularSpiking | NeuronSubtype::Excitatory => (0.02, 0.2, -65.0, 8.0),
            NeuronSubtype::IntrinsicallyBursting => (0.02, 0.2, -55.0, 4.0),
            NeuronSubtype::Chattering => (0.02, 0.2, -50.0, 2.0),
            NeuronSubtype::FastSpiking | NeuronSubtype::Inhibitory => (0.1, 0.2, -65.0, 2.0),
            NeuronSubtype::LowThresholdSpiking => (0.02, 0.25, -65.0, 2.0),
            NeuronSubtype::Custom => (0.02, 0.2, -65.0, 8.0),
        }
    }

    /// Get LIF parameters (tau_m, v_rest, v_thresh, v_reset) for this subtype
    pub fn lif_params(&self) -> (f32, f32, f32, f32) {
        match self {
            NeuronSubtype::FastSpiking | NeuronSubtype::Inhibitory => {
                (10.0, -65.0, -50.0, -65.0) // Fast membrane time constant
            }
            _ => (20.0, -65.0, -50.0, -65.0), // Standard membrane time constant
        }
    }
}

/// Configuration for a population of neurons
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PopulationConfig {
    /// Name of the population
    pub name: String,
    /// Number of neurons
    pub count: usize,
    /// Neuron model type
    pub model: NeuronModelType,
    /// Neuron subtype (determines parameters)
    pub subtype: NeuronSubtype,
    /// Parameter noise (0.0 = homogeneous, 0.1 = 10% variation)
    pub noise: f32,
    /// Pre-allocated capacity for neurogenesis (None = same as count)
    pub capacity: Option<usize>,
}

impl PopulationConfig {
    pub fn new(name: impl Into<String>, count: usize, subtype: NeuronSubtype) -> Self {
        Self {
            name: name.into(),
            count,
            model: NeuronModelType::Izhikevich,
            subtype,
            noise: 0.0,
            capacity: None,
        }
    }

    pub fn with_model(mut self, model: NeuronModelType) -> Self {
        self.model = model;
        self
    }

    pub fn with_noise(mut self, noise: f32) -> Self {
        self.noise = noise;
        self
    }
}

/// Trait for neuron model implementations
///
/// This trait is implemented by the GPU crate for each neuron model.
/// It provides the interface between the abstract model and the Metal kernels.
pub trait NeuronModel: Send + Sync {
    /// Get the model type
    fn model_type(&self) -> NeuronModelType;

    /// Get the kernel function name
    fn kernel_name(&self) -> &'static str {
        self.model_type().kernel_name()
    }

    /// Number of state variables per neuron (for buffer allocation)
    fn state_size(&self) -> usize;

    /// Number of parameter values per neuron
    fn param_size(&self) -> usize;

    /// Default resting potential
    fn resting_potential(&self) -> f32;

    /// Spike threshold
    fn spike_threshold(&self) -> f32;
}
