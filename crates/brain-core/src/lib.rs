//! # Brain Core
//!
//! Core abstractions for the Brain Lab neural emergence laboratory.
//!
//! This crate defines the fundamental traits that all neural components implement:
//! - `NeuronModel` - Different neuron dynamics (Izhikevich, LIF, AdEx, etc.)
//! - `SynapseModel` - Connection types and transmission
//! - `LearningRule` - Plasticity mechanisms (STDP, reward-modulated, etc.)
//! - `Task` - Learning tasks with measurable metrics
//!
//! Everything is designed to be:
//! - **Modular** - Swap components without changing the rest
//! - **Reactive** - Built on spark-signals for real-time visualization
//! - **GPU-ready** - Traits map directly to Metal compute kernels

pub mod neuron;
pub mod synapse;
pub mod learning;
pub mod task;
pub mod network;
pub mod error;
pub mod types;
pub mod chemistry;
pub mod encoding;

pub use neuron::*;
pub use synapse::*;
pub use learning::*;
pub use task::*;
pub use network::*;
pub use error::*;
pub use types::*;
pub use chemistry::*;
pub use encoding::*;

/// Reference spiking circuit for causal learning experiments.
pub mod circuit;

/// Sparse recurrent sequence memory.
pub mod sequence;

/// Activity-driven execution of compiled coincidence graphs.
pub mod frontier;

/// Ordered online competition across recurrent columns.
pub mod columns;
