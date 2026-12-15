//! Error types for Brain Lab

use thiserror::Error;

#[derive(Error, Debug)]
pub enum BrainError {
    #[error("GPU error: {0}")]
    Gpu(String),

    #[error("Shader compilation failed: {0}")]
    ShaderCompilation(String),

    #[error("Kernel not found: {0}")]
    KernelNotFound(String),

    #[error("Invalid configuration: {0}")]
    InvalidConfig(String),

    #[error("Dimension mismatch: expected {expected}, got {got}")]
    DimensionMismatch { expected: usize, got: usize },

    #[error("Population not found: {0}")]
    PopulationNotFound(String),

    #[error("Task error: {0}")]
    Task(String),

    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, BrainError>;
