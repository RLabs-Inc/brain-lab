//! # Brain Tasks
//!
//! Learning tasks library for the Brain Lab.
//!
//! Each task provides:
//! - Clear input/output dimensions
//! - Measurable performance metrics
//! - Baseline (random) performance
//! - Success criteria

pub mod xor;
pub mod t_maze;
pub mod foraging;
pub mod text_prediction;

pub use xor::XorTask;
pub use t_maze::TMazeTask;
pub use foraging::ForagingTask;
pub use text_prediction::{
    TextPredictionTask, TextConfig, TextPreset, InputSignal, EpochMetrics,
    TrainStep, TrainStepResult, TestStep, TestStepResult,
    reward_from_diff, update_serotonin,
};
