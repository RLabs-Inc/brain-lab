//! Task traits and metrics for measurable learning
//!
//! Every task has:
//! - Clear input/output dimensions
//! - Measurable performance metrics
//! - Baseline (random) performance for comparison
//! - Success criteria ("solved when...")
//!
//! This enables **provable learning** - we can demonstrate that a network
//! learned something by comparing trained vs baseline performance.

use serde::{Deserialize, Serialize};

/// Categories of learning tasks
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TaskCategory {
    /// Pattern classification (e.g., XOR, MNIST)
    Classification,
    /// Spatial navigation (e.g., T-maze, grid world)
    Navigation,
    /// Memory tasks (e.g., delayed match, sequence recall)
    Memory,
    /// Motor control (e.g., cart-pole, reaching)
    Control,
    /// Association learning (e.g., classical conditioning)
    Association,
    /// Prediction (e.g., time series, next state)
    Prediction,
}

/// Input/output dimensions for a task
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskDimensions {
    /// Number of input neurons required
    pub input_size: usize,
    /// Number of output neurons required
    pub output_size: usize,
    /// Is this a continuous or discrete task?
    pub continuous: bool,
    /// Number of classes (for classification tasks)
    pub num_classes: Option<usize>,
}

/// A single trial in a task
#[derive(Debug, Clone)]
pub struct Trial {
    /// Input to present to the network
    pub input: Vec<f32>,
    /// Expected output (for supervised tasks)
    pub expected: Option<Vec<f32>>,
    /// Trial-specific metadata
    pub metadata: TrialMetadata,
}

/// Metadata about a trial
#[derive(Debug, Clone, Default)]
pub struct TrialMetadata {
    /// Trial index
    pub index: u64,
    /// Class label (for classification)
    pub label: Option<usize>,
    /// Target position (for navigation)
    pub target: Option<(f32, f32)>,
    /// Custom data
    pub custom: Option<String>,
}

/// Result of evaluating network output on a trial
#[derive(Debug, Clone)]
pub struct Evaluation {
    /// Reward signal to send to the network
    pub reward: f32,
    /// Was this trial correct?
    pub correct: bool,
    /// Error/loss value (lower is better)
    pub error: f32,
    /// Additional metrics
    pub metrics: EvaluationMetrics,
}

/// Additional evaluation metrics
#[derive(Debug, Clone, Default)]
pub struct EvaluationMetrics {
    /// Accuracy (for classification)
    pub accuracy: Option<f32>,
    /// Distance to goal (for navigation)
    pub distance: Option<f32>,
    /// Steps taken (for episodic tasks)
    pub steps: Option<u32>,
    /// Time to completion
    pub time_ms: Option<u64>,
}

/// Metrics for a task (for visualization)
/// Note: Using Cell for interior mutability without requiring Sync
pub struct TaskMetrics {
    /// Current accuracy
    accuracy: std::cell::Cell<f32>,
    /// Current loss/error
    loss: std::cell::Cell<f32>,
    /// Total trials completed
    trials: std::cell::Cell<u64>,
    /// Recent performance history (for learning curve)
    history: std::cell::RefCell<Vec<f32>>,
    /// Baseline (random) performance
    pub baseline: f32,
    /// Target performance to consider "solved"
    pub target: f32,
}

impl TaskMetrics {
    pub fn new(baseline: f32, target: f32) -> Self {
        Self {
            accuracy: std::cell::Cell::new(0.0),
            loss: std::cell::Cell::new(1.0),
            trials: std::cell::Cell::new(0),
            history: std::cell::RefCell::new(Vec::new()),
            baseline,
            target,
        }
    }

    /// Update metrics after an evaluation
    pub fn update(&self, eval: &Evaluation) {
        let trials = self.trials.get() + 1;
        self.trials.set(trials);

        // Update running accuracy (exponential moving average)
        let alpha = 0.01; // Smoothing factor
        let new_acc = if eval.correct { 1.0 } else { 0.0 };
        let acc = self.accuracy.get() * (1.0 - alpha) + new_acc * alpha;
        self.accuracy.set(acc);

        // Update loss
        let loss = self.loss.get() * (1.0 - alpha) + eval.error * alpha;
        self.loss.set(loss);

        // Update history (keep last 1000 points)
        let mut history = self.history.borrow_mut();
        history.push(acc);
        if history.len() > 1000 {
            history.remove(0);
        }
    }

    /// Check if the task is solved
    pub fn is_solved(&self) -> bool {
        self.accuracy.get() >= self.target
    }

    /// Get improvement over baseline
    pub fn improvement(&self) -> f32 {
        let acc = self.accuracy.get();
        if self.baseline > 0.0 {
            (acc - self.baseline) / self.baseline
        } else {
            acc
        }
    }

    /// Get current accuracy
    pub fn accuracy(&self) -> f32 {
        self.accuracy.get()
    }

    /// Get current loss
    pub fn loss(&self) -> f32 {
        self.loss.get()
    }

    /// Get trial count
    pub fn trials(&self) -> u64 {
        self.trials.get()
    }

    /// Get history
    pub fn history(&self) -> Vec<f32> {
        self.history.borrow().clone()
    }
}

/// Configuration for a task
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskConfig {
    /// Task type name
    pub task_type: String,
    /// Task-specific parameters (parsed by task implementation)
    pub params: toml::Table,
    /// Maximum steps per trial
    pub max_steps: u32,
    /// Reward magnitude
    pub reward_magnitude: f32,
    /// Penalty magnitude (negative reward)
    pub penalty_magnitude: f32,
    /// Target performance (0-1)
    pub target_performance: f32,
}

impl Default for TaskConfig {
    fn default() -> Self {
        Self {
            task_type: "xor".to_string(),
            params: toml::Table::new(),
            max_steps: 100,
            reward_magnitude: 1.0,
            penalty_magnitude: 0.5,
            target_performance: 0.95,
        }
    }
}

/// Trait for task implementations
pub trait Task {
    /// Get the task name
    fn name(&self) -> &str;

    /// Get the task category
    fn category(&self) -> TaskCategory;

    /// Get a description of the task
    fn description(&self) -> &str;

    /// Get input/output dimensions
    fn dimensions(&self) -> TaskDimensions;

    /// Reset the task state for a new episode
    fn reset(&mut self);

    /// Generate the next trial
    fn next_trial(&mut self) -> Trial;

    /// Evaluate network output against expected
    fn evaluate(&mut self, output: &[f32], trial: &Trial) -> Evaluation;

    /// Get current metrics
    fn metrics(&self) -> &TaskMetrics;

    /// Get baseline (random) performance for this task
    fn baseline_performance(&self) -> f32;

    /// Is this task considered solved?
    fn is_solved(&self) -> bool {
        self.metrics().is_solved()
    }
}

/// Registry of available tasks
pub struct TaskRegistry {
    tasks: Vec<(&'static str, &'static str, TaskCategory)>,
}

impl TaskRegistry {
    pub fn new() -> Self {
        Self {
            tasks: vec![
                // Classification
                ("xor", "XOR gate learning", TaskCategory::Classification),
                ("pattern_match", "Binary pattern matching", TaskCategory::Classification),

                // Navigation
                ("t_maze", "T-maze decision task", TaskCategory::Navigation),
                ("grid_world", "Grid world navigation", TaskCategory::Navigation),
                ("foraging", "Food foraging in 2D world", TaskCategory::Navigation),

                // Memory
                ("delayed_match", "Delayed match to sample", TaskCategory::Memory),
                ("sequence_recall", "Sequence memory recall", TaskCategory::Memory),
                ("working_memory", "N-back working memory", TaskCategory::Memory),

                // Control
                ("cart_pole", "Cart-pole balancing", TaskCategory::Control),
                ("reaching", "2D reaching task", TaskCategory::Control),

                // Association
                ("conditioning", "Classical conditioning", TaskCategory::Association),
                ("paired_associate", "Paired associate learning", TaskCategory::Association),
            ],
        }
    }

    pub fn list(&self) -> &[(&'static str, &'static str, TaskCategory)] {
        &self.tasks
    }

    pub fn list_by_category(&self, category: TaskCategory) -> Vec<(&'static str, &'static str)> {
        self.tasks
            .iter()
            .filter(|(_, _, cat)| *cat == category)
            .map(|(name, desc, _)| (*name, *desc))
            .collect()
    }
}

impl Default for TaskRegistry {
    fn default() -> Self {
        Self::new()
    }
}
