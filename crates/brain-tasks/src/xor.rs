//! XOR Task - The simplest possible learning proof
//!
//! Input: 2 binary values
//! Output: XOR of inputs
//! Baseline: 50% (random guessing)
//! Solved: >95% accuracy

use brain_core::{
    Task, TaskCategory, TaskDimensions, TaskMetrics, Trial, TrialMetadata, Evaluation, EvaluationMetrics,
};
use rand::Rng;

pub struct XorTask {
    metrics: TaskMetrics,
    trial_count: u64,
}

impl XorTask {
    pub fn new() -> Self {
        Self {
            metrics: TaskMetrics::new(0.5, 0.95), // Baseline 50%, target 95%
            trial_count: 0,
        }
    }
}

impl Default for XorTask {
    fn default() -> Self {
        Self::new()
    }
}

impl Task for XorTask {
    fn name(&self) -> &str {
        "XOR"
    }

    fn category(&self) -> TaskCategory {
        TaskCategory::Classification
    }

    fn description(&self) -> &str {
        "Learn the XOR function: output 1 if exactly one input is 1, else 0"
    }

    fn dimensions(&self) -> TaskDimensions {
        TaskDimensions {
            input_size: 2,
            output_size: 1,
            continuous: false,
            num_classes: Some(2),
        }
    }

    fn reset(&mut self) {
        self.trial_count = 0;
        // Reset metrics
        self.metrics = TaskMetrics::new(0.5, 0.95);
    }

    fn next_trial(&mut self) -> Trial {
        let mut rng = rand::thread_rng();

        // Random input pattern
        let a = rng.gen_range(0..2) as f32;
        let b = rng.gen_range(0..2) as f32;

        // XOR: 1 if exactly one is 1
        let expected = if (a as i32) ^ (b as i32) == 1 { 1.0 } else { 0.0 };

        self.trial_count += 1;

        Trial {
            input: vec![a, b],
            expected: Some(vec![expected]),
            metadata: TrialMetadata {
                index: self.trial_count,
                label: Some(expected as usize),
                ..Default::default()
            },
        }
    }

    fn evaluate(&mut self, output: &[f32], trial: &Trial) -> Evaluation {
        let expected = trial.expected.as_ref().unwrap()[0];

        // Interpret output: >0.5 = 1, else 0
        let predicted = if output.first().copied().unwrap_or(0.0) > 0.5 {
            1.0
        } else {
            0.0
        };

        let correct = (predicted - expected).abs() < 0.5;
        let error = (output.first().copied().unwrap_or(0.0) - expected).powi(2);

        let reward = if correct { 1.0 } else { -0.5 };

        let eval = Evaluation {
            reward,
            correct,
            error,
            metrics: EvaluationMetrics {
                accuracy: Some(if correct { 1.0 } else { 0.0 }),
                ..Default::default()
            },
        };

        self.metrics.update(&eval);
        eval
    }

    fn metrics(&self) -> &TaskMetrics {
        &self.metrics
    }

    fn baseline_performance(&self) -> f32 {
        0.5 // Random guessing
    }
}
