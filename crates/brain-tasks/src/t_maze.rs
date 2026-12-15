//! T-Maze Task - Spatial decision making
//!
//! The agent starts at the bottom of a T and must choose left or right
//! based on a cue. Tests working memory and decision making.
//!
//! Baseline: 50% (random choice)
//! Solved: >90% correct choices

use brain_core::{
    Task, TaskCategory, TaskDimensions, TaskMetrics, Trial, TrialMetadata, Evaluation, EvaluationMetrics,
};
use rand::Rng;

pub struct TMazeTask {
    metrics: TaskMetrics,
    trial_count: u64,
    current_target: usize, // 0 = left, 1 = right
}

impl TMazeTask {
    pub fn new() -> Self {
        Self {
            metrics: TaskMetrics::new(0.5, 0.90),
            trial_count: 0,
            current_target: 0,
        }
    }
}

impl Default for TMazeTask {
    fn default() -> Self {
        Self::new()
    }
}

impl Task for TMazeTask {
    fn name(&self) -> &str {
        "T-Maze"
    }

    fn category(&self) -> TaskCategory {
        TaskCategory::Navigation
    }

    fn description(&self) -> &str {
        "Navigate a T-maze: start at bottom, choose left or right based on cue"
    }

    fn dimensions(&self) -> TaskDimensions {
        TaskDimensions {
            input_size: 4,  // Cue (2) + position info (2)
            output_size: 2, // Left, Right
            continuous: false,
            num_classes: Some(2),
        }
    }

    fn reset(&mut self) {
        self.trial_count = 0;
        self.metrics = TaskMetrics::new(0.5, 0.90);
    }

    fn next_trial(&mut self) -> Trial {
        let mut rng = rand::thread_rng();

        // Random target: 0 = left, 1 = right
        self.current_target = rng.gen_range(0..2);

        // Cue input: one-hot encoding
        let cue_left = if self.current_target == 0 { 1.0 } else { 0.0 };
        let cue_right = if self.current_target == 1 { 1.0 } else { 0.0 };

        self.trial_count += 1;

        Trial {
            input: vec![cue_left, cue_right, 0.0, 0.0], // Cue + starting position
            expected: Some(vec![
                if self.current_target == 0 { 1.0 } else { 0.0 },
                if self.current_target == 1 { 1.0 } else { 0.0 },
            ]),
            metadata: TrialMetadata {
                index: self.trial_count,
                label: Some(self.current_target),
                ..Default::default()
            },
        }
    }

    fn evaluate(&mut self, output: &[f32], _trial: &Trial) -> Evaluation {
        let left = output.first().copied().unwrap_or(0.0);
        let right = output.get(1).copied().unwrap_or(0.0);

        let choice = if left > right { 0 } else { 1 };
        let correct = choice == self.current_target;

        let reward = if correct { 1.0 } else { -0.5 };
        let error = if correct { 0.0 } else { 1.0 };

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
        0.5
    }
}
