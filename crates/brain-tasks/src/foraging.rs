//! Foraging Task - Find food in a 2D world
//!
//! The agent must navigate to food sources using smell gradients.
//! Tests sensorimotor learning and spatial navigation.
//!
//! Metrics: Steps to reach food (lower is better)
//! Solved: Consistently reaches food in <20% of random baseline steps

use brain_core::{
    Task, TaskCategory, TaskDimensions, TaskMetrics, Trial, TrialMetadata, Evaluation, EvaluationMetrics,
};
use rand::Rng;

const WORLD_SIZE: i32 = 20;
const MAX_STEPS: u32 = 500;

pub struct ForagingTask {
    metrics: TaskMetrics,
    trial_count: u64,

    // World state
    agent_x: i32,
    agent_y: i32,
    food_x: i32,
    food_y: i32,
    steps: u32,

    // Baseline (average random walk steps to food)
    baseline_steps: f32,
}

impl ForagingTask {
    pub fn new() -> Self {
        Self {
            metrics: TaskMetrics::new(0.0, 0.80), // Target 80% improvement over random
            trial_count: 0,
            agent_x: WORLD_SIZE / 2,
            agent_y: WORLD_SIZE / 2,
            food_x: 0,
            food_y: 0,
            steps: 0,
            baseline_steps: 200.0, // Approximate random walk
        }
    }

    fn distance_to_food(&self) -> f32 {
        let dx = (self.food_x - self.agent_x) as f32;
        let dy = (self.food_y - self.agent_y) as f32;
        (dx * dx + dy * dy).sqrt()
    }

    fn smell_gradient(&self) -> [f32; 4] {
        let dist = self.distance_to_food();
        let smell = (20.0 / (dist + 0.5)).min(20.0);

        let dx = (self.food_x - self.agent_x) as f32;
        let dy = (self.food_y - self.agent_y) as f32;

        [
            if dy < 0.0 { smell } else { 0.0 }, // Up
            if dy > 0.0 { smell } else { 0.0 }, // Down
            if dx < 0.0 { smell } else { 0.0 }, // Left
            if dx > 0.0 { smell } else { 0.0 }, // Right
        ]
    }

    fn apply_movement(&mut self, output: &[f32]) {
        let up = output.first().copied().unwrap_or(0.0);
        let down = output.get(1).copied().unwrap_or(0.0);
        let left = output.get(2).copied().unwrap_or(0.0);
        let right = output.get(3).copied().unwrap_or(0.0);

        if up > down {
            self.agent_y -= 1;
        } else if down > up {
            self.agent_y += 1;
        }

        if left > right {
            self.agent_x -= 1;
        } else if right > left {
            self.agent_x += 1;
        }

        // Clamp to world bounds
        self.agent_x = self.agent_x.clamp(0, WORLD_SIZE - 1);
        self.agent_y = self.agent_y.clamp(0, WORLD_SIZE - 1);

        self.steps += 1;
    }

    fn reached_food(&self) -> bool {
        self.agent_x == self.food_x && self.agent_y == self.food_y
    }

    fn new_episode(&mut self) {
        let mut rng = rand::thread_rng();
        self.agent_x = WORLD_SIZE / 2;
        self.agent_y = WORLD_SIZE / 2;
        self.food_x = rng.gen_range(0..WORLD_SIZE);
        self.food_y = rng.gen_range(0..WORLD_SIZE);
        self.steps = 0;
    }
}

impl Default for ForagingTask {
    fn default() -> Self {
        Self::new()
    }
}

impl Task for ForagingTask {
    fn name(&self) -> &str {
        "Foraging"
    }

    fn category(&self) -> TaskCategory {
        TaskCategory::Navigation
    }

    fn description(&self) -> &str {
        "Navigate to food sources in a 2D world using smell gradients"
    }

    fn dimensions(&self) -> TaskDimensions {
        TaskDimensions {
            input_size: 4,  // Smell: up, down, left, right
            output_size: 4, // Movement: up, down, left, right
            continuous: true,
            num_classes: None,
        }
    }

    fn reset(&mut self) {
        self.trial_count = 0;
        self.metrics = TaskMetrics::new(0.0, 0.80);
        self.new_episode();
    }

    fn next_trial(&mut self) -> Trial {
        // If reached food or max steps, start new episode
        if self.reached_food() || self.steps >= MAX_STEPS {
            self.new_episode();
            self.trial_count += 1;
        }

        let smell = self.smell_gradient();

        Trial {
            input: smell.to_vec(),
            expected: None, // Continuous task, no single "correct" answer
            metadata: TrialMetadata {
                index: self.trial_count,
                target: Some((self.food_x as f32, self.food_y as f32)),
                ..Default::default()
            },
        }
    }

    fn evaluate(&mut self, output: &[f32], _trial: &Trial) -> Evaluation {
        let prev_dist = self.distance_to_food();
        self.apply_movement(output);
        let new_dist = self.distance_to_food();

        let reached = self.reached_food();
        let timeout = self.steps >= MAX_STEPS;

        // Reward shaping: reward for getting closer, big reward for reaching
        let reward = if reached {
            5.0 // Big reward for finding food
        } else if timeout {
            -1.0 // Penalty for timeout
        } else {
            (prev_dist - new_dist) * 0.1 // Small reward for progress
        };

        // Performance metric: efficiency (lower steps = better)
        let efficiency = if reached {
            1.0 - (self.steps as f32 / self.baseline_steps).min(1.0)
        } else {
            0.0
        };

        let eval = Evaluation {
            reward,
            correct: reached,
            error: new_dist / WORLD_SIZE as f32,
            metrics: EvaluationMetrics {
                accuracy: Some(efficiency),
                distance: Some(new_dist),
                steps: Some(self.steps),
                ..Default::default()
            },
        };

        if reached || timeout {
            self.metrics.update(&eval);
        }

        eval
    }

    fn metrics(&self) -> &TaskMetrics {
        &self.metrics
    }

    fn baseline_performance(&self) -> f32 {
        0.0 // Random walk rarely reaches food efficiently
    }
}
