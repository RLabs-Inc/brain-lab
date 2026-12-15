//! Token encoding strategies for mapping text characters to neuron indices.
//!
//! Three modes capture the insight from Session 27: meaning lives in synapses,
//! not neuron identity. Contiguous is the baseline, Scrambled removes positional
//! bias, and Synapse adds noise so the network MUST learn through connections.

/// Encoding strategy for text tokens.
#[derive(Debug, Clone, PartialEq)]
pub enum TokenEncoding {
    /// Sequential neuron blocks per token: token i → neurons [i*npt .. (i+1)*npt].
    Contiguous,
    /// Random scattered neurons per token, deterministic for a given seed.
    Scrambled,
    /// Scrambled base + noise injection — meaning must live in synapses.
    Synapse { noise_level: f32 },
}

impl std::fmt::Display for TokenEncoding {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            TokenEncoding::Contiguous => write!(f, "contiguous"),
            TokenEncoding::Scrambled => write!(f, "scrambled"),
            TokenEncoding::Synapse { noise_level } => write!(f, "synapse(noise={noise_level:.2})"),
        }
    }
}

/// How noise varies across training epochs.
///
/// Returns a multiplier (0.0 to 1.0) via `effective_noise(progress)`.
/// Caller applies: `actual_noise = base_noise * schedule.effective_noise(progress)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NoiseSchedule {
    /// Full noise at all times: multiplier = 1.0.
    Constant,
    /// Ramps 0 → 1 over first 25% of training, then stays at 1.
    Warmup,
    /// Stays at 1 for first 75%, then ramps 1 → 0 over last 25%.
    Cooldown,
    /// Bell curve: 0 → 1 → 0 using sin(π * progress).
    Curriculum,
}

impl NoiseSchedule {
    /// Compute the noise multiplier at a given training progress (0.0 to 1.0).
    ///
    /// Returns a value in [0.0, 1.0] that should be multiplied by the base noise.
    pub fn effective_noise(&self, progress: f32) -> f32 {
        let p = progress.clamp(0.0, 1.0);
        match self {
            NoiseSchedule::Constant => 1.0,
            NoiseSchedule::Warmup => {
                if p < 0.25 {
                    p / 0.25 // linear ramp 0 → 1 over [0, 0.25]
                } else {
                    1.0
                }
            }
            NoiseSchedule::Cooldown => {
                if p > 0.75 {
                    (1.0 - p) / 0.25 // linear ramp 1 → 0 over [0.75, 1.0]
                } else {
                    1.0
                }
            }
            NoiseSchedule::Curriculum => {
                // Smooth bell: sin(π * progress)
                (std::f32::consts::PI * p).sin()
            }
        }
    }
}

impl std::fmt::Display for NoiseSchedule {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            NoiseSchedule::Constant => write!(f, "constant"),
            NoiseSchedule::Warmup => write!(f, "warmup"),
            NoiseSchedule::Cooldown => write!(f, "cooldown"),
            NoiseSchedule::Curriculum => write!(f, "curriculum"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_encoding_display() {
        assert_eq!(TokenEncoding::Contiguous.to_string(), "contiguous");
        assert_eq!(TokenEncoding::Scrambled.to_string(), "scrambled");
        assert_eq!(
            TokenEncoding::Synapse { noise_level: 0.3 }.to_string(),
            "synapse(noise=0.30)"
        );
    }

    #[test]
    fn token_encoding_equality() {
        assert_eq!(TokenEncoding::Contiguous, TokenEncoding::Contiguous);
        assert_eq!(TokenEncoding::Scrambled, TokenEncoding::Scrambled);
        assert_ne!(TokenEncoding::Contiguous, TokenEncoding::Scrambled);
        assert_eq!(
            TokenEncoding::Synapse { noise_level: 0.5 },
            TokenEncoding::Synapse { noise_level: 0.5 }
        );
    }

    #[test]
    fn noise_schedule_constant_returns_one_at_all_progress() {
        let schedule = NoiseSchedule::Constant;
        for &p in &[0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0] {
            assert!((schedule.effective_noise(p) - 1.0).abs() < 1e-6,
                "Constant should return 1.0 at progress={p}, got {}", schedule.effective_noise(p));
        }
    }

    #[test]
    fn noise_schedule_warmup_ramps_from_zero_to_base() {
        let schedule = NoiseSchedule::Warmup;
        // At start: 0
        assert!((schedule.effective_noise(0.0)).abs() < 1e-6);
        // At 12.5%: half ramp
        assert!((schedule.effective_noise(0.125) - 0.5).abs() < 1e-6);
        // At 25%: full
        assert!((schedule.effective_noise(0.25) - 1.0).abs() < 1e-6);
        // Past warmup: stays at 1
        assert!((schedule.effective_noise(0.5) - 1.0).abs() < 1e-6);
        assert!((schedule.effective_noise(1.0) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn noise_schedule_cooldown_ramps_from_base_to_zero() {
        let schedule = NoiseSchedule::Cooldown;
        // Before cooldown: full
        assert!((schedule.effective_noise(0.0) - 1.0).abs() < 1e-6);
        assert!((schedule.effective_noise(0.5) - 1.0).abs() < 1e-6);
        assert!((schedule.effective_noise(0.75) - 1.0).abs() < 1e-6);
        // At 87.5%: half ramp down
        assert!((schedule.effective_noise(0.875) - 0.5).abs() < 1e-6);
        // At 100%: zero
        assert!((schedule.effective_noise(1.0)).abs() < 1e-6);
    }

    #[test]
    fn noise_schedule_curriculum_is_bell_shaped() {
        let schedule = NoiseSchedule::Curriculum;
        // At start: 0
        assert!((schedule.effective_noise(0.0)).abs() < 1e-6);
        // At 50%: peak (sin(π/2) = 1.0)
        assert!((schedule.effective_noise(0.5) - 1.0).abs() < 1e-6);
        // At end: 0
        assert!((schedule.effective_noise(1.0)).abs() < 1e-6);
        // Symmetric: 25% ≈ 75%
        let q1 = schedule.effective_noise(0.25);
        let q3 = schedule.effective_noise(0.75);
        assert!((q1 - q3).abs() < 1e-6, "Curriculum should be symmetric");
        // Monotonic ramp up in first half
        assert!(schedule.effective_noise(0.1) < schedule.effective_noise(0.3));
        assert!(schedule.effective_noise(0.3) < schedule.effective_noise(0.5));
    }

    #[test]
    fn noise_schedule_display() {
        assert_eq!(NoiseSchedule::Constant.to_string(), "constant");
        assert_eq!(NoiseSchedule::Warmup.to_string(), "warmup");
        assert_eq!(NoiseSchedule::Cooldown.to_string(), "cooldown");
        assert_eq!(NoiseSchedule::Curriculum.to_string(), "curriculum");
    }

    #[test]
    fn noise_schedule_clamps_out_of_range_progress() {
        let schedule = NoiseSchedule::Warmup;
        // Negative progress clamps to 0
        assert!((schedule.effective_noise(-0.5)).abs() < 1e-6);
        // Progress > 1.0 clamps to 1.0
        assert!((schedule.effective_noise(1.5) - 1.0).abs() < 1e-6);
    }
}
