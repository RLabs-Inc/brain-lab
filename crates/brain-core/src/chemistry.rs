//! Multi-chemical neuromodulation system
//!
//! Four neuromodulators shape plasticity differently:
//! - Dopamine: "Was that good?" — reward prediction error
//! - Norepinephrine: "What's that?!" — novelty/salience amplifier
//! - Acetylcholine: "Remember this" — learning gate (on/off)
//! - Serotonin: "I'm satisfied" — dampens learning when content
//!
//! Discovery (Session 22): Multi-chemical doesn't outperform single dopamine
//! at 4K neurons, just as fly brains (100K) have simple reward while mouse
//! brains (71M) have rich neuromodulation. They co-evolved.

/// Four-chemical neuromodulation system
#[derive(Debug, Clone, Copy)]
pub struct Neurochemistry {
    /// Reward signal (-1.0 to +1.0)
    pub dopamine: f32,
    /// Novelty/salience (0.0 to 1.0)
    pub norepinephrine: f32,
    /// Learning gate (0.0 to 1.0)
    pub acetylcholine: f32,
    /// Satisfaction (0.0 to 1.0)
    pub serotonin: f32,
}

impl Neurochemistry {
    /// Pure reward signal — dopamine only
    pub fn reward(magnitude: f32) -> Self {
        Self {
            dopamine: magnitude.clamp(-1.0, 1.0),
            norepinephrine: 0.0,
            acetylcholine: 0.8,
            serotonin: 0.0,
        }
    }

    /// Novel/surprising event — high norepinephrine amplifies learning
    pub fn novel(reward: f32, surprise: f32) -> Self {
        Self {
            dopamine: reward.clamp(-1.0, 1.0),
            norepinephrine: surprise.clamp(0.0, 1.0),
            acetylcholine: 1.0,
            serotonin: 0.0,
        }
    }

    /// Routine/expected event — moderate learning, some satisfaction
    pub fn routine(reward: f32) -> Self {
        Self {
            dopamine: reward.clamp(-1.0, 1.0),
            norepinephrine: 0.0,
            acetylcholine: 0.3,
            serotonin: 0.5,
        }
    }

    /// Important memory — max acetylcholine gates learning on
    pub fn memorize(reward: f32) -> Self {
        Self {
            dopamine: reward.clamp(-1.0, 1.0),
            norepinephrine: 0.5,
            acetylcholine: 1.0,
            serotonin: 0.0,
        }
    }

    /// No modulation — all zeros
    pub fn none() -> Self {
        Self {
            dopamine: 0.0,
            norepinephrine: 0.0,
            acetylcholine: 0.0,
            serotonin: 0.0,
        }
    }
}

impl Default for Neurochemistry {
    fn default() -> Self {
        Self::none()
    }
}

/// Per-group chemical scaling profile.
///
/// Each synapse group has a different biological role (encoding, prediction, etc.)
/// and responds to neuromodulators differently. The profile scales the global
/// Neurochemistry signal before it reaches the kernel.
#[derive(Debug, Clone, Copy)]
pub struct ChemicalProfile {
    pub dopamine_scale: f32,
    pub ne_scale: f32,
    pub ach_scale: f32,
    pub serotonin_scale: f32,
}

impl ChemicalProfile {
    /// Input encoding pathways — high acetylcholine (attention/gating)
    pub fn input_encoding() -> Self {
        Self {
            dopamine_scale: 0.3,
            ne_scale: 0.5,
            ach_scale: 1.0,
            serotonin_scale: 0.2,
        }
    }

    /// Prediction/output pathways — full dopamine (reward accuracy)
    pub fn prediction() -> Self {
        Self {
            dopamine_scale: 1.0,
            ne_scale: 0.5,
            ach_scale: 0.8,
            serotonin_scale: 0.5,
        }
    }

    /// Recurrent/context pathways — high norepinephrine (salience/maintenance)
    pub fn recurrent() -> Self {
        Self {
            dopamine_scale: 0.5,
            ne_scale: 1.0,
            ach_scale: 0.6,
            serotonin_scale: 0.3,
        }
    }

    /// Neutral profile — equal sensitivity to all chemicals.
    ///
    /// Used in free mode so the network can discover its own chemical
    /// specialization through drift, rather than starting from preset biases.
    pub fn neutral() -> Self {
        Self {
            dopamine_scale: 0.5,
            ne_scale: 0.5,
            ach_scale: 0.5,
            serotonin_scale: 0.5,
        }
    }

    /// Feedback pathways — moderate across all chemicals
    pub fn feedback() -> Self {
        Self {
            dopamine_scale: 0.7,
            ne_scale: 0.7,
            ach_scale: 0.5,
            serotonin_scale: 0.5,
        }
    }

    /// Apply this profile to a global Neurochemistry signal.
    ///
    /// Scales each chemical by the profile's factor, preserving dopamine sign.
    pub fn apply(&self, chemicals: &Neurochemistry) -> Neurochemistry {
        Neurochemistry {
            dopamine: chemicals.dopamine * self.dopamine_scale,
            norepinephrine: (chemicals.norepinephrine * self.ne_scale).clamp(0.0, 1.0),
            acetylcholine: (chemicals.acetylcholine * self.ach_scale).clamp(0.0, 1.0),
            serotonin: (chemicals.serotonin * self.serotonin_scale).clamp(0.0, 1.0),
        }
    }
}

impl Default for ChemicalProfile {
    fn default() -> Self {
        Self {
            dopamine_scale: 1.0,
            ne_scale: 1.0,
            ach_scale: 1.0,
            serotonin_scale: 1.0,
        }
    }
}

/// TD Prediction Error state for smart dopamine signals.
///
/// Instead of using raw measurement differential as reward, compute:
///   td_error = actual_diff - expected_reward
///
/// This focuses learning on SURPRISES:
/// - Expected correct prediction -> td_error ~ 0 -> no learning
/// - Surprising correct prediction -> td_error > 0 -> strong learning
/// - Expected failure -> td_error ~ 0 -> no learning
/// - Surprising failure -> td_error < 0 -> unlearn
#[derive(Debug, Clone)]
pub struct TdState {
    /// Running average of actual differential (exponential moving average)
    pub expected_reward: f32,
    /// Learning rate for expected reward update (0-1)
    pub alpha: f32,
    /// Threshold below which |td_error| is considered "not surprising" (default: 0.1)
    pub surprise_threshold: f32,
    /// Minimum expected_reward for satisfaction/serotonin response (default: 0.3)
    pub satisfaction_floor: f32,
}

impl TdState {
    /// Create a new TD state with specified learning rate and default thresholds.
    pub fn new(alpha: f32) -> Self {
        Self {
            expected_reward: 0.0,
            alpha,
            surprise_threshold: 0.1,
            satisfaction_floor: 0.3,
        }
    }

    /// Compute TD prediction error: actual_diff - expected_reward.
    ///
    /// Positive = better than expected (positive surprise)
    /// Negative = worse than expected (negative surprise)
    /// Zero = as expected (no learning signal)
    pub fn td_error(&self, actual_diff: f32) -> f32 {
        actual_diff - self.expected_reward
    }

    /// Update expected reward with exponential moving average.
    ///
    /// expected = expected * (1 - alpha) + actual * alpha
    pub fn update_expected(&mut self, actual_diff: f32) {
        self.expected_reward = self.expected_reward * (1.0 - self.alpha) + actual_diff * self.alpha;
    }

    /// Convert a measurement differential into a Neurochemistry cocktail.
    ///
    /// Computes TD error, updates the expected reward baseline, then maps:
    /// - Dopamine: clamped TD error [-1, +1] (reward prediction error)
    /// - NE: linear ramp from surprise threshold, high when |td_error| > 0.1
    /// - ACh: 1.0 during learning phase, 0.0 during testing
    /// - Serotonin: high when expected_reward > 0.3 AND |td_error| < 0.1
    pub fn reward_from_td_error(
        &mut self,
        actual_diff: f32,
        learning_phase: bool,
    ) -> Neurochemistry {
        let error = self.td_error(actual_diff);
        self.update_expected(actual_diff);

        let dopamine = error.clamp(-1.0, 1.0);

        // Surprise: linear ramp from threshold to 1.0
        let ne = ((error.abs() - self.surprise_threshold).max(0.0)
            / (1.0 - self.surprise_threshold).max(0.001))
            .min(1.0);

        // Learning gate: on during training, off during testing
        let ach = if learning_phase { 1.0 } else { 0.0 };

        // Satisfaction: high expected reward + low surprise = contentment
        let serotonin = if self.expected_reward > self.satisfaction_floor
            && error.abs() < self.surprise_threshold
        {
            self.expected_reward.clamp(0.0, 1.0)
        } else {
            0.0
        };

        Neurochemistry {
            dopamine,
            norepinephrine: ne,
            acetylcholine: ach,
            serotonin,
        }
    }
}

impl Default for TdState {
    fn default() -> Self {
        Self::new(0.02)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reward_sets_dopamine_and_ach() {
        let c = Neurochemistry::reward(0.5);
        assert_eq!(c.dopamine, 0.5);
        assert_eq!(c.norepinephrine, 0.0);
        assert!(c.acetylcholine > 0.0, "reward should enable learning gate");
        assert_eq!(c.serotonin, 0.0);
    }

    #[test]
    fn novel_has_high_norepinephrine() {
        let c = Neurochemistry::novel(0.5, 0.9);
        assert_eq!(c.dopamine, 0.5);
        assert_eq!(c.norepinephrine, 0.9);
        assert_eq!(c.acetylcholine, 1.0);
    }

    #[test]
    fn routine_has_satisfaction() {
        let c = Neurochemistry::routine(0.3);
        assert_eq!(c.dopamine, 0.3);
        assert!(c.serotonin > 0.0, "routine should have satisfaction");
        assert!(c.acetylcholine < 1.0, "routine should have lower learning gate");
    }

    #[test]
    fn memorize_maxes_learning_gate() {
        let c = Neurochemistry::memorize(1.0);
        assert_eq!(c.acetylcholine, 1.0);
        assert!(c.norepinephrine > 0.0, "memorize should boost salience");
    }

    #[test]
    fn dopamine_clamped_to_range() {
        let c = Neurochemistry::reward(5.0);
        assert_eq!(c.dopamine, 1.0);
        let c = Neurochemistry::reward(-5.0);
        assert_eq!(c.dopamine, -1.0);
    }

    #[test]
    fn none_is_all_zeros() {
        let c = Neurochemistry::none();
        assert_eq!(c.dopamine, 0.0);
        assert_eq!(c.norepinephrine, 0.0);
        assert_eq!(c.acetylcholine, 0.0);
        assert_eq!(c.serotonin, 0.0);
    }

    #[test]
    fn default_is_none() {
        let c = Neurochemistry::default();
        assert_eq!(c.dopamine, 0.0);
        assert_eq!(c.acetylcholine, 0.0);
    }

    #[test]
    fn input_encoding_profile_has_high_ach() {
        let p = ChemicalProfile::input_encoding();
        assert_eq!(p.ach_scale, 1.0);
        assert!(p.dopamine_scale < p.ach_scale, "input encoding should prioritize ACh over DA");
    }

    #[test]
    fn prediction_profile_has_full_dopamine() {
        let p = ChemicalProfile::prediction();
        assert_eq!(p.dopamine_scale, 1.0);
    }

    #[test]
    fn recurrent_profile_has_high_ne() {
        let p = ChemicalProfile::recurrent();
        assert_eq!(p.ne_scale, 1.0);
        assert!(p.ne_scale > p.dopamine_scale, "recurrent should prioritize NE over DA");
    }

    #[test]
    fn neutral_profile_all_half() {
        let p = ChemicalProfile::neutral();
        assert_eq!(p.dopamine_scale, 0.5);
        assert_eq!(p.ne_scale, 0.5);
        assert_eq!(p.ach_scale, 0.5);
        assert_eq!(p.serotonin_scale, 0.5);
    }

    #[test]
    fn profile_apply_scales_chemicals() {
        let chemicals = Neurochemistry::novel(0.8, 0.9);
        let profile = ChemicalProfile::input_encoding();
        let scaled = profile.apply(&chemicals);

        assert!((scaled.dopamine - 0.8 * 0.3).abs() < 1e-6);
        assert!((scaled.norepinephrine - 0.9 * 0.5).abs() < 1e-6);
        assert!((scaled.acetylcholine - 1.0 * 1.0).abs() < 1e-6);
    }

    #[test]
    fn profile_apply_clamps_to_range() {
        let chemicals = Neurochemistry {
            dopamine: 1.0,
            norepinephrine: 1.0,
            acetylcholine: 1.0,
            serotonin: 1.0,
        };
        // Default profile (all 1.0) should pass through
        let profile = ChemicalProfile::default();
        let scaled = profile.apply(&chemicals);
        assert!(scaled.norepinephrine <= 1.0);
        assert!(scaled.acetylcholine <= 1.0);
        assert!(scaled.serotonin <= 1.0);
    }

    #[test]
    fn default_profile_passes_through() {
        let chemicals = Neurochemistry::reward(0.5);
        let profile = ChemicalProfile::default();
        let scaled = profile.apply(&chemicals);
        assert!((scaled.dopamine - chemicals.dopamine).abs() < 1e-6);
        assert!((scaled.acetylcholine - chemicals.acetylcholine).abs() < 1e-6);
    }

    // --- TdState tests ---

    #[test]
    fn td_error_zero_for_expected_outcome() {
        let mut td = TdState::new(1.0); // alpha=1.0 so expected tracks instantly
        td.update_expected(0.5);
        // Now expected_reward = 0.5, actual = 0.5 → error = 0.0
        let error = td.td_error(0.5);
        assert!((error).abs() < 1e-6, "expected outcome should have zero TD error");
    }

    #[test]
    fn td_error_zero_at_initialization() {
        let td = TdState::default();
        // expected = 0.0, actual = 0.0 → error = 0.0
        let error = td.td_error(0.0);
        assert_eq!(error, 0.0);
    }

    #[test]
    fn td_error_positive_for_positive_surprise() {
        let td = TdState::default(); // expected = 0.0
        let error = td.td_error(0.8);
        assert!(error > 0.0, "better than expected should give positive error");
        assert!((error - 0.8).abs() < 1e-6, "error should be 0.8 - 0.0 = 0.8");
    }

    #[test]
    fn td_error_positive_when_exceeding_baseline() {
        let mut td = TdState::new(1.0);
        td.update_expected(0.3);
        let error = td.td_error(0.7);
        assert!(error > 0.0, "exceeding baseline should be positive surprise");
        assert!((error - 0.4).abs() < 1e-6, "error should be 0.7 - 0.3 = 0.4");
    }

    #[test]
    fn td_error_negative_for_negative_surprise() {
        let mut td = TdState::new(1.0);
        td.update_expected(0.5);
        let error = td.td_error(-0.3);
        assert!(error < 0.0, "worse than expected should give negative error");
        assert!((error - (-0.8)).abs() < 1e-6, "error should be -0.3 - 0.5 = -0.8");
    }

    #[test]
    fn expected_reward_converges_with_repeated_input() {
        let mut td = TdState::new(0.1);
        // Feed the same value 100 times — expected should converge to it
        for _ in 0..100 {
            td.update_expected(0.6);
        }
        assert!(
            (td.expected_reward - 0.6).abs() < 0.01,
            "expected should converge to 0.6, got {}",
            td.expected_reward
        );
    }

    #[test]
    fn expected_reward_converges_slowly_with_small_alpha() {
        let mut td = TdState::new(0.02);
        // After 10 updates, expected should be much less than target
        for _ in 0..10 {
            td.update_expected(1.0);
        }
        assert!(
            td.expected_reward < 0.5,
            "alpha=0.02 should converge slowly, got {} after 10 steps",
            td.expected_reward
        );
        // After 200 updates, should be close
        for _ in 0..200 {
            td.update_expected(1.0);
        }
        assert!(
            (td.expected_reward - 1.0).abs() < 0.05,
            "should converge after 210 steps, got {}",
            td.expected_reward
        );
    }

    #[test]
    fn reward_from_td_error_dopamine_clamped() {
        let mut td = TdState::default(); // expected = 0.0
        // Large positive surprise
        let chem = td.reward_from_td_error(5.0, true);
        assert_eq!(chem.dopamine, 1.0, "dopamine should be clamped to +1.0");
        // Large negative surprise (reset expected first)
        td.expected_reward = 5.0;
        let chem = td.reward_from_td_error(-5.0, true);
        assert_eq!(chem.dopamine, -1.0, "dopamine should be clamped to -1.0");
    }

    #[test]
    fn reward_from_td_error_ne_high_on_surprise() {
        let mut td = TdState::default();
        // Big surprise: actual=0.8, expected=0.0 → error=0.8
        let chem = td.reward_from_td_error(0.8, true);
        assert!(
            chem.norepinephrine > 0.5,
            "large TD error should produce high NE, got {}",
            chem.norepinephrine
        );
    }

    #[test]
    fn reward_from_td_error_ne_zero_when_expected() {
        let mut td = TdState::new(1.0);
        td.update_expected(0.5);
        // Tiny surprise: actual=0.55, expected=0.5 → error=0.05 < threshold
        let chem = td.reward_from_td_error(0.55, true);
        assert!(
            chem.norepinephrine < 0.01,
            "small TD error should produce near-zero NE, got {}",
            chem.norepinephrine
        );
    }

    #[test]
    fn reward_from_td_error_ach_learning_phase() {
        let mut td = TdState::default();
        let learn = td.reward_from_td_error(0.5, true);
        assert_eq!(learn.acetylcholine, 1.0, "learning phase should have ACh=1.0");
        let test = td.reward_from_td_error(0.5, false);
        assert_eq!(test.acetylcholine, 0.0, "testing phase should have ACh=0.0");
    }

    #[test]
    fn reward_from_td_error_serotonin_satisfaction() {
        let mut td = TdState::new(1.0);
        // Build up expected reward to 0.5
        td.update_expected(0.5);
        // Now deliver exactly expected: error ≈ 0, expected > 0.3 → satisfaction
        let chem = td.reward_from_td_error(0.5, true);
        assert!(
            chem.serotonin > 0.0,
            "expected=0.5 and error~0 should produce serotonin, got {}",
            chem.serotonin
        );
    }

    #[test]
    fn reward_from_td_error_no_serotonin_on_surprise() {
        let mut td = TdState::new(1.0);
        td.update_expected(0.5);
        // Big surprise: actual=1.0, expected=0.5 → error=0.5 → no satisfaction
        let chem = td.reward_from_td_error(1.0, true);
        assert_eq!(
            chem.serotonin, 0.0,
            "surprising outcome should have no serotonin"
        );
    }

    #[test]
    fn reward_from_td_error_no_serotonin_when_expected_low() {
        let mut td = TdState::default(); // expected = 0.0
        // Expected is low, even with zero error → no satisfaction
        let chem = td.reward_from_td_error(0.0, true);
        assert_eq!(
            chem.serotonin, 0.0,
            "low expected reward should have no serotonin"
        );
    }

    #[test]
    fn td_default_alpha_is_002() {
        let td = TdState::default();
        assert_eq!(td.alpha, 0.02);
        assert_eq!(td.expected_reward, 0.0);
        assert_eq!(td.surprise_threshold, 0.1);
        assert_eq!(td.satisfaction_floor, 0.3);
    }

    #[test]
    fn reward_from_td_error_updates_expected() {
        let mut td = TdState::new(0.5);
        assert_eq!(td.expected_reward, 0.0);
        td.reward_from_td_error(1.0, true);
        // After one call: expected = 0.0 * 0.5 + 1.0 * 0.5 = 0.5
        assert!((td.expected_reward - 0.5).abs() < 1e-6, "reward_from_td_error should update expected");
    }

    // --- Session F: Adaptive TD threshold tests ---

    #[test]
    fn td_defaults_produce_identical_behavior() {
        // Default thresholds (0.1, 0.3) should produce identical results
        // to what the old hardcoded constants produced
        let mut td_default = TdState::new(1.0);
        td_default.update_expected(0.5);

        // Below surprise threshold: NE should be 0
        let chem = td_default.reward_from_td_error(0.55, true);
        assert!(chem.norepinephrine < 0.01, "error=0.05 < threshold=0.1 should give NE~0");

        // Above satisfaction floor: serotonin should fire
        let mut td2 = TdState::new(1.0);
        td2.update_expected(0.5);
        let chem2 = td2.reward_from_td_error(0.5, true);
        assert!(chem2.serotonin > 0.0, "expected=0.5 > floor=0.3 with small error should give serotonin");
    }

    #[test]
    fn td_custom_surprise_threshold_changes_ne() {
        // Low surprise threshold: even small errors trigger NE
        let mut td_low = TdState::new(0.02);
        td_low.surprise_threshold = 0.01;

        let chem_low = td_low.reward_from_td_error(0.05, true);

        // High surprise threshold: same error does NOT trigger NE
        let mut td_high = TdState::new(0.02);
        td_high.surprise_threshold = 0.5;

        let chem_high = td_high.reward_from_td_error(0.05, true);

        assert!(
            chem_low.norepinephrine > chem_high.norepinephrine,
            "lower surprise threshold should produce higher NE for same error: low={} high={}",
            chem_low.norepinephrine, chem_high.norepinephrine
        );
    }

    #[test]
    fn td_custom_satisfaction_floor_changes_serotonin() {
        // Low floor: serotonin fires with modest expected reward
        let mut td_low = TdState::new(1.0);
        td_low.satisfaction_floor = 0.1;
        td_low.update_expected(0.2);
        let chem_low = td_low.reward_from_td_error(0.2, true);

        // High floor: same expected reward doesn't trigger serotonin
        let mut td_high = TdState::new(1.0);
        td_high.satisfaction_floor = 0.5;
        td_high.update_expected(0.2);
        let chem_high = td_high.reward_from_td_error(0.2, true);

        assert!(
            chem_low.serotonin > 0.0,
            "expected=0.2 > floor=0.1 should produce serotonin"
        );
        assert_eq!(
            chem_high.serotonin, 0.0,
            "expected=0.2 < floor=0.5 should NOT produce serotonin"
        );
    }
}
