//! Session G Tests: Token Encoding — Noise + Prediction
//!
//! Tests noise scheduling, trace-based prediction scoring, token overlap
//! measurement, and configurable neurons-per-token density.

use brain_core::{NoiseSchedule, TokenEncoding};
use brain_gpu::TokenEncoder;
use std::collections::HashSet;

const TEST_TEXT: &str = "the cat";
const IO_SIZE: usize = 200;
const SEED: u64 = 42;

// ── predict_from_traces ─────────────────────────────────────────

#[test]
fn predict_from_traces_sorted_descending() {
    let enc = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Contiguous, SEED);
    // Create trace array with strong signal on 't' neurons, weaker elsewhere
    let mut traces = vec![0.0f32; IO_SIZE];
    // 't' is in the sorted vocab — set its neurons high
    if let Some(base_t) = enc.get_base('t') {
        for &idx in base_t {
            traces[idx as usize] = 1.0;
        }
    }
    // Set 'c' neurons to moderate
    if let Some(base_c) = enc.get_base('c') {
        for &idx in base_c {
            traces[idx as usize] = 0.5;
        }
    }

    let predictions = enc.predict_from_traces(&traces);

    // Should be sorted descending by score
    for pair in predictions.windows(2) {
        assert!(
            pair[0].1 >= pair[1].1,
            "predictions not sorted: ({}, {}) before ({}, {})",
            pair[0].0, pair[0].1, pair[1].0, pair[1].1
        );
    }

    // 't' should be first (highest score)
    assert_eq!(predictions[0].0, 't', "expected 't' as top prediction");
    assert!((predictions[0].1 - 1.0).abs() < 1e-6, "expected score ~1.0 for 't'");
}

#[test]
fn predict_from_traces_zero_traces_equal_scores() {
    let enc = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Contiguous, SEED);
    let traces = vec![0.0f32; IO_SIZE];

    let predictions = enc.predict_from_traces(&traces);

    // All scores should be 0
    for &(ch, score) in &predictions {
        assert!(
            score.abs() < 1e-6,
            "zero traces should give zero score, got {score} for '{ch}'"
        );
    }
    // Should have one entry per vocab character
    assert_eq!(predictions.len(), enc.vocab_size());
}

// ── token_overlap ───────────────────────────────────────────────

#[test]
fn token_overlap_same_token_is_one() {
    let enc = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Contiguous, SEED);

    for ch in TEST_TEXT.chars().collect::<HashSet<_>>() {
        let overlap = enc.token_overlap(ch, ch).unwrap();
        assert!(
            (overlap - 1.0).abs() < 1e-6,
            "self-overlap for '{ch}' should be 1.0, got {overlap}"
        );
    }
}

#[test]
fn token_overlap_disjoint_contiguous_is_zero() {
    let enc = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Contiguous, SEED);

    // Contiguous encoding gives non-overlapping blocks
    let vocab = enc.vocabulary();
    if vocab.len() >= 2 {
        let overlap = enc.token_overlap(vocab[0], vocab[1]).unwrap();
        assert!(
            overlap.abs() < 1e-6,
            "contiguous tokens should have zero overlap, got {overlap}"
        );
    }
}

// ── token_density override ──────────────────────────────────────

#[test]
fn with_density_overrides_neurons_per_token() {
    let custom_npt = 10;
    let mut enc = TokenEncoder::with_density(TEST_TEXT, IO_SIZE, custom_npt, TokenEncoding::Contiguous, SEED);

    assert_eq!(enc.neurons_per_token(), custom_npt);

    // Encoding should still work and return the custom count
    let indices = enc.encode('t').unwrap();
    assert_eq!(indices.len(), custom_npt);
}

#[test]
fn with_density_scrambled_works() {
    let custom_npt = 15;
    let mut enc = TokenEncoder::with_density(TEST_TEXT, IO_SIZE, custom_npt, TokenEncoding::Scrambled, SEED);

    assert_eq!(enc.neurons_per_token(), custom_npt);

    // All indices should be within IO range
    let indices = enc.encode('h').unwrap();
    assert_eq!(indices.len(), custom_npt);
    for &idx in &indices {
        assert!((idx as usize) < IO_SIZE, "index {idx} out of range");
    }
}

// ── NoiseSchedule integration with TokenEncoder ─────────────────

#[test]
fn noise_schedule_modulates_encoding() {
    let base_noise = 0.5;
    let mut enc = TokenEncoder::new(
        TEST_TEXT,
        IO_SIZE,
        TokenEncoding::Synapse { noise_level: base_noise },
        SEED,
    );

    let base = enc.get_base('t').unwrap().clone();
    let base_set: HashSet<u32> = base.iter().copied().collect();

    // Warmup at progress=0 → effective_noise=0 → no noise → exact base
    let warmup = NoiseSchedule::Warmup;
    let effective = warmup.effective_noise(0.0);
    assert!(effective.abs() < 1e-6, "warmup at 0 should give zero noise");

    // encode_with_noise(0.0) should return exact base
    let encoded = enc.encode_with_noise('t', base_noise * effective).unwrap();
    let encoded_set: HashSet<u32> = encoded.iter().copied().collect();
    // With zero noise, we expect the base pattern (encode_with_noise bypasses noise for non-Synapse,
    // but for Synapse with noise=0, it should return base)
    // Actually encode_with_noise checks noise <= 0.0 and returns base
    assert_eq!(
        encoded_set, base_set,
        "zero effective noise should return exact base pattern"
    );
}

#[test]
fn token_overlap_unknown_returns_none() {
    let enc = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Contiguous, SEED);
    assert!(enc.token_overlap('z', 't').is_none());
    assert!(enc.token_overlap('t', 'z').is_none());
}
