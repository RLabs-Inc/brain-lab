//! Session F Tests: Token Encoding — Core Modes
//!
//! Tests the three encoding strategies (Contiguous, Scrambled, Synapse) for
//! mapping text characters to neuron indices. Verifies deterministic patterns,
//! non-overlapping blocks, seed reproducibility, and noise injection.

use brain_core::TokenEncoding;
use brain_gpu::TokenEncoder;
use std::collections::HashSet;

const TEST_TEXT: &str = "the cat";
const IO_SIZE: usize = 200;
const SEED: u64 = 42;

// ── Contiguous encoding ──────────────────────────────────────────

#[test]
fn contiguous_produces_sequential_blocks() {
    let mut enc = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Contiguous, SEED);
    let vocab = enc.vocabulary();

    // Each token gets a contiguous block of neurons_per_token neurons
    for (i, &ch) in vocab.iter().enumerate() {
        let indices = enc.encode(ch).unwrap();
        let npt = enc.neurons_per_token();
        let expected_start = (i * npt) as u32;
        let expected: Vec<u32> = (expected_start..expected_start + npt as u32).collect();
        assert_eq!(indices, expected, "token '{ch}' should start at {expected_start}");
    }
}

#[test]
fn contiguous_blocks_do_not_overlap() {
    let mut enc = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Contiguous, SEED);
    let vocab = enc.vocabulary();

    let mut all_indices = HashSet::new();
    for &ch in &vocab {
        let indices = enc.encode(ch).unwrap();
        for &idx in &indices {
            assert!(all_indices.insert(idx), "neuron {idx} used by multiple tokens");
        }
    }
}

// ── Scrambled encoding ───────────────────────────────────────────

#[test]
fn scrambled_same_seed_same_pattern() {
    let mut enc1 = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Scrambled, SEED);
    let mut enc2 = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Scrambled, SEED);

    for ch in TEST_TEXT.chars().collect::<HashSet<_>>() {
        let p1 = enc1.encode(ch).unwrap();
        let p2 = enc2.encode(ch).unwrap();
        assert_eq!(p1, p2, "same seed should produce same pattern for '{ch}'");
    }
}

#[test]
fn scrambled_different_seed_different_pattern() {
    let mut enc1 = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Scrambled, 42);
    let mut enc2 = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Scrambled, 99);

    // At least one character should have a different pattern
    let mut any_different = false;
    for ch in TEST_TEXT.chars().collect::<HashSet<_>>() {
        let p1 = enc1.encode(ch).unwrap();
        let p2 = enc2.encode(ch).unwrap();
        if p1 != p2 {
            any_different = true;
            break;
        }
    }
    assert!(any_different, "different seeds should produce different patterns");
}

#[test]
fn scrambled_not_sequential() {
    let mut enc = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Scrambled, SEED);
    let vocab = enc.vocabulary();

    // Scrambled patterns should NOT be sequential blocks
    let mut any_non_sequential = false;
    for &ch in &vocab {
        let indices = enc.encode(ch).unwrap();
        if indices.len() > 1 {
            // Check if indices form a contiguous range
            let mut sorted = indices.clone();
            sorted.sort();
            let is_contiguous = sorted.windows(2).all(|w| w[1] == w[0] + 1);
            if !is_contiguous {
                any_non_sequential = true;
                break;
            }
        }
    }
    assert!(any_non_sequential, "scrambled should scatter neurons randomly");
}

// ── Synapse encoding ─────────────────────────────────────────────

#[test]
fn synapse_each_call_differs() {
    let mut enc = TokenEncoder::new(
        TEST_TEXT,
        IO_SIZE,
        TokenEncoding::Synapse { noise_level: 0.3 },
        SEED,
    );

    let first = enc.encode('t').unwrap();
    let second = enc.encode('t').unwrap();

    // With noise, consecutive calls should produce different patterns
    assert_ne!(first, second, "synapse encoding should inject noise each call");
}

#[test]
fn synapse_noise_preserves_base_overlap() {
    let noise = 0.3;
    let mut enc = TokenEncoder::new(
        TEST_TEXT,
        IO_SIZE,
        TokenEncoding::Synapse { noise_level: noise },
        SEED,
    );

    let base = enc.get_base('t').unwrap().clone();
    let base_set: HashSet<u32> = base.iter().copied().collect();

    // Generate several noisy variants, check that base neurons are mostly preserved
    let trials = 10;
    let mut total_overlap = 0usize;
    for _ in 0..trials {
        let noisy = enc.encode('t').unwrap();
        let noisy_set: HashSet<u32> = noisy.iter().copied().collect();
        let overlap = base_set.intersection(&noisy_set).count();
        total_overlap += overlap;
    }

    let avg_overlap = total_overlap as f32 / trials as f32;
    let expected_kept = enc.neurons_per_token() as f32 * (1.0 - noise);

    // Average overlap should be close to the expected kept fraction
    assert!(
        avg_overlap >= expected_kept * 0.7, // Allow some variance
        "avg overlap {avg_overlap} too low, expected ~{expected_kept}"
    );
}

// ── encode returns correct count ─────────────────────────────────

#[test]
fn encode_returns_correct_count_contiguous() {
    let mut enc = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Contiguous, SEED);
    let npt = enc.neurons_per_token();

    for ch in TEST_TEXT.chars().collect::<HashSet<_>>() {
        let indices = enc.encode(ch).unwrap();
        assert_eq!(
            indices.len(),
            npt,
            "contiguous encode for '{ch}' should return {npt} indices"
        );
    }
}

#[test]
fn encode_returns_correct_count_synapse() {
    let mut enc = TokenEncoder::new(
        TEST_TEXT,
        IO_SIZE,
        TokenEncoding::Synapse { noise_level: 0.5 },
        SEED,
    );
    let npt = enc.neurons_per_token();

    for _ in 0..5 {
        let indices = enc.encode('c').unwrap();
        assert_eq!(
            indices.len(),
            npt,
            "synapse encode should always return {npt} indices"
        );
    }
}

// ── Unknown token returns None ───────────────────────────────────

#[test]
fn encode_unknown_token_returns_none() {
    let mut enc = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Contiguous, SEED);
    assert!(enc.encode('z').is_none(), "unknown character should return None");
}

// ── Vocabulary and metadata ──────────────────────────────────────

#[test]
fn vocab_size_matches_unique_chars() {
    let enc = TokenEncoder::new(TEST_TEXT, IO_SIZE, TokenEncoding::Scrambled, SEED);
    let unique: HashSet<char> = TEST_TEXT.chars().collect();
    assert_eq!(enc.vocab_size(), unique.len());
}
