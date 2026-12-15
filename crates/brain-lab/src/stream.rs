//! Character streaming and input injection for continuous brain simulation.
//!
//! `TextStream` wraps text and maps each character to a set of input zone
//! neuron indices. Two modes: `Neuron` (non-overlapping blocks) and `Synapse`
//! (overlapping random subsets where meaning lives in connection patterns).

use std::collections::HashMap;
use rand::prelude::*;
use rand::rngs::StdRng;

/// How characters map to input zone neurons.
#[derive(Debug, Clone, PartialEq)]
pub enum TokenMode {
    /// Each char activates a fixed, non-overlapping subset of input neurons.
    /// Network self-organizes internal representations.
    Neuron,

    /// All chars use overlapping input neurons.
    /// Meaning stored in synapse patterns, not neuron identity.
    Synapse { overlap: f32 },
}

impl TokenMode {
    pub fn is_neuron(&self) -> bool {
        matches!(self, TokenMode::Neuron)
    }
}

/// Streams text characters and provides input zone neuron mappings.
pub struct TextStream {
    text: Vec<char>,
    position: usize,
    vocab: Vec<char>,
    char_patterns: HashMap<char, Vec<u32>>,
    input_zone_size: usize,
    neurons_per_char: usize,
    mode: TokenMode,
}

impl TextStream {
    /// Create a new text stream.
    ///
    /// - `text`: the source text to stream through
    /// - `input_zone_size`: total neurons in the input zone
    /// - `mode`: how characters map to neurons
    /// - `seed`: RNG seed for deterministic synapse-mode patterns
    ///
    /// # Panics
    /// Panics if text is empty, input_zone_size is 0, or input zone is too
    /// small for the vocabulary.
    pub fn new(text: &str, input_zone_size: usize, mode: TokenMode, seed: u64) -> Self {
        assert!(!text.is_empty(), "text must not be empty");
        assert!(input_zone_size > 0, "input_zone_size must be > 0");

        let text_chars: Vec<char> = text.chars().collect();

        // Build sorted vocabulary (deterministic order)
        let mut vocab: Vec<char> = text_chars.iter().copied().collect::<std::collections::BTreeSet<_>>().into_iter().collect();
        vocab.sort();

        let vocab_size = vocab.len();
        assert!(vocab_size > 0, "vocabulary must not be empty");

        let char_patterns = match &mode {
            TokenMode::Neuron => {
                let neurons_per_char = input_zone_size / vocab_size;
                assert!(neurons_per_char > 0,
                    "input_zone_size ({input_zone_size}) too small for vocab ({vocab_size})");
                Self::build_neuron_patterns(&vocab, neurons_per_char)
            }
            TokenMode::Synapse { overlap } => {
                assert!((0.0..=1.0).contains(overlap),
                    "overlap must be in [0.0, 1.0], got {overlap}");
                // In synapse mode, each char activates `neurons_per_char` neurons
                // chosen randomly. Overlap controls expected intersection.
                // neurons_per_char = overlap * input_zone_size wouldn't make sense
                // at overlap=0. Instead: each char gets input_zone_size/vocab_size
                // neurons, but chosen from the FULL input zone with random overlap.
                // Actually per spec: "random 500 of 1000 neurons" with overlap=0.5
                // means each char activates overlap * input_zone_size neurons.
                // But at overlap=0, that's 0 neurons. The spec example shows
                // overlap=0.5 with 500/1000 — so neurons_per_char = overlap * zone_size.
                // For overlap close to 0, we still need some neurons. Let's use the
                // spec literally: overlap fraction of input_zone_size, min 1.
                let npc = (((*overlap) * input_zone_size as f32).round() as usize).max(1);
                Self::build_synapse_patterns(&vocab, input_zone_size, npc, seed)
            }
        };

        let neurons_per_char = char_patterns[&vocab[0]].len();

        Self {
            text: text_chars,
            position: 0,
            vocab,
            char_patterns,
            input_zone_size,
            neurons_per_char,
            mode,
        }
    }

    /// Build non-overlapping contiguous neuron blocks per character.
    fn build_neuron_patterns(vocab: &[char], neurons_per_char: usize) -> HashMap<char, Vec<u32>> {
        let mut patterns = HashMap::new();
        for (i, &ch) in vocab.iter().enumerate() {
            let start = (i * neurons_per_char) as u32;
            let indices: Vec<u32> = (start..start + neurons_per_char as u32).collect();
            patterns.insert(ch, indices);
        }
        patterns
    }

    /// Build overlapping random subsets per character.
    fn build_synapse_patterns(
        vocab: &[char],
        input_zone_size: usize,
        neurons_per_char: usize,
        seed: u64,
    ) -> HashMap<char, Vec<u32>> {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut patterns = HashMap::new();
        let all_indices: Vec<u32> = (0..input_zone_size as u32).collect();

        for &ch in vocab {
            // Fisher-Yates partial shuffle to pick neurons_per_char indices
            let mut pool = all_indices.clone();
            let n = neurons_per_char.min(pool.len());
            for i in 0..n {
                let j = rng.gen_range(i..pool.len());
                pool.swap(i, j);
            }
            let mut selected: Vec<u32> = pool[..n].to_vec();
            selected.sort_unstable();
            patterns.insert(ch, selected);
        }
        patterns
    }

    /// Current character at the stream position.
    pub fn current_char(&self) -> char {
        self.text[self.position]
    }

    /// Next character (lookahead for reward computation). Wraps to start.
    pub fn next_char(&self) -> char {
        let next_pos = (self.position + 1) % self.text.len();
        self.text[next_pos]
    }

    /// Advance to the next character, wrapping at text end.
    pub fn advance(&mut self) {
        self.position = (self.position + 1) % self.text.len();
    }

    /// Input zone neuron indices for the current character.
    pub fn inject_indices(&self) -> &[u32] {
        &self.char_patterns[&self.current_char()]
    }

    /// Number of unique characters in the vocabulary.
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Progress through the text as a fraction [0.0, 1.0).
    pub fn progress(&self) -> f64 {
        self.position as f64 / self.text.len() as f64
    }

    /// Neurons activated per character.
    pub fn neurons_per_char(&self) -> usize {
        self.neurons_per_char
    }

    /// Current position in the text.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Total length of the text.
    pub fn text_len(&self) -> usize {
        self.text.len()
    }

    /// The sorted vocabulary.
    pub fn vocab(&self) -> &[char] {
        &self.vocab
    }

    /// The token mode.
    pub fn mode(&self) -> &TokenMode {
        &self.mode
    }

    /// Get the neuron pattern for a specific character.
    pub fn pattern_for(&self, ch: char) -> Option<&[u32]> {
        self.char_patterns.get(&ch).map(|v| v.as_slice())
    }

    /// Input zone size.
    pub fn input_zone_size(&self) -> usize {
        self.input_zone_size
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    // ── Construction ─────────────────────────────────────────────────────

    #[test]
    fn test_construction_hello() {
        let stream = TextStream::new("hello", 500, TokenMode::Neuron, 42);
        assert_eq!(stream.text_len(), 5);
        // vocab: 'e', 'h', 'l', 'o' (4 unique chars, sorted)
        assert_eq!(stream.vocab_size(), 4);
        assert_eq!(stream.position(), 0);
        assert_eq!(stream.current_char(), 'h');
    }

    #[test]
    fn test_construction_single_char() {
        let stream = TextStream::new("aaa", 100, TokenMode::Neuron, 0);
        assert_eq!(stream.vocab_size(), 1);
        assert_eq!(stream.neurons_per_char(), 100);
    }

    #[test]
    fn test_construction_unicode() {
        let stream = TextStream::new("café", 400, TokenMode::Neuron, 0);
        // chars: 'a', 'c', 'f', 'é' — 4 unique
        assert_eq!(stream.vocab_size(), 4);
        assert_eq!(stream.neurons_per_char(), 100);
    }

    #[test]
    #[should_panic(expected = "text must not be empty")]
    fn test_construction_empty_panics() {
        TextStream::new("", 100, TokenMode::Neuron, 0);
    }

    #[test]
    #[should_panic(expected = "input_zone_size must be > 0")]
    fn test_construction_zero_zone_panics() {
        TextStream::new("hello", 0, TokenMode::Neuron, 0);
    }

    #[test]
    #[should_panic(expected = "too small for vocab")]
    fn test_construction_zone_too_small_panics() {
        // 4 unique chars, 3 neurons — can't fit
        TextStream::new("hello", 3, TokenMode::Neuron, 0);
    }

    // ── Neuron mode patterns ─────────────────────────────────────────────

    #[test]
    fn test_neuron_mode_non_overlapping() {
        let stream = TextStream::new("abcd", 400, TokenMode::Neuron, 0);
        let patterns: Vec<&[u32]> = stream.vocab().iter()
            .map(|&ch| stream.pattern_for(ch).unwrap())
            .collect();

        // Each pattern should have 100 neurons
        for p in &patterns {
            assert_eq!(p.len(), 100);
        }

        // No overlap between any pair
        for i in 0..patterns.len() {
            let set_i: HashSet<u32> = patterns[i].iter().copied().collect();
            for j in (i + 1)..patterns.len() {
                let set_j: HashSet<u32> = patterns[j].iter().copied().collect();
                let overlap = set_i.intersection(&set_j).count();
                assert_eq!(overlap, 0, "chars {} and {} overlap", stream.vocab()[i], stream.vocab()[j]);
            }
        }
    }

    #[test]
    fn test_neuron_mode_contiguous_blocks() {
        let stream = TextStream::new("ab", 200, TokenMode::Neuron, 0);
        // Sorted vocab: 'a', 'b'
        let a_pattern = stream.pattern_for('a').unwrap();
        let b_pattern = stream.pattern_for('b').unwrap();

        // 'a' should be [0..100), 'b' should be [100..200)
        assert_eq!(a_pattern[0], 0);
        assert_eq!(a_pattern[99], 99);
        assert_eq!(b_pattern[0], 100);
        assert_eq!(b_pattern[99], 199);
    }

    #[test]
    fn test_neuron_mode_all_within_zone() {
        let stream = TextStream::new("hello world", 1000, TokenMode::Neuron, 0);
        for &ch in stream.vocab() {
            let pattern = stream.pattern_for(ch).unwrap();
            for &idx in pattern {
                assert!(
                    (idx as usize) < stream.input_zone_size(),
                    "index {idx} out of zone for char '{ch}'"
                );
            }
        }
    }

    // ── Synapse mode patterns ────────────────────────────────────────────

    #[test]
    fn test_synapse_mode_overlap_half() {
        let stream = TextStream::new("ab", 1000, TokenMode::Synapse { overlap: 0.5 }, 42);
        let a = stream.pattern_for('a').unwrap();
        let b = stream.pattern_for('b').unwrap();

        // Each char should activate 500 neurons (0.5 * 1000)
        assert_eq!(a.len(), 500);
        assert_eq!(b.len(), 500);

        // With 500/1000 random each, expected overlap ~250 (25%).
        // Just verify there IS overlap (not zero, not total)
        let set_a: HashSet<u32> = a.iter().copied().collect();
        let set_b: HashSet<u32> = b.iter().copied().collect();
        let overlap = set_a.intersection(&set_b).count();
        assert!(overlap > 0, "synapse mode should have overlap");
        assert!(overlap < 500, "synapse mode shouldn't be identical");
    }

    #[test]
    fn test_synapse_mode_overlap_high() {
        let stream = TextStream::new("ab", 100, TokenMode::Synapse { overlap: 0.9 }, 42);
        let a = stream.pattern_for('a').unwrap();
        let b = stream.pattern_for('b').unwrap();

        // Each char activates 90 of 100 neurons
        assert_eq!(a.len(), 90);
        assert_eq!(b.len(), 90);

        // High overlap expected
        let set_a: HashSet<u32> = a.iter().copied().collect();
        let set_b: HashSet<u32> = b.iter().copied().collect();
        let overlap = set_a.intersection(&set_b).count();
        assert!(overlap > 70, "high overlap mode should have >70 overlap, got {overlap}");
    }

    #[test]
    fn test_synapse_mode_all_within_zone() {
        let stream = TextStream::new("hello", 500, TokenMode::Synapse { overlap: 0.5 }, 42);
        for &ch in stream.vocab() {
            let pattern = stream.pattern_for(ch).unwrap();
            for &idx in pattern {
                assert!((idx as usize) < 500, "index {idx} out of zone");
            }
        }
    }

    #[test]
    fn test_synapse_mode_deterministic() {
        let s1 = TextStream::new("hello", 500, TokenMode::Synapse { overlap: 0.5 }, 42);
        let s2 = TextStream::new("hello", 500, TokenMode::Synapse { overlap: 0.5 }, 42);
        for &ch in s1.vocab() {
            assert_eq!(s1.pattern_for(ch).unwrap(), s2.pattern_for(ch).unwrap());
        }
    }

    #[test]
    fn test_synapse_mode_different_seeds_differ() {
        let s1 = TextStream::new("hello", 500, TokenMode::Synapse { overlap: 0.5 }, 42);
        let s2 = TextStream::new("hello", 500, TokenMode::Synapse { overlap: 0.5 }, 99);
        // At least one char should differ
        let any_differ = s1.vocab().iter().any(|&ch| {
            s1.pattern_for(ch).unwrap() != s2.pattern_for(ch).unwrap()
        });
        assert!(any_differ, "different seeds should produce different patterns");
    }

    #[test]
    #[should_panic(expected = "overlap must be in")]
    fn test_synapse_mode_invalid_overlap() {
        TextStream::new("hello", 500, TokenMode::Synapse { overlap: 1.5 }, 0);
    }

    // ── Advance + wrapping ───────────────────────────────────────────────

    #[test]
    fn test_advance_basic() {
        let mut stream = TextStream::new("abc", 300, TokenMode::Neuron, 0);
        assert_eq!(stream.current_char(), 'a');
        stream.advance();
        assert_eq!(stream.current_char(), 'b');
        stream.advance();
        assert_eq!(stream.current_char(), 'c');
    }

    #[test]
    fn test_advance_wraps() {
        let mut stream = TextStream::new("ab", 200, TokenMode::Neuron, 0);
        assert_eq!(stream.current_char(), 'a');
        stream.advance();
        assert_eq!(stream.current_char(), 'b');
        stream.advance();
        // Should wrap back to 'a'
        assert_eq!(stream.current_char(), 'a');
        assert_eq!(stream.position(), 0);
    }

    // ── inject_indices ───────────────────────────────────────────────────

    #[test]
    fn test_inject_indices_matches_pattern() {
        let stream = TextStream::new("abc", 300, TokenMode::Neuron, 0);
        let expected = stream.pattern_for('a').unwrap();
        assert_eq!(stream.inject_indices(), expected);
    }

    #[test]
    fn test_inject_indices_changes_with_advance() {
        let mut stream = TextStream::new("ab", 200, TokenMode::Neuron, 0);
        let a_indices = stream.inject_indices().to_vec();
        stream.advance();
        let b_indices = stream.inject_indices().to_vec();
        assert_ne!(a_indices, b_indices);
    }

    #[test]
    fn test_inject_indices_same_char_same_pattern() {
        let mut stream = TextStream::new("aba", 300, TokenMode::Neuron, 0);
        let first_a = stream.inject_indices().to_vec();
        stream.advance(); // 'b'
        stream.advance(); // 'a' again
        let second_a = stream.inject_indices().to_vec();
        assert_eq!(first_a, second_a, "same char should always map to same neurons");
    }

    // ── vocab_size ───────────────────────────────────────────────────────

    #[test]
    fn test_vocab_size_unique() {
        assert_eq!(TextStream::new("hello", 500, TokenMode::Neuron, 0).vocab_size(), 4);
    }

    #[test]
    fn test_vocab_size_all_same() {
        assert_eq!(TextStream::new("aaaa", 100, TokenMode::Neuron, 0).vocab_size(), 1);
    }

    // ── next_char + progress ─────────────────────────────────────────────

    #[test]
    fn test_next_char_lookahead() {
        let stream = TextStream::new("abc", 300, TokenMode::Neuron, 0);
        assert_eq!(stream.current_char(), 'a');
        assert_eq!(stream.next_char(), 'b');
    }

    #[test]
    fn test_next_char_wraps() {
        let mut stream = TextStream::new("ab", 200, TokenMode::Neuron, 0);
        stream.advance(); // now at 'b'
        assert_eq!(stream.next_char(), 'a'); // wraps
    }

    #[test]
    fn test_progress() {
        let mut stream = TextStream::new("abcd", 400, TokenMode::Neuron, 0);
        assert!((stream.progress() - 0.0).abs() < f64::EPSILON);
        stream.advance();
        assert!((stream.progress() - 0.25).abs() < f64::EPSILON);
        stream.advance();
        assert!((stream.progress() - 0.5).abs() < f64::EPSILON);
    }

    // ── TokenMode ────────────────────────────────────────────────────────

    #[test]
    fn test_token_mode_is_neuron() {
        assert!(TokenMode::Neuron.is_neuron());
        assert!(!TokenMode::Synapse { overlap: 0.5 }.is_neuron());
    }
}
