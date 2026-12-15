/// GPU-side token encoder mapping characters to neuron indices.
///
/// Three encoding modes from brain-rust's proven implementation:
/// - Contiguous: sequential blocks, simple baseline
/// - Scrambled: deterministic random scatter per seed, removes positional bias
/// - Synapse: scrambled + per-call noise, forces meaning into synapses
use std::collections::{HashMap, HashSet};

use brain_core::TokenEncoding;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// Encodes text characters to neuron indices using one of three strategies.
pub struct TokenEncoder {
    /// Total neurons in the I/O layer.
    io_size: usize,
    /// Number of neurons activated per token.
    neurons_per_token: usize,
    /// Encoding mode.
    encoding: TokenEncoding,
    /// Deterministic base patterns per character (sorted chars → indices).
    base_patterns: HashMap<char, Vec<u32>>,
    /// RNG for synapse noise injection (seeded for reproducibility).
    rng: StdRng,
}

impl TokenEncoder {
    /// Create a new encoder from the unique characters in `text`.
    ///
    /// - `io_size`: total neurons in the I/O population
    /// - `encoding`: which strategy to use
    /// - `seed`: deterministic seed for scrambled/synapse patterns
    pub fn new(text: &str, io_size: usize, encoding: TokenEncoding, seed: u64) -> Self {
        let rng = StdRng::seed_from_u64(seed);

        // Sorted unique vocabulary
        let mut chars: Vec<char> = text.chars().collect::<HashSet<_>>().into_iter().collect();
        chars.sort();
        let vocab_size = chars.len();
        let neurons_per_token = io_size / vocab_size.max(1);

        let base_patterns = match &encoding {
            TokenEncoding::Contiguous => Self::build_contiguous(&chars, neurons_per_token),
            TokenEncoding::Scrambled | TokenEncoding::Synapse { .. } => {
                Self::build_scrambled(&chars, io_size, neurons_per_token, seed)
            }
        };

        Self {
            io_size,
            neurons_per_token,
            encoding,
            base_patterns,
            rng,
        }
    }

    /// Contiguous: token i → neurons [i*npt .. (i+1)*npt].
    fn build_contiguous(chars: &[char], neurons_per_token: usize) -> HashMap<char, Vec<u32>> {
        let mut patterns = HashMap::new();
        for (i, &ch) in chars.iter().enumerate() {
            let start = (i * neurons_per_token) as u32;
            let base: Vec<u32> = (start..start + neurons_per_token as u32).collect();
            patterns.insert(ch, base);
        }
        patterns
    }

    /// Scrambled: deterministic Fisher-Yates shuffle per character seed.
    fn build_scrambled(
        chars: &[char],
        io_size: usize,
        neurons_per_token: usize,
        seed: u64,
    ) -> HashMap<char, Vec<u32>> {
        let mut patterns = HashMap::new();
        for (i, &ch) in chars.iter().enumerate() {
            let mut all: Vec<u32> = (0..io_size as u32).collect();
            let char_seed = seed.wrapping_add(i as u64 * 12345);
            let mut char_rng = StdRng::seed_from_u64(char_seed);
            // Fisher-Yates shuffle
            for j in (1..io_size).rev() {
                let k = char_rng.gen_range(0..=j);
                all.swap(j, k);
            }
            let base: Vec<u32> = all.into_iter().take(neurons_per_token).collect();
            patterns.insert(ch, base);
        }
        patterns
    }

    /// Encode a character using the configured encoding mode.
    ///
    /// For Contiguous and Scrambled, returns the deterministic base pattern.
    /// For Synapse, applies the stored noise_level to produce a noisy variant.
    pub fn encode(&mut self, token: char) -> Option<Vec<u32>> {
        match self.encoding {
            TokenEncoding::Synapse { noise_level } => self.encode_with_noise(token, noise_level),
            _ => self.encode_with_noise(token, 0.0),
        }
    }

    /// Encode a character with explicit noise level.
    ///
    /// - `noise = 0.0`: returns exact base pattern
    /// - `noise = 0.3`: 70% base neurons + 30% random replacements
    /// - `noise = 1.0`: completely random neurons (no base preservation)
    pub fn encode_with_noise(&mut self, token: char, noise: f32) -> Option<Vec<u32>> {
        let base = self.base_patterns.get(&token)?;

        if noise <= 0.0 || !matches!(self.encoding, TokenEncoding::Synapse { .. }) {
            return Some(base.clone());
        }

        if noise >= 1.0 {
            // Fully random — no base preserved
            let mut all: Vec<u32> = (0..self.io_size as u32).collect();
            for i in (1..self.io_size).rev() {
                let j = self.rng.gen_range(0..=i);
                all.swap(i, j);
            }
            return Some(all.into_iter().take(self.neurons_per_token).collect());
        }

        // Partial noise: keep (1-noise) fraction of base, replace rest with random
        let base_count = ((1.0 - noise) * self.neurons_per_token as f32) as usize;
        let noise_count = self.neurons_per_token - base_count;

        // Shuffle base to randomly select which neurons to keep
        let mut base_subset: Vec<u32> = base.clone();
        for i in (1..base.len()).rev() {
            let j = self.rng.gen_range(0..=i);
            base_subset.swap(i, j);
        }
        base_subset.truncate(base_count);

        // Pick random neurons not in the kept subset
        let base_set: HashSet<u32> = base_subset.iter().copied().collect();
        let mut available: Vec<u32> = (0..self.io_size as u32)
            .filter(|n| !base_set.contains(n))
            .collect();
        for i in (1..available.len()).rev() {
            let j = self.rng.gen_range(0..=i);
            available.swap(i, j);
        }

        let mut result = base_subset;
        result.extend(available.into_iter().take(noise_count));
        Some(result)
    }

    /// Get the deterministic base pattern for a character (no noise).
    pub fn get_base(&self, token: char) -> Option<&Vec<u32>> {
        self.base_patterns.get(&token)
    }

    /// Number of unique characters in the vocabulary.
    pub fn vocab_size(&self) -> usize {
        self.base_patterns.len()
    }

    /// Number of neurons activated per token.
    pub fn neurons_per_token(&self) -> usize {
        self.neurons_per_token
    }

    /// Total neurons in the I/O layer.
    pub fn io_size(&self) -> usize {
        self.io_size
    }

    /// The encoding mode.
    pub fn encoding(&self) -> &TokenEncoding {
        &self.encoding
    }

    /// All characters in the vocabulary, sorted.
    pub fn vocabulary(&self) -> Vec<char> {
        let mut chars: Vec<char> = self.base_patterns.keys().copied().collect();
        chars.sort();
        chars
    }

    /// Predict character scores from neuron trace values.
    ///
    /// Computes the average trace for each character's base neuron group,
    /// returns sorted (char, score) pairs in descending order of score.
    pub fn predict_from_traces(&self, traces: &[f32]) -> Vec<(char, f32)> {
        let mut predictions: Vec<(char, f32)> = self
            .base_patterns
            .iter()
            .map(|(&ch, indices)| {
                let sum: f32 = indices
                    .iter()
                    .filter_map(|&idx| traces.get(idx as usize))
                    .sum();
                let count = indices
                    .iter()
                    .filter(|&&idx| (idx as usize) < traces.len())
                    .count();
                let avg = if count > 0 { sum / count as f32 } else { 0.0 };
                (ch, avg)
            })
            .collect();
        predictions.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        predictions
    }

    /// Fraction of shared neurons between two tokens' base patterns.
    ///
    /// Returns |A ∩ B| / neurons_per_token. Same token → 1.0, disjoint → 0.0.
    pub fn token_overlap(&self, a: char, b: char) -> Option<f32> {
        let base_a = self.base_patterns.get(&a)?;
        let base_b = self.base_patterns.get(&b)?;
        let set_a: HashSet<u32> = base_a.iter().copied().collect();
        let shared = base_b.iter().filter(|n| set_a.contains(n)).count();
        Some(shared as f32 / self.neurons_per_token as f32)
    }

    /// Create a new encoder with a custom neurons-per-token density.
    ///
    /// Overrides the default `io_size / vocab_size` calculation, allowing
    /// denser or sparser token representations.
    pub fn with_density(text: &str, io_size: usize, neurons_per_token: usize, encoding: TokenEncoding, seed: u64) -> Self {
        let rng = StdRng::seed_from_u64(seed);

        let mut chars: Vec<char> = text.chars().collect::<HashSet<_>>().into_iter().collect();
        chars.sort();

        let base_patterns = match &encoding {
            TokenEncoding::Contiguous => Self::build_contiguous(&chars, neurons_per_token),
            TokenEncoding::Scrambled | TokenEncoding::Synapse { .. } => {
                Self::build_scrambled(&chars, io_size, neurons_per_token, seed)
            }
        };

        Self {
            io_size,
            neurons_per_token,
            encoding,
            base_patterns,
            rng,
        }
    }
}
