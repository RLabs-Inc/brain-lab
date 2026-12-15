//! Sparse associative memory for a long stream of one-shot updates.
//! Each input activates one signed neuron per bank. Each bank projects
//! into one quarter of a distributed 128-bit answer pattern.
use std::collections::BTreeMap;

use brain_core::{BrainError, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[cfg(all(target_os = "macos", feature = "metal"))]
use crate::reservoir::{Reservoir, INPUT, MIDDLE};

const BANKS: usize = 32;
const GROUPS: usize = 4;
// Each bank uses 15 independent address projections and one polarity.
const ADDRESS_BITS: usize = 15;
const WIDTH: u32 = 1 << ADDRESS_BITS;
const SIGN: u16 = 1 << ADDRESS_BITS;
const OUTPUT_BITS: i32 = (BANKS * 32) as i32;
const SCHEMA: u32 = 1;

type Cue = [u16; BANKS];
type Pattern = [u32; GROUPS];

// Length framing separates arbitrary subject/relation pairs and roles. Pin
// this transform explicitly, as changes affect previously learned weights.
fn digest(seed: u64, domain: &[u8], parts: &[&[u8]]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(seed.to_le_bytes());
    h.update(domain);
    for part in parts {
        h.update((part.len() as u64).to_le_bytes());
        h.update(part);
    }
    h.finalize().into()
}

fn random_bits(seed: u64, domain: &[u8], parts: &[&[u8]]) -> Cue {
    let first = digest(seed, domain, parts);
    let second = digest(seed, b"more", &[&first]);
    std::array::from_fn(|i| u16::from_le_bytes([first[i], second[i]]))
}

fn pattern(seed: u64, value: &str) -> Pattern {
    let bytes = digest(seed, b"answer", &[value.as_bytes()]);
    std::array::from_fn(|i| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
}

#[cfg(all(target_os = "macos", feature = "metal"))]
struct Spiking {
    network: Reservoir,
    projection: Vec<Cue>,
    mute_middle_for_audit: bool,
}

#[cfg(all(target_os = "macos", feature = "metal"))]
impl Spiking {
    fn new(seed: u64) -> Result<Self> {
        let wiring = digest(seed, b"wiring", &[]);
        Ok(Self {
            network: Reservoir::new(u32::from_le_bytes(wiring[..4].try_into().unwrap()), 0.9)?,
            mute_middle_for_audit: false,
            projection: (0..MIDDLE)
                .map(|i| random_bits(seed, b"projection", &[&(i as u32).to_le_bytes()]))
                .collect(),
        })
    }

    fn encode(&mut self, seed: u64, subject: &str, relation: &str) -> Result<Option<Cue>> {
        // Distinct sensory populations. Downstream neurons see neither the
        // answer nor an input code for the combined subject/relation.
        let mut pulse = Vec::with_capacity(20);
        for (offset, word) in [(0, subject), (INPUT / 2, relation)] {
            let mut cells: Vec<_> = (0..INPUT / 2)
                .map(|i| {
                    (
                        digest(seed, b"word", &[word.as_bytes(), &(i as u32).to_le_bytes()]),
                        (i + offset) as u32,
                    )
                })
                .collect();
            cells.select_nth_unstable(10);
            pulse.extend(cells[..10].iter().map(|&(_, i)| i));
        }
        self.network.present(&[pulse], 20)?;
        // Even during the intervention, run the full network and the usual
        // projection. Only the signal crossing this boundary is removed.
        let activity = if self.mute_middle_for_audit {
            &[0.0; MIDDLE][..]
        } else {
            self.network.middle()
        };
        Ok(self.project(activity))
    }

    // Signed random projections of the active middle neurons. Similar
    // activity can share addresses. No lexical information enters here.
    fn project(&self, activity: &[f32]) -> Option<Cue> {
        let mut sums = [[0i16; ADDRESS_BITS + 1]; BANKS];
        let mut fired = false;
        for (&x, row) in activity.iter().zip(&self.projection) {
            if x <= 0.0 || !x.is_finite() {
                continue;
            }
            fired = true;
            for (counts, mask) in sums.iter_mut().zip(row) {
                for (bit, v) in counts.iter_mut().enumerate() {
                    *v += if mask & (1 << bit) == 0 { -1 } else { 1 };
                }
            }
        }
        fired.then(|| {
            std::array::from_fn(|i| {
                sums[i]
                    .iter()
                    .enumerate()
                    .fold(0, |v, (bit, &sum)| v | (u16::from(sum > 0) << bit))
            })
        })
    }
}

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct State {
    schema: u32,
    pub(super) seed: u64,
    pub(super) spiking: bool,
    // One packed row of 32 bipolar output weights per trained neuron.
    rows: BTreeMap<u32, u32>,
    vocabulary: BTreeMap<String, Pattern>,
}

impl State {
    pub(super) fn audit_counts(&self) -> (usize, usize) {
        (self.rows.len(), self.vocabulary.len())
    }

    pub(super) fn same_addresses_and_vocabulary(&self, other: &Self) -> bool {
        self.rows.keys().eq(other.rows.keys()) && self.vocabulary == other.vocabulary
    }

    pub(super) fn clear_rows_for_audit(&mut self) {
        self.rows.clear();
    }
}

pub(super) struct Memory {
    pub(super) state: State,
    #[cfg(all(target_os = "macos", feature = "metal"))]
    spikes: Option<Spiking>,
}

impl Memory {
    pub(super) fn network_weights_for_audit(&self) -> &[f32] {
        #[cfg(all(target_os = "macos", feature = "metal"))]
        if let Some(spikes) = &self.spikes {
            return spikes.network.weights_for_audit();
        }
        &[]
    }

    #[cfg(all(target_os = "macos", feature = "metal"))]
    pub(super) fn mute_middle_for_audit(&mut self, muted: bool) {
        self.spikes
            .as_mut()
            .expect("Metal audit session")
            .mute_middle_for_audit = muted;
    }

    pub(super) fn new(seed: u64, spiking: bool) -> Result<Self> {
        Self::restore(State {
            schema: SCHEMA,
            seed,
            spiking,
            rows: BTreeMap::new(),
            vocabulary: BTreeMap::new(),
        })
    }

    pub(super) fn restore(state: State) -> Result<Self> {
        if state.schema != SCHEMA
            || state.rows.keys().any(|&idx| idx >= BANKS as u32 * WIDTH)
            || state.rows.is_empty() != state.vocabulary.is_empty()
            || state.vocabulary.iter().any(|(name, &code)| {
                name.is_empty()
                    || name
                        .chars()
                        .any(|c| !c.is_alphanumeric() && c != '-' && c != '_')
                    || pattern(state.seed, name) != code
            })
        {
            return Err(BrainError::InvalidConfig(
                "Incompatible chat memory or invalid weight data".into(),
            ));
        }
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
        if state.spiking {
            return Err(BrainError::InvalidConfig(
                "Spiking memory requires the macOS build with Metal enabled.".into(),
            ));
        }
        Ok(Self {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            spikes: state
                .spiking
                .then(|| Spiking::new(state.seed))
                .transpose()?,
            state,
        })
    }

    fn cue(&mut self, subject: &str, relation: &str) -> Result<Option<Cue>> {
        #[cfg(all(target_os = "macos", feature = "metal"))]
        if let Some(spikes) = &mut self.spikes {
            return spikes.encode(self.state.seed, subject, relation);
        }
        Ok(Some(random_bits(
            self.state.seed,
            b"cue",
            &[subject.as_bytes(), relation.as_bytes()],
        )))
    }

    pub(super) fn learn(&mut self, subject: &str, relation: &str, value: &str) -> Result<bool> {
        let Some(x) = self.cue(subject, relation)? else {
            return Ok(false);
        };
        let target = *self
            .state
            .vocabulary
            .entry(value.into())
            .or_insert_with(|| pattern(self.state.seed, value));
        // Saturating one-shot Hebbian write. A correction overwrites the
        // same active rows. Unrelated writes may overwrite a subset too.
        for (address, sign, group) in neurons(x) {
            self.state.rows.insert(address, target[group] ^ sign);
        }
        Ok(true)
    }

    pub(super) fn recall(&mut self, subject: &str, relation: &str) -> Result<Option<String>> {
        let Some(x) = self.cue(subject, relation)? else {
            return Ok(None);
        };
        let active: Vec<_> = neurons(x)
            .filter_map(|(address, sign, group)| {
                self.state
                    .rows
                    .get(&address)
                    .map(|&bits| (bits ^ sign, group))
            })
            .collect();
        let mut best = (0, None);
        let mut runner_up = 0;
        for (word, candidate) in &self.state.vocabulary {
            // Packed dot product. An untrained row contributes zero. Keep
            // the denominator fixed even for partially familiar questions.
            let score: i32 = active
                .iter()
                .map(|&(bits, group)| 32 - 2 * (bits ^ candidate[group]).count_ones() as i32)
                .sum();
            if score > best.0 {
                runner_up = best.0;
                best = (score, Some(word));
            } else {
                runner_up = runner_up.max(score);
            }
        }
        Ok(
            if 5 * best.0 >= 3 * OUTPUT_BITS && 8 * (best.0 - runner_up) >= OUTPUT_BITS {
                best.1.cloned()
            } else {
                None
            },
        )
    }
}

fn neurons(cue: Cue) -> impl Iterator<Item = (u32, u32, usize)> {
    cue.into_iter().enumerate().map(|(i, x)| {
        let address = i as u32 * WIDTH + (x as u32 & (WIDTH - 1));
        let sign = if x & SIGN == 0 { 0 } else { u32::MAX };
        (address, sign, i % GROUPS)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clearing_weights_removes_answers_and_ties_abstain() {
        let mut m = Memory::new(42, false).unwrap();
        m.learn("ada", "likes", "jazz").unwrap();
        assert_eq!(m.recall("ada", "likes").unwrap().as_deref(), Some("jazz"));
        let code = m.state.vocabulary["jazz"];
        m.state.vocabulary.insert("alias".into(), code);
        assert_eq!(m.recall("ada", "likes").unwrap(), None);
        m.state.vocabulary.remove("alias");
        m.state.rows.clear();
        assert_eq!(m.recall("ada", "likes").unwrap(), None);
        assert!(Memory::restore(m.state).is_err());
    }

    #[cfg(all(target_os = "macos", feature = "metal"))]
    #[test]
    fn disconnected_middle_cannot_write_or_recall() {
        let mut m = Memory::new(42, true).unwrap();
        let s = m.spikes.as_mut().unwrap();
        assert_eq!(s.project(&[0.0; MIDDLE]), None);
        s.network.disconnect_inputs_for_test().unwrap();
        assert!(!m.learn("ada", "likes", "jazz").unwrap());
        assert!(m.state.rows.is_empty());
        assert_eq!(m.recall("ada", "likes").unwrap(), None);
    }
}
