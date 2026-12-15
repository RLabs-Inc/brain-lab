//! A position scorer shared by the exact-token and spike readouts. The
//! grammar, held-out groups and answer key live on the evaluator side.
use std::collections::HashMap;

mod experiment;
mod session;
pub use experiment::{run, RoleArgs};
pub use session::{run_session, SessionArgs};

/// Sparse activity of one observation, indexed by the input channel.
type Frame = Vec<(u64, f64)>;
/// The source and destination positions, in that order.
type Roles = [usize; 2];

fn identity(words: &[u64]) -> Vec<Frame> {
    words.iter().map(|&w| vec![(w, 1.0)]).collect()
}

#[cfg(all(target_os = "macos", feature = "metal"))]
fn reservoir(seed: u64) -> brain_core::Result<crate::reservoir::Reservoir> {
    use rand::{rngs::StdRng, Rng, SeedableRng};
    crate::reservoir::Reservoir::new(StdRng::seed_from_u64(!seed).gen(), 0.9)
}

#[cfg(all(target_os = "macos", feature = "metal"))]
fn spike_frames(
    brain: &mut crate::reservoir::Reservoir,
    words: &[u64],
) -> brain_core::Result<(Vec<Frame>, Vec<Frame>)> {
    use crate::reservoir::INPUT;
    use rand::{rngs::StdRng, seq::index, SeedableRng};

    fn normalized(activity: &[f32]) -> Frame {
        let norm = activity
            .iter()
            .map(|&x| f64::from(x).powi(2))
            .sum::<f64>()
            .sqrt();
        activity
            .iter()
            .enumerate()
            .filter(|(_, &x)| x > 0.0)
            .map(|(i, &x)| (i as u64, f64::from(x) / norm))
            .collect()
    }

    let patterns: Vec<_> = words
        .iter()
        .map(|&w| {
            let mut rng = StdRng::seed_from_u64(w);
            index::sample(&mut rng, INPUT, 20)
                .iter()
                .map(|i| i as u32)
                .collect()
        })
        .collect();
    let mut input = Vec::with_capacity(words.len());
    let mut middle = Vec::with_capacity(words.len());
    brain.observe_tokens(&patterns, 20, |first, hidden| {
        input.push(normalized(first));
        middle.push(normalized(hidden));
    })?;
    Ok((input, middle))
}

/// One set of local weights shared by every candidate position. The
/// neighboring observations are explicit working memory on the host.
#[derive(Default)]
struct Readout {
    weights: HashMap<u64, [f64; 3]>,
}

impl Readout {
    fn teach(&mut self, signals: &[Frame], roles: Roles) {
        for (position, polarity) in roles.into_iter().zip([1.0, -1.0]) {
            for (channel, offset, activity) in window(signals, position) {
                self.weights.entry(channel).or_default()[offset] += polarity * activity;
            }
        }
    }

    fn predict(&self, signals: &[Frame]) -> Option<Roles> {
        // Each role needs a unique positive match, including in the
        // untrained, silent, contradictory and tied controls.
        let mut peak = [0.0; 2];
        let mut winner = [None; 2];
        for position in 0..signals.len() {
            let score: f64 = window(signals, position)
                .filter_map(|(channel, offset, x)| Some(self.weights.get(&channel)?[offset] * x))
                .sum();
            if !score.is_finite() {
                return None;
            }
            for (role, evidence) in [score, -score].into_iter().enumerate() {
                if evidence > peak[role] + 1e-10 {
                    peak[role] = evidence;
                    winner[role] = Some(position);
                } else if (peak[role] - evidence).abs() <= 1e-10 {
                    winner[role] = None;
                }
            }
        }
        Some([winner[0]?, winner[1]?])
    }
}

fn window(signals: &[Frame], center: usize) -> impl Iterator<Item = (u64, usize, f64)> + '_ {
    [center.checked_sub(1), Some(center), Some(center + 1)]
        .into_iter()
        .enumerate()
        .filter_map(|(offset, index)| Some((offset, signals.get(index?)?)))
        .flat_map(|(offset, frame)| frame.iter().map(move |&(i, x)| (i, offset, x)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learning_requires_evidence_and_moves_with_the_teacher() {
        let signals = vec![vec![(123, 1.0)], vec![(543, 1.0)]];
        let mut model = Readout::default();
        assert_eq!(model.predict(&signals), None);
        model.teach(&signals, [0, 1]);
        assert_eq!(model.predict(&signals), Some([0, 1]));
        assert_eq!(model.predict(&[vec![], vec![]]), None);
        model.teach(&signals, [1, 0]);
        assert_eq!(model.predict(&signals), None);
        model.teach(&signals, [1, 0]);
        assert_eq!(model.predict(&signals), Some([1, 0]));
    }

    #[test]
    fn equal_peaks_do_not_select_the_first_position() {
        let mut model = Readout::default();
        model.weights.insert(7, [0.0, 1.0, 0.0]);
        model.weights.insert(9, [0.0, -1.0, 0.0]);
        let signals = vec![vec![(7, 1.0)], vec![(9, 1.0)], vec![(7, 1.0)]];
        assert_eq!(model.predict(&signals), None);
    }
}
