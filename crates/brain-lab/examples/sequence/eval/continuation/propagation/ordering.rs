//! Teacher and intervention for the two-cue task. This module has no role
//! in either free inference or the text interface.
use super::super::{random_frame, Exchange, Frame, World};
use crate::propagation::{paced, release, Trace};
use brain_core::sequence::delay::wave::{Path, Wave};
use rand::{rngs::StdRng, SeedableRng};
use serde::Serialize;

pub(super) fn two_cues(seed: u64) -> World {
    let mut w = World::new(seed);
    let mut rng = StdRng::seed_from_u64(seed ^ 0x63f3_1527_1159_3add);
    let [c0, c1, s0, s1, p0, p1, bridge] = std::array::from_fn(|_| random_frame(&mut rng));
    for l in w.lessons.iter_mut().chain(&mut w.probes) {
        let (c, s) = (l.cue / 2, l.cue % 2);
        let mode = c ^ s;
        l.prompt[1] = [c0, c1][c];
        l.prompt[3] = [s0, s1][s];
        let label = |entity| w.names.iter().find(|n| n.0 == entity).unwrap().1;
        let names = [label(l.prompt[0]), label(l.prompt[2])];
        l.replies = std::array::from_fn(|teacher| {
            let i = mode ^ teacher;
            vec![[p0, p1][mode], names[i], bridge, names[1 - i]]
        });
    }
    w
}

#[derive(Default, Serialize)]
pub(super) struct Swap {
    pub(super) trials: usize,
    pub(super) sham: usize,
    pub(super) switched: usize,
}

// The donor response is generated freely. Present its actual opening
// volley instead of the recipient's at +2, leaving pending currents intact.
fn replace(n: &Wave, prompt: &[Frame], donor: &[Frame]) -> Option<Trace> {
    let code = release(n, Path::Intact, &paced(donor)).output[1].frame()?;
    let mut run = n.start(Path::Intact);
    let mut premature = false;
    for stimulus in paced(prompt) {
        premature |= run.tick(stimulus).count() > 0;
    }
    let output = std::array::from_fn(|i| {
        if i == 1 {
            run.tick(Some(code));
            code.into()
        } else {
            run.tick(None)
        }
    });
    Some(Trace { premature, output })
}

impl Swap {
    pub(super) fn check(&mut self, w: &World, n: &Wave, l: &Exchange, teacher: usize) {
        self.trials += 1;
        let other = w
            .probes
            .iter()
            .find(|alt| alt.prompt[..3] == l.prompt[..3] && alt.prompt[3] != l.prompt[3])
            .unwrap();
        let success = |donor: &Exchange| {
            replace(n, &l.prompt, &donor.prompt).is_some_and(|t| {
                super::Scores::default()
                    .score(t, &donor.replies[teacher], w.stop, 1)
                    .exact
            })
        };
        self.sham += usize::from(success(l));
        self.switched += usize::from(success(other));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};

    #[test]
    fn ordered_pairs_are_unseen_and_no_prompt_pair_picks_a_name() {
        for seed in (42..=44).chain(107001..=107016) {
            let w = two_cues(seed);
            let seen: BTreeSet<_> = w.lessons.iter().map(|l| l.prompt).collect();
            let replies: BTreeSet<_> = w.lessons.iter().flat_map(|l| &l.replies).collect();
            let codes: BTreeSet<_> = w
                .lessons
                .iter()
                .flat_map(|l| l.prompt.iter().chain(&l.replies[0]))
                .copied()
                .collect();
            assert_eq!((seen.len(), replies.len(), codes.len()), (288, 144, 31));
            for code in [w.unknown, w.alternate_label, w.novel_label, w.stop] {
                assert!(!codes.contains(&code));
            }
            for pair in w.probes.as_chunks::<2>().0 {
                let [a, c, b, s] = pair[0].prompt;
                assert_eq!(pair[1].prompt, [b, c, a, s]);
                assert_eq!(pair[0].replies[0], pair[1].replies[1]);
                for l in pair {
                    assert!(!seen.contains(&l.prompt));
                    assert!(l.replies.iter().all(|r| !replies.contains(r)));
                    let y = &l.replies[0];
                    assert_ne!(y[1], y[3]);
                    assert_eq!(l.replies[1], [y[0], y[3], y[2], y[1]]);
                }
            }
            for i in 0..4 {
                for j in i + 1..4 {
                    let mut options = BTreeMap::new();
                    for l in &w.lessons {
                        let names = options
                            .entry((l.prompt[i], l.prompt[j]))
                            .or_insert_with(|| [BTreeSet::new(), BTreeSet::new()]);
                        names[0].insert(l.replies[0][1]);
                        names[1].insert(l.replies[0][3]);
                    }
                    assert!(options.values().flatten().all(|choices| choices.len() > 1));
                }
            }
        }
    }

    #[test]
    fn missing_donor_never_counts_as_an_intervention() {
        let w = two_cues(42);
        let mut s = Swap::default();
        s.check(&w, &Wave::default(), &w.probes[0], 0);
        assert_eq!((s.trials, s.sham, s.switched), (1, 0, 0));
    }
}
