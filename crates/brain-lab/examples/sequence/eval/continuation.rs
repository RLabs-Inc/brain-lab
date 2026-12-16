//! Test free generation on both directions of held-out pairs. Only this evaluator
//! knows the roles, output alphabet, task boundaries and counterfactual labels.
mod baselines;
pub(crate) mod exposure;
pub(crate) mod propagation;
pub(crate) mod relay;
pub(crate) mod support;
use super::{random_frame, Frame, Result, Score, Turn};
use crate::speak::{generate, End, Generation};
use baselines::Learner;
use brain_core::sequence::State;
use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Method {
    Delay,
    Shared,
    Singles,
    LastOnly,
    Frozen,
    Shuffled,
    Recurrent,
    FullPrefix,
    WholeSymbol,
}
const METHODS: [Method; 8] = [
    Method::Delay,
    Method::Singles,
    Method::LastOnly,
    Method::Frozen,
    Method::Shuffled,
    Method::Recurrent,
    Method::FullPrefix,
    Method::WholeSymbol,
];

struct Exchange {
    cue: usize,
    prompt: [Frame; 4],
    replies: [Turn; 2],
}

struct World {
    lessons: Vec<Exchange>,
    scrambled: Vec<usize>,
    probes: Vec<Exchange>,
    unknown: Frame,
    stop: Frame,
    novel_label: Frame,
    alternate_label: Frame,
    names: [(Frame, Frame); 12],
}

impl World {
    fn new(seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut code_rng = StdRng::seed_from_u64(rng.gen());
        let mut word = || random_frame(&mut code_rng);
        let entities: [_; 12] = std::array::from_fn(|_| word());
        let labels: [_; 12] = std::array::from_fn(|_| word());
        let sep = word();
        let mut lessons = vec![];
        let mut probes = vec![];
        for cue in 0..4 {
            let marker = word();
            let bridge: Turn = (0..=cue / 2).map(|_| word()).collect();
            for a in 0..12 {
                for b in a + 1..12 {
                    let gap = b - a;
                    let examples = if gap.min(12 - gap) <= 3 {
                        &mut lessons
                    } else {
                        &mut probes
                    };
                    // Keep both directions adjacent in the frozen probes.
                    for (x, y) in [(a, b), (b, a)] {
                        let replies = std::array::from_fn(|teacher| {
                            let (i, j) = if cue % 2 == teacher { (x, y) } else { (y, x) };
                            let mut reply = vec![labels[i]];
                            reply.extend_from_slice(&bridge);
                            reply.push(labels[j]);
                            reply
                        });
                        examples.push(Exchange {
                            cue,
                            prompt: [entities[x], marker, entities[y], sep],
                            replies,
                        });
                    }
                }
            }
        }
        lessons.shuffle(&mut rng);
        let mut scrambled = vec![0; lessons.len()];
        for cue in 0..4 {
            let indices: Vec<_> = lessons
                .iter()
                .enumerate()
                .filter(|(_, l)| l.cue == cue)
                .map(|(i, _)| i)
                .collect();
            let mut shuffled = indices.clone();
            shuffled.shuffle(&mut rng);
            for (a, b) in indices.into_iter().zip(shuffled) {
                scrambled[a] = b;
            }
        }
        Self {
            lessons,
            scrambled,
            probes,
            unknown: word(),
            stop: word(),
            novel_label: word(),
            alternate_label: word(),
            names: std::array::from_fn(|i| (entities[i], labels[i])),
        }
    }
}

#[derive(Default, Serialize, Debug)]
struct Replies {
    correct: usize,
    wrong: usize,
    silent: usize,
    partial: usize,
    limited: usize,
}

impl Replies {
    fn score(&mut self, reply: Generation, expected: Option<&[Frame]>) -> bool {
        match reply.end {
            End::Stop if expected == Some(reply.words.as_slice()) => {
                self.correct += 1;
                return true;
            }
            End::Stop => self.wrong += 1,
            End::Silence if reply.words.is_empty() => self.silent += 1,
            End::Silence => self.partial += 1,
            End::Limit => self.limited += 1,
        }
        false
    }
}

#[derive(Default, Serialize)]
struct Stats {
    online_events: Score,
    rejected_updates: usize,
    online_replies: Replies,
    replay: Replies,
    held: Replies,
    prefixed: Replies,
    new_entity: Replies,
    new_cue: Replies,
    reordered: Replies,
    inserted: Replies,
    detectors_or_keys: usize,
    motor_bytes: Option<usize>,
}

#[derive(Serialize)]
struct Run {
    method: Method,
    teachers: [Stats; 2],
    paired: usize,
    groups: usize,
}

fn trial(w: &World, method: Method, teacher: usize) -> Result<(Stats, Vec<bool>)> {
    let mut n = Learner::new(method)?;
    let mut s = Stats::default();
    if method != Method::Frozen {
        for (i, l) in w.lessons.iter().enumerate() {
            let j = if method == Method::Shuffled {
                w.scrambled[i]
            } else {
                i
            };
            let answer = &w.lessons[j].replies[teacher];
            let forecast = generate(&l.prompt, w.stop, |x| n.predict(x));
            s.online_replies.score(forecast, Some(answer));
            let mut prior = vec![];
            let mut state = State::default();
            for &event in l.prompt.iter().chain(answer).chain([&w.stop]) {
                s.online_events.add(n.predict(&prior), event);
                if !n.observe(&mut state, &prior, event)? {
                    s.rejected_updates += 1;
                }
                prior.push(event);
            }
        }
    }
    let ask = |prompt: &[Frame]| generate(prompt, w.stop, |x| n.predict(x));
    (s.detectors_or_keys, s.motor_bytes) = n.size();
    for l in &w.lessons {
        // Always score against the intended teacher, including the scrambled arm.
        s.replay.score(ask(&l.prompt), Some(&l.replies[teacher]));
    }
    let mut hits = vec![];
    for l in &w.probes {
        let [a, c, b, q] = l.prompt;
        let y = Some(l.replies[teacher].as_slice());
        hits.push(s.held.score(ask(&l.prompt), y));
        s.prefixed.score(ask(&[w.unknown, a, c, b, q]), y);
        s.new_entity.score(ask(&[w.unknown, c, b, q]), None);
        s.new_cue.score(ask(&[a, w.unknown, b, q]), None);
        s.reordered.score(ask(&[a, b, c, q]), None);
        s.inserted.score(ask(&[a, c, w.unknown, b, q]), None);
    }
    Ok((s, hits))
}

fn compare(w: &World, method: Method) -> Result<Run> {
    let (a, x) = trial(w, method, 0)?;
    let (b, y) = trial(w, method, 1)?;
    let paired: Vec<_> = x.into_iter().zip(y).map(|(u, v)| u && v).collect();
    Ok(Run {
        method,
        teachers: [a, b],
        paired: paired.iter().filter(|&&x| x).count(),
        groups: paired
            .as_chunks::<2>()
            .0
            .iter()
            .filter(|p| p[0] && p[1])
            .count(),
    })
}

pub fn run(
    seed: u64,
    seeds: u32,
    json: bool,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    seed.checked_add(u64::from(seeds - 1))
        .ok_or("seed range overflow")?;
    for i in 0..seeds {
        let seed = seed + u64::from(i);
        let w = World::new(seed);
        let runs = METHODS
            .into_iter()
            .map(|m| compare(&w, m))
            .collect::<Result<Vec<_>>>()?;
        if json {
            println!("{}", serde_json::json!({"seed":seed,"runs":runs}));
        } else {
            println!("Seed {seed} · held /240 and replay /288 use teacher A · paired /240 and groups /120 need both");
            println!(
                "method         replay   held   paired   groups   replies on unfamiliar cues /240"
            );
            for r in runs {
                let a = &r.teachers[0];
                println!(
                    "{:<15} {:>5} {:>6} {:>8} {:>8} {:>8}",
                    format!("{:?}", r.method),
                    a.replay.correct,
                    a.held.correct,
                    r.paired,
                    r.groups,
                    w.probes.len() - a.new_cue.silent
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn probes_and_replies_are_disjoint_and_reversible() {
        for seed in (42..=44)
            .chain(97001..=97016)
            .chain(98001..=98016)
            .chain(105001..=105016)
            .chain(106001..=106016)
        {
            let w = World::new(seed);
            assert_eq!((w.lessons.len(), w.probes.len()), (288, 240));
            let seen: BTreeSet<_> = w.lessons.iter().map(|l| l.prompt).collect();
            let answers: BTreeSet<_> = w.lessons.iter().flat_map(|l| l.replies.iter()).collect();
            let words: BTreeSet<_> = w
                .lessons
                .iter()
                .flat_map(|l| l.prompt.iter().chain(&l.replies[0]))
                .collect();
            assert_eq!(words.len(), 12 + 12 + 4 + 6 + 1);
            assert!(!words.contains(&w.unknown) && !words.contains(&w.stop) && w.unknown != w.stop);
            assert_eq!(seen.len(), 288);
            assert_eq!(answers.len(), 288);
            for p in w.probes.as_chunks::<2>().0 {
                let [a, c, b, q] = p[0].prompt;
                assert_eq!(p[1].prompt, [b, c, a, q]);
                assert_ne!(p[0].replies[0], p[0].replies[1]);
                assert_eq!(p[0].replies[0], p[1].replies[1]);
                for e in p {
                    assert!(!seen.contains(&e.prompt));
                    assert!(e.replies.iter().all(|y| !answers.contains(y)));
                }
            }
            assert_eq!(w.scrambled.iter().collect::<BTreeSet<_>>().len(), 288);
            for (i, &j) in w.scrambled.iter().enumerate() {
                assert_eq!(w.lessons[i].cue, w.lessons[j].cue);
            }
        }
    }
}
