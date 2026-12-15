//! Vary prior experience, hold the new prompt fixed and change just one label.
use super::{
    generate, support::exchange, Exchange, Frame, Learner, Method, Replies, Result, State, World,
};
use serde::Serialize;

const PARTNERS: [usize; 5] = [0, 1, 2, 3, 6];

fn background(w: &World, degree: usize) -> Vec<&Exchange> {
    let offsets = [1, 2, 3, 11, 10, 9];
    let index = |word| w.names.iter().position(|p| p.0 == word).unwrap();
    w.lessons
        .iter()
        .filter(|e| {
            let [x, _, y, _] = e.prompt;
            offsets[..degree].contains(&((12 + index(y) - index(x)) % 12))
        })
        .collect()
}

fn present(n: &mut Learner, e: &Exchange, teacher: usize, stop: Frame) -> Result<()> {
    let mut state = State::default();
    let mut prior = vec![];
    for &event in e.prompt.iter().chain(&e.replies[teacher]).chain([&stop]) {
        let accepted = n.observe(&mut state, &prior, event)?;
        assert!(accepted, "no capacity-limited arm in this test");
        prior.push(event);
    }
    Ok(())
}

#[derive(Default, Serialize)]
struct Counterfactual {
    results: [Replies; 2],
    both: usize,
}

impl Counterfactual {
    fn probe(&mut self, w: &World, teacher: usize, models: [&Learner; 2], cases: &[Exchange; 2]) {
        assert_eq!(cases[0].prompt, cases[1].prompt);
        assert_ne!(cases[0].replies[teacher], cases[1].replies[teacher]);
        let mut both = true;
        for (i, n) in models.into_iter().enumerate() {
            let guess = generate(&cases[i].prompt, w.stop, |h| n.predict(h));
            both &= self.results[i].score(guess, Some(&cases[i].replies[teacher]));
        }
        self.both += usize::from(both);
    }
}

#[derive(Serialize)]
struct Run {
    method: Method,
    partners: usize,
    lines: usize,
    passes: usize,
    before: Counterfactual,
    same: Counterfactual,
    reversed: Counterfactual,
    other: Counterfactual,
}

fn trial(w: &World, method: Method, partners: usize, passes: usize) -> Result<Run> {
    let background = background(w, partners);
    let mut r = Run {
        method,
        partners,
        lines: background.len() * passes,
        passes,
        before: Counterfactual::default(),
        same: Counterfactual::default(),
        reversed: Counterfactual::default(),
        other: Counterfactual::default(),
    };
    let templates: [&Exchange; 4] =
        std::array::from_fn(|cue| w.probes.iter().find(|l| l.cue == cue).unwrap());
    let labels = [w.novel_label, w.alternate_label];
    for teacher in 0..2 {
        let mut original = Learner::new(method)?;
        for e in background.iter().cycle().take(r.lines) {
            present(&mut original, e, teacher, w.stop)?;
        }
        for template in templates {
            let mut models = [original.clone(), original.clone()];
            for (n, label) in models.iter_mut().zip(labels) {
                let line = exchange(template, (w.unknown, label), w.names[0]);
                present(n, &line, teacher, w.stop)?;
            }
            for &partner in &w.names[1..] {
                for probe in templates {
                    for reverse in [false, true] {
                        let cases = labels.map(|label| {
                            let new = (w.unknown, label);
                            if reverse {
                                exchange(probe, partner, new)
                            } else {
                                exchange(probe, new, partner)
                            }
                        });
                        let score = if probe.cue != template.cue {
                            &mut r.other
                        } else if reverse {
                            &mut r.reversed
                        } else {
                            r.before.probe(w, teacher, [&original, &original], &cases);
                            &mut r.same
                        };
                        score.probe(w, teacher, [&models[0], &models[1]], &cases);
                    }
                }
            }
        }
    }
    Ok(r)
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
        let mut runs = vec![];
        for method in [
            Method::Delay,
            Method::Shared,
            Method::Singles,
            Method::WholeSymbol,
        ] {
            for degree in PARTNERS {
                runs.push(trial(&w, method, degree, 1)?);
                if degree == 1 {
                    runs.push(trial(&w, method, degree, 2)?);
                }
            }
        }
        if json {
            println!("{}", serde_json::json!({"seed":seed,"runs":runs}));
        } else {
            println!("Seed {seed} · exact under both assignments of the new word");
            println!(
                "method   partners   lines   before/88   same/88   reversed/88   other cues/528"
            );
            for r in runs {
                println!(
                    "{:<12} {:>4} {:>7} {:>11} {:>9} {:>13} {:>16}",
                    format!("{:?}", r.method),
                    r.partners,
                    r.lines,
                    r.before.both,
                    r.same.both,
                    r.reversed.both,
                    r.other.both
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
    fn each_dose_is_balanced_and_either_teacher_can_reveal_a_fresh_label() {
        for seed in 99001..=99008 {
            let w = World::new(seed);
            let mut vocabulary: BTreeSet<_> = w
                .lessons
                .iter()
                .flat_map(|l| l.prompt.iter().chain(&l.replies[0]))
                .copied()
                .collect();
            for y in [w.unknown, w.stop, w.novel_label, w.alternate_label] {
                assert!(vocabulary.insert(y));
            }
            for n in PARTNERS {
                let lessons = background(&w, n);
                assert_eq!(lessons.len(), 48 * n);
                for (entity, _) in w.names {
                    for cue in 0..4 {
                        for i in [0, 2] {
                            assert_eq!(
                                lessons
                                    .iter()
                                    .filter(|l| l.cue == cue && l.prompt[i] == entity)
                                    .count(),
                                n
                            );
                        }
                    }
                }
            }
        }
    }
}
