//! An inhibition check, followed by one lesson introducing a previously unseen name.
use super::{generate, Exchange, Frame, Generation, Replies, World};
use crate::speak::Gate;
use brain_core::sequence::delay::DelayCircuit;
use serde::Serialize;

type Name = (Frame, Frame);
const GATES: [Gate; 4] = [Gate::Open, Gate::Adjacent, Gate::Shared, Gate::All];

/// Use an existing cue to make a new question and both possible teaching lines.
/// No information from this function enters the model except through the line.
pub(super) fn exchange(template: &Exchange, a: Name, b: Name) -> Exchange {
    let [_, c, _, q] = template.prompt;
    let replies = std::array::from_fn(|teacher| {
        let mut y = template.replies[teacher].clone();
        let (first, last) = if template.cue % 2 == teacher {
            (a, b)
        } else {
            (b, a)
        };
        y[0] = first.1;
        *y.last_mut().unwrap() = last.1;
        y
    });
    Exchange {
        cue: template.cue,
        prompt: [a.0, c, b.0, q],
        replies,
    }
}

fn teach(n: &mut DelayCircuit, lesson: &Exchange, teacher: usize, stop: Frame) {
    let mut prefix = vec![];
    for &event in lesson
        .prompt
        .iter()
        .chain(&lesson.replies[teacher])
        .chain([&stop])
    {
        n.observe(&prefix, event);
        prefix.push(event);
    }
}

#[derive(Default, Serialize)]
struct Trial {
    held: Replies,
    repeated: Replies,
    prefixed: Replies,
    new_entity: Replies,
    new_cue: Replies,
    reordered: Replies,
    inserted: Replies,
    chained: Replies,
    before: Replies,
    repeated_lesson: Replies,
    same_role: Replies,
    reversed: Replies,
    other_cues: Replies,
    retained: Replies,
    #[serde(skip)]
    hits: Vec<bool>,
}

fn before(
    w: &World,
    teacher: usize,
    lesson: &Exchange,
    ask: impl Fn(&[Frame]) -> Generation,
) -> Trial {
    let mut r = Trial::default();
    for l in &w.probes {
        let [a, c, b, q] = l.prompt;
        let y = Some(l.replies[teacher].as_slice());
        r.hits.push(r.held.score(ask(&l.prompt), y));
        r.prefixed.score(ask(&[w.unknown, a, c, b, q]), y);
        r.new_entity.score(ask(&[w.unknown, c, b, q]), None);
        r.new_cue.score(ask(&[a, w.unknown, b, q]), None);
        r.reordered.score(ask(&[a, b, c, q]), None);
        r.inserted.score(ask(&[a, c, w.unknown, b, q]), None);
        r.chained.score(ask(&[a, c, b, c, a, q]), None);
    }
    for cue in 0..4 {
        let template = w.probes.iter().find(|e| e.cue == cue).unwrap();
        for name in w.names {
            let l = exchange(template, name, name);
            r.repeated.score(ask(&l.prompt), Some(&l.replies[teacher]));
        }
    }
    r.before
        .score(ask(&lesson.prompt), Some(&lesson.replies[teacher]));
    r
}

fn after(
    w: &World,
    teacher: usize,
    r: &mut Trial,
    lesson: &Exchange,
    ask: impl Fn(&[Frame]) -> Generation,
) {
    let novel = (w.unknown, w.novel_label);
    r.repeated_lesson
        .score(ask(&lesson.prompt), Some(&lesson.replies[teacher]));
    for cue in 0..4 {
        let template = w.probes.iter().find(|e| e.cue == cue).unwrap();
        // Partner zero was used for the single teaching example.
        for &other in &w.names[1..] {
            for (a, b) in [(novel, other), (other, novel)] {
                let query = exchange(template, a, b);
                let tally = if cue != lesson.cue {
                    &mut r.other_cues
                } else if a == novel {
                    &mut r.same_role
                } else {
                    &mut r.reversed
                };
                tally.score(ask(&query.prompt), Some(&query.replies[teacher]));
            }
        }
    }
    for l in &w.probes {
        r.retained.score(ask(&l.prompt), Some(&l.replies[teacher]));
    }
}

fn trial(w: &World, teacher: usize) -> [Trial; 4] {
    let mut n = DelayCircuit::default();
    for l in &w.lessons {
        teach(&mut n, l, teacher, w.stop);
    }
    let lesson = exchange(&w.probes[0], (w.unknown, w.novel_label), w.names[0]);
    let mut trials = GATES.map(|g| {
        before(w, teacher, &lesson, |x| {
            generate(x, w.stop, |h| n.predict_with(h, g.into()))
        })
    });
    teach(&mut n, &lesson, teacher, w.stop);
    for (r, gate) in trials.iter_mut().zip(GATES) {
        after(w, teacher, r, &lesson, |x| {
            generate(x, w.stop, |h| n.predict_with(h, gate.into()))
        });
    }
    trials
}

#[derive(Serialize)]
struct Run {
    method: Gate,
    groups: usize,
    teachers: [Trial; 2],
}

fn compare(w: &World) -> Vec<Run> {
    GATES
        .into_iter()
        .zip(trial(w, 0))
        .zip(trial(w, 1))
        .map(|((method, a), b)| {
            let groups = a
                .hits
                .as_chunks::<2>()
                .0
                .iter()
                .zip(b.hits.as_chunks::<2>().0)
                .filter(|(x, y)| x[0] && x[1] && y[0] && y[1])
                .count();
            Run {
                method,
                groups,
                teachers: [a, b],
            }
        })
        .collect()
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
        let runs = compare(&w);
        if json {
            println!("{}", serde_json::json!({"seed":seed,"runs":runs}));
        } else {
            println!("Seed {seed} · groups require both teachers · other scores use teacher A");
            println!("policy     groups/120   unsupported/1200   prefixed/240   new partners/11   reversed/11   other cues/66");
            for r in runs {
                let a = &r.teachers[0];
                let replies = [
                    &a.new_entity,
                    &a.new_cue,
                    &a.inserted,
                    &a.reordered,
                    &a.chained,
                ]
                .iter()
                .map(|s| w.probes.len() - s.silent)
                .sum::<usize>();
                println!(
                    "{:<10} {:>10} {:>18} {:>14} {:>17} {:>13} {:>15}",
                    format!("{:?}", r.method),
                    r.groups,
                    replies,
                    a.prefixed.correct,
                    a.same_role.correct,
                    a.reversed.correct,
                    a.other_cues.correct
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
    fn extra_lesson_is_novel_but_the_bad_chain_has_all_familiar_neighbors() {
        for seed in (42..=44).chain(98001..=98016) {
            let w = World::new(seed);
            let links: BTreeSet<_> = w.lessons.iter().flat_map(|l| l.prompt.windows(2)).collect();
            assert_ne!(w.unknown, w.novel_label);
            assert_ne!(w.novel_label, w.stop);
            for l in &w.lessons {
                assert!(!l.prompt.contains(&w.novel_label));
                assert!(!l.replies[0].contains(&w.novel_label));
            }
            for l in &w.probes {
                let [a, c, b, q] = l.prompt;
                assert!([a, c, b, c, a, q].windows(2).all(|p| links.contains(p)));
            }
        }
    }
}
