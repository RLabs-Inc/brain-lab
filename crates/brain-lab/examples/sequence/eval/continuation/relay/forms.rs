//! The same learners, cues and outputs, with different input geometries.
//! Only the evaluator knows which event moved or which prompts mean the same.
pub(crate) mod practice;
use super::{
    arrange, exchange, lesson, random_frame, train, Exchange, Frame, Kind, Model, Probes, Replies,
    Score, Scores, Study, CREDIT_ARMS,
};
use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};
use serde::Serialize;

struct Forms {
    study: Study,
    layout: [usize; 4],
    filler: Frame,
}

impl Forms {
    fn new(seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed ^ 0x9152_a53b_6a21_09b3);
        let mut layout = [0, 1, 2, 3];
        layout.shuffle(&mut rng);
        Self {
            study: Study::new(seed),
            layout,
            filler: random_frame(&mut rng),
        }
    }

    fn prompt(&self, e: &Exchange) -> Vec<Frame> {
        let [a, c, b, q] = e.prompt;
        let f = self.filler;
        match self.layout[e.cue] {
            0 => vec![a, c, b, q],
            1 => vec![c, a, b, f, q],
            2 => vec![a, f, c, b, f, q],
            3 => vec![a, f, b, f, c, f, q],
            _ => unreachable!(),
        }
    }
}

fn position(x: &[Frame], name: Frame) -> (usize, usize) {
    let i = x.iter().position(|&v| v == name).expect("name present");
    (i, x.len() - i)
}

#[derive(Default, Serialize)]
struct Transfer {
    same_cue: Probes,
    fixed_delay: Probes,
    moved_delay: Probes,
    moved_both: Probes,
    pair: Probes,
    leading: Probes,
    internal: Probes,
}

fn probe(f: &Forms, cue: usize, base: &[Model; 2], t: &mut Transfer) {
    let s = &f.study;
    let w = &s.world;
    let name = |i: usize, swap: bool| (s.new[i].0, s.new[i ^ usize::from(swap)].1);
    let introduction = |swap| exchange(s.template(cue), name(0, swap), name(1, swap));
    let teaching_prompt = f.prompt(&introduction(false));
    let copies = std::array::from_fn(|i| {
        let mut n = base[i / 2].clone();
        let line = introduction(i % 2 == 1);
        lesson(&mut n, &teaching_prompt, &line.replies[i / 2], w.stop, None);
        n
    });
    for next in 0..4 {
        let template = s.template(next);
        for id in 0..2 {
            for reverse in [false, true] {
                let [a, b] = [false, true]
                    .map(|swap| arrange(template, name(id, swap), w.names[1], reverse));
                let x = f.prompt(&a);
                let score =
                    |p: &mut Probes, prompt: &[Frame]| p.check_prompt(&copies, w, prompt, &a, &b);
                let was = position(&teaching_prompt, name(id, false).0);
                let now = position(&x, name(id, false).0);
                if next == cue {
                    score(&mut t.same_cue, &x);
                } else if was.1 == now.1 {
                    score(&mut t.fixed_delay, &x);
                } else {
                    score(&mut t.moved_delay, &x);
                    if was.0 != now.0 {
                        score(&mut t.moved_both, &x);
                    }
                }
                let mut extra = x.clone();
                extra.insert(0, w.unknown);
                score(&mut t.leading, &extra);
                let mut extra = x;
                extra.insert(extra.len() - 1, w.unknown);
                score(&mut t.internal, &extra);
            }
            if cue != next || id != 0 {
                let [a, b] = [false, true]
                    .map(|swap| exchange(template, name(id, swap), name(1 - id, swap)));
                let x = f.prompt(&a);
                assert_ne!(x, teaching_prompt);
                t.pair.check_prompt(&copies, w, &x, &a, &b);
            }
        }
    }
}

#[derive(Serialize)]
struct Run {
    method: Kind,
    online: Score,
    online_replies: Replies,
    held: Replies,
    #[serde(flatten)]
    transfer: Transfer,
}

fn trial(f: &Forms, method: Kind) -> Run {
    let mut s = Scores::default();
    let base = std::array::from_fn(|i| train(&f.study.world, method, i, &mut s, |e| f.prompt(e)));
    let mut transfer = Transfer::default();
    for cue in 0..4 {
        probe(f, cue, &base, &mut transfer);
    }
    Run {
        method,
        online: s.online,
        online_replies: s.online_replies,
        held: s.held,
        transfer,
    }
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
        let f = Forms::new(seed);
        let runs: Vec<_> = CREDIT_ARMS
            .into_iter()
            .map(|kind| trial(&f, kind))
            .collect();
        if json {
            println!(
                "{}",
                serde_json::json!({"seed":seed,"layout":f.layout,"runs":runs})
            );
        } else {
            println!(
                "Seed {seed} · forms per cue {:?} · paired replies include stop",
                f.layout
            );
            println!(
                "method            moved   both moved   new pairs/28   leading/64   internal/64"
            );
            for r in runs {
                let t = r.transfer;
                println!(
                    "{:<16} {:>6} {:>12} {:>14} {:>12} {:>13}",
                    format!("{:?}", r.method),
                    t.moved_delay.joint,
                    t.moved_both.joint,
                    t.pair.joint,
                    t.leading.joint,
                    t.internal.joint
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
    fn layout_changes_are_independent_of_the_new_labels() {
        for seed in (42..=44).chain(103001..=103016).chain(104001..=104016) {
            let f = Forms::new(seed);
            let s = &f.study;
            assert_eq!(f.layout.into_iter().collect::<BTreeSet<_>>().len(), 4);
            let w = &s.world;
            let mut old: BTreeSet<_> = w
                .lessons
                .iter()
                .flat_map(|l| l.prompt.iter().chain(&l.replies[0]))
                .copied()
                .collect();
            for v in [w.stop, w.unknown, f.filler] {
                assert!(old.insert(v));
            }
            for (x, y) in s.new {
                assert!(old.insert(x) && old.insert(y));
            }
            for l in w.lessons.iter().chain(&w.probes) {
                let prompt = f.prompt(l);
                assert_eq!(prompt.len(), 4 + f.layout[l.cue]);
                assert_eq!(prompt.last(), Some(&l.prompt[3]));
                assert!(
                    prompt.len() + 1 + l.replies[0].len() <= brain_core::sequence::delay::WINDOW
                );
            }
        }
    }
}
