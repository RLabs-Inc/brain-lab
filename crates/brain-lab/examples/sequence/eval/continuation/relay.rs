//! Teach several names once, then ask about both directions and every cue.
//! The two teachers, shuffled lessons and label permutations live here only.
pub(crate) mod forms;
mod models;
use super::{
    generate, random_frame, support::exchange, Exchange, Frame, Generation, Replies, Score, World,
};
use models::Model;
use rand::{rngs::StdRng, SeedableRng};
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Kind {
    Relay,
    Previous,
    Table,
    Symbols,
    NoGates,
    NoLinks,
    Frozen,
    Shuffled,
    Selected,
    Shifted,
    ScrambledCredit,
    CountCredit,
    Paired,
    PairedShifted,
}
const ARMS: [Kind; 8] = [
    Kind::Relay,
    Kind::Previous,
    Kind::Table,
    Kind::Symbols,
    Kind::NoGates,
    Kind::NoLinks,
    Kind::Frozen,
    Kind::Shuffled,
];
const CREDIT_ARMS: [Kind; 6] = [
    Kind::Selected,
    Kind::Relay,
    Kind::Shifted,
    Kind::Previous,
    Kind::ScrambledCredit,
    Kind::CountCredit,
];
type Name = (Frame, Frame);

struct Study {
    world: World,
    new: [Name; 4],
}

impl Study {
    fn new(seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed ^ 0x2305_ab93_dc19_0761);
        Self {
            world: World::new(seed),
            new: std::array::from_fn(|_| (random_frame(&mut rng), random_frame(&mut rng))),
        }
    }

    fn template(&self, cue: usize) -> &Exchange {
        self.world.probes.iter().find(|l| l.cue == cue).unwrap()
    }

    fn name(&self, index: usize, shifted: bool) -> Name {
        (
            self.new[index].0,
            self.new[(index + usize::from(shifted)) % self.new.len()].1,
        )
    }
}

fn arrange(template: &Exchange, new: Name, known: Name, reverse: bool) -> Exchange {
    if reverse {
        exchange(template, known, new)
    } else {
        exchange(template, new, known)
    }
}

fn ask(n: &Model, x: &[Frame], w: &World) -> Generation {
    generate(x, w.stop, |h| n.predict(h))
}

fn lesson(
    n: &mut Model,
    prompt: &[Frame],
    reply: &[Frame],
    stop: Frame,
    mut score: Option<&mut Score>,
) {
    let mut prior = Vec::new();
    for &e in prompt.iter().chain(reply).chain([&stop]) {
        if let Some(s) = score.as_deref_mut() {
            s.add(n.predict(&prior), e);
        }
        n.observe(&prior, e);
        prior.push(e);
    }
}

#[derive(Default, Serialize)]
struct Probes {
    joint: usize,
    raw: Replies,
}

impl Probes {
    fn check(&mut self, models: &[Model; 4], w: &World, make: impl Fn(bool) -> Exchange) {
        let a = make(false);
        let b = make(true);
        self.check_prompt(models, w, &a.prompt, &a, &b);
    }

    fn check_prompt(
        &mut self,
        models: &[Model; 4],
        w: &World,
        prompt: &[Frame],
        a: &Exchange,
        b: &Exchange,
    ) {
        assert_eq!(a.prompt, b.prompt);
        assert_ne!(a.replies[0], b.replies[0]);
        let mut ok = true;
        for (i, n) in models.iter().enumerate() {
            let expected = if i % 2 == 0 { a } else { b };
            ok &= self
                .raw
                .score(ask(n, prompt, w), Some(&expected.replies[i / 2]));
        }
        self.joint += usize::from(ok);
    }
}

#[derive(Default, Serialize)]
struct JointLesson {
    reversed: Probes,
    other: Probes,
    other_reversed: Probes,
    pair: Probes,
}

#[derive(Default, Serialize)]
struct Scores {
    #[serde(skip_serializing_if = "Option::is_none")]
    joint_lesson: Option<JointLesson>,
    online: Score,
    online_replies: Replies,
    held: Replies,
    before: Replies,
    same: Probes,
    reversed: Probes,
    other: Probes,
    other_reversed: Probes,
    together: Probes,
    ambiguous: Probes,
    retained: Replies,
    unknown: Replies,
    unknown_cue: Replies,
    reordered: Replies,
}

fn train(
    w: &World,
    kind: Kind,
    teacher: usize,
    stats: &mut Scores,
    form: impl Fn(&Exchange) -> Vec<Frame>,
) -> Model {
    let mut n = Model::new(kind);
    if kind != Kind::Frozen {
        for (i, l) in w.lessons.iter().enumerate() {
            let j = if matches!(kind, Kind::Shuffled | Kind::ScrambledCredit) {
                w.scrambled[i]
            } else {
                i
            };
            let answer = &w.lessons[j].replies[teacher];
            let prompt = form(l);
            stats
                .online_replies
                .score(ask(&n, &prompt, w), Some(answer));
            lesson(&mut n, &prompt, answer, w.stop, Some(&mut stats.online));
        }
    }
    for l in &w.probes {
        stats
            .held
            .score(ask(&n, &form(l), w), Some(&l.replies[teacher]));
    }
    n
}

fn introduce(
    s: &Study,
    template: &Exchange,
    reverse: bool,
    base: &[Model; 2],
    kind: Kind,
    stats: &mut Scores,
) {
    let w = &s.world;
    let models: [Model; 4] = std::array::from_fn(|i| {
        let teacher = i / 2;
        let mut n = base[teacher].clone();
        for id in 0..s.new.len() {
            let l = arrange(template, s.name(id, i % 2 == 1), w.names[0], reverse);
            stats
                .before
                .score(ask(&n, &l.prompt, w), Some(&l.replies[teacher]));
            if kind != Kind::Frozen {
                lesson(&mut n, &l.prompt, &l.replies[teacher], w.stop, None);
            }
        }
        n
    });
    for cue in 0..4 {
        let probe = s.template(cue);
        for id in 0..s.new.len() {
            for &partner in &w.names[1..=2] {
                for changed in [false, true] {
                    let batch = match (cue == template.cue, changed) {
                        (true, false) => &mut stats.same,
                        (true, true) => &mut stats.reversed,
                        (false, false) => &mut stats.other,
                        (false, true) => &mut stats.other_reversed,
                    };
                    batch.check(&models, w, |shift| {
                        arrange(probe, s.name(id, shift), partner, reverse ^ changed)
                    });
                }
            }
            for j in 0..s.new.len() {
                if id == j {
                    continue;
                }
                stats.together.check(&models, w, |shift| {
                    exchange(probe, s.name(id, shift), s.name(j, shift))
                });
            }
        }
    }
    for (i, n) in models.iter().enumerate() {
        for l in &w.probes {
            stats
                .retained
                .score(ask(n, &l.prompt, w), Some(&l.replies[i / 2]));
        }
        for (id, &(x, _)) in s.new.iter().enumerate() {
            let [a, c, b, q] = arrange(s.template(id), s.new[id], w.names[1], reverse).prompt;
            stats.unknown.score(ask(n, &[w.unknown, c, x, q], w), None);
            stats
                .unknown_cue
                .score(ask(n, &[a, w.unknown, b, q], w), None);
            stats.reordered.score(ask(n, &[a, b, c, q], w), None);
        }
    }
}

fn ambiguous(s: &Study, template: &Exchange, base: &[Model; 2], kind: Kind, stats: &mut Scores) {
    let w = &s.world;
    let name = |index: usize, swap: bool| (s.new[index].0, s.new[index ^ usize::from(swap)].1);
    let models = std::array::from_fn(|i| {
        let mut n = base[i / 2].clone();
        let line = exchange(template, name(0, i % 2 == 1), name(1, i % 2 == 1));
        if kind != Kind::Frozen {
            lesson(&mut n, &line.prompt, &line.replies[i / 2], w.stop, None);
        }
        n
    });
    for id in 0..2 {
        stats.ambiguous.check(&models, w, |swap| {
            arrange(template, name(id, swap), w.names[1], id == 1)
        });
    }
    if let Some(extra) = &mut stats.joint_lesson {
        for cue in 0..4 {
            let probe = s.template(cue);
            for id in 0..2 {
                for changed in [false, true] {
                    let bucket = match (cue == template.cue, changed) {
                        (true, false) => continue, // Already in the original ambiguity test.
                        (true, true) => &mut extra.reversed,
                        (false, false) => &mut extra.other,
                        (false, true) => &mut extra.other_reversed,
                    };
                    bucket.check(&models, w, |swap| {
                        arrange(probe, name(id, swap), w.names[1], (id == 1) ^ changed)
                    });
                }
                if cue != template.cue || id != 0 {
                    // Exclude exact replay of the teaching pair.
                    extra.pair.check(&models, w, |swap| {
                        exchange(probe, name(id, swap), name(1 - id, swap))
                    });
                }
            }
        }
    }
}

#[derive(Serialize)]
struct Run {
    method: Kind,
    #[serde(flatten)]
    stats: Scores,
}

fn compare(s: &Study, method: Kind, credit: bool) -> Run {
    let mut stats = Scores {
        joint_lesson: credit.then(JointLesson::default),
        ..Scores::default()
    };
    let base =
        std::array::from_fn(|t| train(&s.world, method, t, &mut stats, |l| l.prompt.to_vec()));
    for cue in 0..4 {
        let template = s.template(cue);
        for reverse in [false, true] {
            introduce(s, template, reverse, &base, method, &mut stats);
        }
        ambiguous(s, template, &base, method, &mut stats);
    }
    Run { method, stats }
}

pub fn run(
    seed: u64,
    seeds: u32,
    json: bool,
    credit: bool,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    seed.checked_add(u64::from(seeds - 1))
        .ok_or("seed range overflow")?;
    for i in 0..seeds {
        let seed = seed + u64::from(i);
        let s = Study::new(seed);
        let arms: &[Kind] = if credit { &CREDIT_ARMS } else { &ARMS };
        let runs: Vec<_> = arms.iter().map(|&m| compare(&s, m, credit)).collect();
        if json {
            println!("{}", serde_json::json!({"seed":seed,"runs":runs}));
        } else if credit {
            println!(
                "Seed {seed} · two words introduced together · both teachers and both assignments"
            );
            println!("method             same/8    reversed/8    other/24    both changed/24    new pairs/28");
            for r in runs {
                let j = r.stats.joint_lesson.unwrap();
                println!(
                    "{:<17} {:>7} {:>13} {:>11} {:>18} {:>15}",
                    format!("{:?}", r.method),
                    r.stats.ambiguous.joint,
                    j.reversed.joint,
                    j.other.joint,
                    j.other_reversed.joint,
                    j.pair.joint
                );
            }
        } else {
            println!("Seed {seed} · exact including stop under two teachers and two assignments");
            println!("method      same/64   reversed/64   other/192   other reversed/192   two new/384   co-taught/8");
            for r in runs {
                let t = r.stats;
                println!(
                    "{:<11} {:>7} {:>13} {:>11} {:>20} {:>13} {:>13}",
                    format!("{:?}", r.method),
                    t.same.joint,
                    t.reversed.joint,
                    t.other.joint,
                    t.other_reversed.joint,
                    t.together.joint,
                    t.ambiguous.joint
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
    fn new_bindings_are_opaque_and_the_held_partners_never_taught() {
        for seed in (42..=44).chain(101001..=101016).chain(102001..=102016) {
            let s = Study::new(seed);
            let w = &s.world;
            let mut words: BTreeSet<_> = w
                .lessons
                .iter()
                .flat_map(|l| l.prompt.iter().chain(&l.replies[0]))
                .copied()
                .collect();
            assert!(words.insert(w.stop) && words.insert(w.unknown));
            for &(x, y) in &s.new {
                assert!(words.insert(x) && words.insert(y));
            }
            let original: BTreeSet<_> = (0..4).map(|i| s.name(i, false).1).collect();
            assert_eq!(original, (0..4).map(|i| s.name(i, true).1).collect());
            for c in 0..4 {
                for rev in [false, true] {
                    for id in 0..4 {
                        let a = arrange(s.template(c), s.name(id, false), w.names[0], rev);
                        let b = arrange(s.template(c), s.name(id, true), w.names[0], rev);
                        assert_eq!(a.prompt, b.prompt);
                        assert_ne!(a.replies, b.replies);
                        assert!(w.names[1..=2].iter().all(|p| !a.prompt.contains(&p.0)));
                    }
                }
            }
        }
    }
}
