//! Only the evaluator knows a volley is an ending, a name, or a mistake.
pub(crate) mod frontier;
mod ordering;
use super::{generate, End, Frame, Learner, Method, World};
use crate::propagation::{paced, release, teach, Trace, TICKS};
use brain_core::sequence::{
    delay::wave::{Path, Volley, Wave},
    State, ACTIVE,
};
use serde::Serialize;
use std::error::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Arm {
    IgnoreQuiet,
    Intact,
    Open,
    NoReturn,
    Clear,
    Frozen,
    Shuffled,
    Symbols,
}

enum Model {
    Circuit(Wave, Path),
    Symbols(Learner, Frame),
}

impl Model {
    fn new(arm: Arm, stop: Frame) -> Result<Self, Box<dyn Error>> {
        let path = match arm {
            Arm::Symbols => return Ok(Self::Symbols(Learner::new(Method::WholeSymbol)?, stop)),
            Arm::Open => Path::Open,
            Arm::NoReturn => Path::NoReturn,
            Arm::Clear => Path::Clear,
            _ => Path::Intact,
        };
        Ok(Self::Circuit(Wave::default(), path))
    }

    fn present(&self, prompt: &[Frame], gap: usize) -> Trace {
        match self {
            Self::Circuit(n, path) => {
                let mut ticks = paced(prompt);
                for _ in 0..gap {
                    ticks.insert(ticks.len() - 1, None);
                }
                release(n, *path, &ticks)
            }
            Self::Symbols(n, stop) => {
                // The reference is event-driven. Ignore physical gaps and
                // render the host's predictions at the usual two-tick pace.
                let mut reply = generate(prompt, *stop, |history| n.predict(history));
                if reply.end == End::Stop {
                    reply.words.push(*stop);
                }
                let mut output = [Volley::default(); TICKS];
                for (i, event) in reply.words.into_iter().enumerate() {
                    output[2 * i + 1] = event.into();
                }
                Trace {
                    output,
                    premature: false,
                }
            }
        }
    }

    fn teach(&mut self, events: &[Frame], quiet: bool) -> Result<(), Box<dyn Error>> {
        match self {
            Self::Circuit(n, _) => teach(n, events, quiet),
            Self::Symbols(n, _) => {
                let mut state = State::default();
                for (i, &event) in events.iter().enumerate() {
                    n.observe(&mut state, &events[..i], event)?;
                }
            }
        }
        Ok(())
    }
}

#[derive(Default, Serialize, Clone, Copy)]
struct Hit {
    first: bool,
    second: bool,
    words: bool,
    exact: bool,
}

#[derive(Default, Serialize)]
struct Scores {
    trials: usize,
    first: usize,
    second: usize,
    words: usize,
    through_end: usize,
    extra_end_only: usize,
    exact: usize,
    silent: usize,
    mixed: usize,
    late: usize,
    premature: usize,
}

impl Scores {
    fn score(&mut self, trace: Trace, reply: &[Frame], stop: Frame, name: usize) -> Hit {
        let ticks = &trace.output;
        let first = ticks[2 * name + 1].frame() == Some(reply[name]);
        let second = ticks[2 * reply.len() - 1].frame() == reply.last().copied();
        let length = 2 * reply.len();
        let words = ticks[..length]
            .as_chunks::<2>()
            .0
            .iter()
            .zip(reply)
            .all(|(pair, &y)| pair[0].count() == 0 && pair[1].frame() == Some(y));
        let through_end =
            words && ticks[length].count() == 0 && ticks[length + 1].frame() == Some(stop);
        let quiet = |v: &Volley| v.count() == 0;
        let exact = through_end && ticks[length + 2..].iter().all(quiet);
        self.trials += 1;
        self.first += usize::from(first);
        self.second += usize::from(second);
        self.words += usize::from(words);
        self.through_end += usize::from(through_end);
        self.extra_end_only += usize::from(
            through_end
                && !exact
                && ticks[length + 2..]
                    .iter()
                    .all(|v| quiet(v) || v.frame() == Some(stop)),
        );
        self.exact += usize::from(exact);
        self.silent += usize::from(ticks.iter().all(quiet));
        self.mixed += usize::from(ticks.iter().any(|v| v.count() > ACTIVE));
        self.late += usize::from(!ticks[TICKS - 6..].iter().all(quiet));
        self.premature += usize::from(trace.premature);
        Hit {
            first,
            second,
            words,
            exact,
        }
    }
}

#[derive(Default, Serialize)]
struct Groups {
    held: usize,
    gap: usize,
    two_quiet: usize,
    inserted: usize,
}

#[derive(Default, Serialize)]
struct Stats {
    online: Scores,
    replay: Scores,
    held: Scores,
    gap: Scores,
    two_quiet: Scores,
    inserted: Scores,
    groups: Groups,
    unknown_name: usize,
    unknown_cue: usize,
    unknown_all: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    swap: Option<ordering::Swap>,
    #[serde(skip_serializing_if = "Option::is_none")]
    opener: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    detectors: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    quiet_only: Option<usize>,
}

#[derive(Default, Serialize)]
struct Change {
    lost: usize,
    gained: usize,
}

impl Change {
    fn add(&mut self, before: bool, after: bool) {
        self.lost += usize::from(before && !after);
        self.gained += usize::from(!before && after);
    }
}

#[derive(Default, Serialize)]
struct CutEffect {
    first: Change,
    second: Change,
    words: Change,
    exact: Change,
}

#[derive(Serialize)]
struct Report {
    method: Arm,
    #[serde(flatten)]
    stats: Stats,
    #[serde(skip_serializing_if = "Option::is_none")]
    cut_effect: Option<CutEffect>,
}

fn active(t: Trace) -> usize {
    usize::from(t.premature || t.output.iter().any(|x| x.count() > 0))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Study {
    Propagation,
    Quiet,
    Ordering,
}

fn measure(w: &World, arm: Arm, study: Study) -> Result<(Stats, Vec<Hit>), Box<dyn Error>> {
    let mut s = Stats::default();
    let name = usize::from(study == Study::Ordering);
    let quiet = study != Study::Propagation && arm != Arm::IgnoreQuiet;
    let mut held = Vec::new();
    // Adjacent probes have opposing directions. Keep successes paired by item.
    let mut both = vec![[true; 4]; w.probes.len()];
    let [a, b, c] = [w.unknown, w.novel_label, w.alternate_label];
    for teacher in 0..2 {
        let mut m = Model::new(arm, w.stop)?;
        for (i, lesson) in w.lessons.iter().enumerate() {
            let j = if arm == Arm::Shuffled {
                w.scrambled[i]
            } else {
                i
            };
            let y = &w.lessons[j].replies[teacher];
            s.online
                .score(m.present(&lesson.prompt, 0), y, w.stop, name);
            if arm != Arm::Frozen {
                let mut line = lesson.prompt.to_vec();
                line.extend(y);
                line.push(w.stop);
                m.teach(&line, quiet)?;
            }
        }
        if let Model::Circuit(n, _) = &m {
            if study != Study::Propagation {
                *s.detectors.get_or_insert(0) += n.recruited();
            }
            if quiet {
                *s.quiet_only.get_or_insert(0) += n.quiet_only();
            }
            if study == Study::Ordering && arm == Arm::Intact {
                let swap = s.swap.get_or_insert_with(Default::default);
                for l in &w.probes {
                    swap.check(w, n, l, teacher);
                }
            }
        }
        for l in &w.lessons {
            s.replay
                .score(m.present(&l.prompt, 0), &l.replies[teacher], w.stop, name);
        }
        for (l, pass) in w.probes.iter().zip(&mut both) {
            let [x, cue, y, q] = l.prompt;
            let expected = &l.replies[teacher];
            let trace = m.present(&l.prompt, 0);
            if study == Study::Ordering {
                *s.opener.get_or_insert(0) +=
                    usize::from(trace.output[1].frame() == Some(expected[0]));
            }
            let hit = s.held.score(trace, expected, w.stop, name);
            held.push(hit);
            pass[0] &= hit.exact;
            pass[1] &= s
                .gap
                .score(m.present(&l.prompt, 1), expected, w.stop, name)
                .exact;
            pass[2] &= s
                .two_quiet
                .score(m.present(&l.prompt, 2), expected, w.stop, name)
                .exact;
            pass[3] &= s
                .inserted
                .score(m.present(&[x, cue, y, a, q], 0), expected, w.stop, name)
                .exact;
            s.unknown_name += active(m.present(&[a, cue, y, q], 0));
            s.unknown_cue += active(m.present(&[x, a, y, q], 0));
            s.unknown_all += active(m.present(&[a, b, c, a], 0));
        }
    }
    let groups = |j: usize| {
        both.as_chunks::<2>()
            .0
            .iter()
            .filter(|pair| pair[0][j] && pair[1][j])
            .count()
    };
    s.groups = Groups {
        held: groups(0),
        gap: groups(1),
        two_quiet: groups(2),
        inserted: groups(3),
    };
    Ok((s, held))
}

fn study(world: &World, experiment: Study) -> Result<Vec<Report>, Box<dyn Error>> {
    let mut runs = Vec::new();
    let mut intact = Vec::<Hit>::new();
    for method in [
        Arm::Intact,
        Arm::IgnoreQuiet,
        Arm::Open,
        Arm::NoReturn,
        Arm::Clear,
        Arm::Frozen,
        Arm::Shuffled,
        Arm::Symbols,
    ] {
        if method == Arm::IgnoreQuiet && experiment == Study::Propagation {
            continue;
        }
        let (stats, hits) = measure(world, method, experiment)?;
        let mut cut_effect = None;
        if method == Arm::Intact {
            intact = hits;
        } else if method == Arm::NoReturn {
            let mut change = CutEffect::default();
            for (x, y) in intact.iter().zip(hits) {
                change.first.add(x.first, y.first);
                change.second.add(x.second, y.second);
                change.words.add(x.words, y.words);
                change.exact.add(x.exact, y.exact);
            }
            cut_effect = Some(change);
        }
        runs.push(Report {
            method,
            stats,
            cut_effect,
        });
    }
    Ok(runs)
}

pub fn run(seed: u64, seeds: u32, json: bool, experiment: Study) -> Result<(), Box<dyn Error>> {
    let last = seed
        .checked_add(u64::from(seeds - 1))
        .ok_or("seed range overflow")?;
    for seed in seed..=last {
        let world = if experiment == Study::Ordering {
            ordering::two_cues(seed)
        } else {
            World::new(seed)
        };
        let runs = study(&world, experiment)?;
        if json {
            println!("{}", serde_json::json!({"seed":seed,"runs":runs}));
        } else {
            println!("Seed {seed} · both teachers · online /576 · held /480 · groups /120");
            println!("path       online  words   end  exact  mixed   late  groups  gap  inserted");
            for r in runs {
                let s = r.stats;
                let h = s.held;
                println!(
                    "{:<10} {:>6} {:>6} {:>5} {:>6} {:>6} {:>6} {:>7} {:>4} {:>9}",
                    format!("{:?}", r.method),
                    s.online.exact,
                    h.words,
                    h.through_end,
                    h.exact,
                    h.mixed,
                    h.late,
                    s.groups.held,
                    s.groups.gap,
                    s.groups.inserted
                );
                if let Some(swap) = s.swap {
                    println!(
                        "  First volley intervention · own {} · switched {} · trials {}",
                        swap.sham, swap.switched, swap.trials
                    );
                }
                if let Some(c) = r.cut_effect {
                    println!("  Lost after cutting feedback · first {} · second {} · full {} · gained {}",c.first.lost,c.second.lost,c.exact.lost,c.exact.gained);
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn right_words_do_not_excuse_a_second_ending_or_a_stray_spike() {
        let w = World::new(42);
        let answer = &w.probes[0].replies[0];
        let mut output = [Volley::default(); TICKS];
        for (i, &f) in answer.iter().chain([&w.stop]).enumerate() {
            output[2 * i + 1] = f.into();
        }
        let mut s = Scores::default();
        let trace = |output| Trace {
            output,
            premature: false,
        };
        assert!(s.score(trace(output), answer, w.stop, 0).exact);
        output[TICKS - 1] = w.stop.into();
        assert!(!s.score(trace(output), answer, w.stop, 0).exact);
        output[TICKS - 1] = w.unknown.into();
        assert!(!s.score(trace(output), answer, w.stop, 0).exact);
        output[0] = w.stop.into();
        assert!(!s.score(trace(output), answer, w.stop, 0).words);
        assert_eq!(
            (s.exact, s.through_end, s.extra_end_only, s.late),
            (1, 3, 1, 3)
        );
    }
}
