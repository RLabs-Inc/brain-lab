//! A growing session, using the chat grammar and checkpoint just like a user.
//! The answer key lives here and is never passed to Session::turn.
mod audit;

use super::{checkpoint::Checkpoint, Reply, Session};
use brain_core::{BrainError, Result};
use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

/// Measure recall, corrections, follow-ups and multi-hop questions across a restart.
#[derive(Debug, Clone, clap::Args)]
pub struct EvalArgs {
    /// Hold questions fixed and test what happens when learned evidence is removed
    #[arg(long, conflicts_with = "facts")]
    audit: bool,
    /// Initial facts per session, including relationship links
    #[arg(long, default_value_t = 1000, value_parser = clap::value_parser!(u32).range(12..))]
    facts: u32,
    /// First seed for both the dialogue and the session
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Consecutive independent sessions to evaluate
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
    seeds: u32,
    /// Use the Metal spiking backend
    #[arg(long)]
    spiking: bool,
    /// Emit one JSON object per seed
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Probe {
    group: &'static str,
    question: String,
    before: Reply,
    replacement: Option<Reply>,
}

impl Probe {
    fn answer(group: &'static str, question: String, value: &str, update: Option<&str>) -> Self {
        Self {
            group,
            question,
            before: Reply::Answer(value.into()),
            replacement: update.map(|v| Reply::Answer(v.into())),
        }
    }

    fn expected(&self, updated: bool) -> &Reply {
        if updated {
            self.replacement.as_ref().unwrap_or(&self.before)
        } else {
            &self.before
        }
    }

    fn group(&self, updated: bool) -> &'static str {
        match (updated, self.group, &self.replacement) {
            (true, "repeated" | "unique" | "link", None) => "untouched",
            (true, "link", Some(_)) => "changed link",
            (true, "repeated" | "unique", Some(_)) => "changed like",
            _ => self.group,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Dialogue {
    facts: Vec<String>,
    corrections: Vec<String>,
    probes: Vec<Probe>,
}

fn dialogue(n: usize, seed: u64) -> Dialogue {
    let mut rng = StdRng::seed_from_u64(seed);
    // Two paths are needed even in a smoke test so rewiring always changes the answer.
    let paths = (n / 12).max(2);
    let flat = n - paths * 3;
    let mut names: Vec<_> = (0..n + paths).map(|i| format!("p{i}")).collect();
    names.shuffle(&mut rng);
    let mut values: Vec<_> = (0..n).map(|i| format!("v{i}")).collect();
    values.shuffle(&mut rng);

    let mut facts = Vec::with_capacity(n);
    let mut corrections = Vec::new();
    let mut probes = Vec::new();
    for i in 0..flat {
        let owner = &names[i];
        let (group, value) = if i % 2 == 0 {
            (
                "repeated",
                format!("common{}", (i / 2) % (flat / 16).clamp(1, 8)),
            )
        } else {
            ("unique", values[i].clone())
        };
        facts.push(format!("{owner} likes {value}."));
        let updated = (i % 5 == 0).then(|| {
            let new = format!("new{}", values[i]);
            corrections.push(format!("{owner} likes {new}."));
            new
        });
        probes.push(Probe::answer(
            group,
            format!("What does {owner} like?"),
            &value,
            updated.as_deref(),
        ));
    }

    let roots = &names[flat..flat + paths];
    let sons = &names[flat + paths..flat + 2 * paths];
    let friends = &names[flat + 2 * paths..n];
    let likes = &values[flat..flat + paths];
    // Change subject and answer, using only unchanged preferences. Echoing
    // the previous answer must fail. Keep each pair adjacent in the replay.
    let followups: Vec<_> = probes
        .iter()
        .filter(|p| p.replacement.is_none())
        .zip(friends.iter().zip(likes))
        .flat_map(|(lead, (friend, like))| {
            [
                Probe {
                    group: "lead-in",
                    ..lead.clone()
                },
                Probe::answer("follow-up", format!("What about {friend}?"), like, None),
            ]
        })
        .collect();
    for i in 0..paths {
        let next = (i + 1) % paths;
        let (root, son, friend, new_friend) = (&roots[i], &sons[i], &friends[i], &friends[next]);
        facts.push(format!("{son} is {root}'s son."));
        facts.push(format!("{friend} is {son}'s friend."));
        facts.push(format!("{friend} likes {}.", likes[i]));
        corrections.push(format!("{new_friend} is {son}'s friend."));
        probes.push(Probe::answer(
            "link",
            format!("Who is {root}'s son?"),
            son,
            None,
        ));
        probes.push(Probe::answer(
            "link",
            format!("Who is {son}'s friend?"),
            friend,
            Some(new_friend),
        ));
        probes.push(Probe::answer(
            "unique",
            format!("What does {friend} like?"),
            &likes[i],
            None,
        ));

        // Only the individual edges were taught. Both questions stay fixed
        // when the middle edge changes and the terminal preference is untouched.
        probes.push(Probe::answer(
            "two hops",
            format!("Who is {root}'s son's friend?"),
            friend,
            Some(new_friend),
        ));
        probes.push(Probe::answer(
            "three hops",
            format!("What does {root}'s son's friend like?"),
            &likes[i],
            Some(&likes[next]),
        ));
        for (group, name) in [("unseen name", &names[n + i]), ("unset like", son)] {
            probes.push(Probe {
                group,
                question: format!("What does {name} like?"),
                before: Reply::Unknown,
                replacement: None,
            });
        }
    }
    facts.shuffle(&mut rng);
    corrections.shuffle(&mut rng);
    probes.shuffle(&mut rng);
    probes.extend(followups);
    Dialogue {
        facts,
        corrections,
        probes,
    }
}

#[derive(Default, Serialize)]
struct Count {
    hits: usize,
    total: usize,
}

impl Count {
    fn add(&mut self, hit: bool) {
        self.total += 1;
        self.hits += usize::from(hit);
    }
}

impl std::fmt::Display for Count {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}", self.hits, self.total)
    }
}

#[derive(Default, Serialize)]
struct Score {
    #[serde(flatten)]
    exact: Count,
    unknown_replies: usize,
    stale_answers: usize,
    best_constant: usize,
    #[serde(skip)]
    frequencies: HashMap<String, usize>,
}

impl Score {
    fn record(&mut self, probe: &Probe, updated: bool, reply: &Reply) {
        let target = probe.expected(updated);
        self.exact.add(reply == target);
        self.unknown_replies += usize::from(*reply == Reply::Unknown);
        self.stale_answers +=
            usize::from(updated && probe.replacement.is_some() && reply == &probe.before);
        let key = match target {
            Reply::Answer(value) => value.as_str(),
            Reply::Unknown => "",
            _ => unreachable!("only exact answers and unknowns are targets"),
        };
        let count = self.frequencies.entry(key.into()).or_default();
        *count += 1;
        self.best_constant = self.best_constant.max(*count);
    }
}

#[derive(Serialize)]
struct Latency {
    turns: usize,
    p50_us: f64,
    p95_us: f64,
    max_us: f64,
}

impl Latency {
    fn from(mut samples: Vec<u64>) -> Self {
        samples.sort_unstable();
        let turns = samples.len();
        let quantile = |p: usize| samples[(turns * p).div_ceil(100) - 1] as f64 / 1000.0;
        Self {
            turns,
            p50_us: quantile(50),
            p95_us: quantile(95),
            max_us: quantile(100),
        }
    }
}

fn turn(session: &mut Session, text: &str, samples: &mut Vec<u64>) -> Result<Reply> {
    let start = Instant::now();
    let reply = session.turn(text)?;
    samples.push(start.elapsed().as_nanos() as u64);
    Ok(reply)
}

fn teach(session: &mut Session, facts: &[String], samples: &mut Vec<u64>) -> Result<Count> {
    let mut learned = Count::default();
    for fact in facts {
        learned.add(turn(session, fact, samples)? == Reply::Learned);
    }
    Ok(learned)
}

type Scores = BTreeMap<&'static str, Score>;

fn ask(
    session: &mut Session,
    probes: &[Probe],
    updated: bool,
    samples: &mut Vec<u64>,
) -> Result<(Scores, Vec<Reply>)> {
    let mut scores = Scores::new();
    let mut replies = Vec::with_capacity(probes.len());
    for probe in probes {
        let reply = turn(session, &probe.question, samples)?;
        scores
            .entry(probe.group(updated))
            .or_default()
            .record(probe, updated, &reply);
        replies.push(reply);
    }
    Ok((scores, replies))
}

#[derive(Serialize)]
struct Report {
    seed: u64,
    spiking: bool,
    writes: Count,
    corrections: Count,
    before: Scores,
    after: Scores,
    both_correct: BTreeMap<&'static str, Count>,
    reloaded: Scores,
    reload_parity: Count,
    focus_cleared: bool,
    write_latency: Latency,
    question_latency: Latency,
    save_ms: f64,
    load_ms: f64,
    checkpoint_bytes: u64,
}

fn evaluate(seed: u64, facts: usize, spiking: bool) -> Result<Report> {
    let dialogue = dialogue(facts, seed);
    let mut session = Session::new(seed, spiking)?;
    let mut write_times = Vec::new();
    let mut question_times = Vec::new();
    let writes = teach(&mut session, &dialogue.facts, &mut write_times)?;
    let (before, first) = ask(&mut session, &dialogue.probes, false, &mut question_times)?;
    let corrections = teach(&mut session, &dialogue.corrections, &mut write_times)?;
    let (after, second) = ask(&mut session, &dialogue.probes, true, &mut question_times)?;

    let mut both_correct = BTreeMap::<_, Count>::new();
    for ((probe, old), new) in dialogue.probes.iter().zip(first).zip(&second) {
        if let Some(target) = &probe.replacement {
            both_correct
                .entry(probe.group(true))
                .or_default()
                .add(old == probe.before && new == target);
        }
    }

    let dir = tempfile::tempdir()?;
    let path = dir.path().join("session.brain");
    let start = Instant::now();
    session.save(&Checkpoint::open(&path)?)?;
    let save_ms = start.elapsed().as_secs_f64() * 1000.0;
    drop(session);
    let checkpoint_bytes = path.metadata()?.len();
    let start = Instant::now();
    let mut restored = Session::load(&Checkpoint::open(&path)?)?
        .ok_or_else(|| BrainError::Task("chat-eval checkpoint disappeared".into()))?;
    let load_ms = start.elapsed().as_secs_f64() * 1000.0;

    // The last probe was a follow-up with active focus. It should now
    // require clarification. Replay the full script starting with explicit questions.
    let focus_cleared = matches!(
        restored.turn(&dialogue.probes.last().unwrap().question)?,
        Reply::Clarify(_)
    );
    let (reloaded, third) = ask(&mut restored, &dialogue.probes, true, &mut question_times)?;
    let mut reload_parity = Count::default();
    for (a, b) in second.iter().zip(&third) {
        reload_parity.add(a == b);
    }

    Ok(Report {
        seed,
        spiking,
        writes,
        corrections,
        before,
        after,
        both_correct,
        reloaded,
        reload_parity,
        focus_cleared,
        write_latency: Latency::from(write_times),
        question_latency: Latency::from(question_times),
        save_ms,
        load_ms,
        checkpoint_bytes,
    })
}

impl Report {
    fn print(&self) {
        println!(
            "Seed {}    {}    Confirmed writes {}    Corrections {}",
            self.seed,
            if self.spiking { "Metal" } else { "CPU" },
            self.writes,
            self.corrections
        );
        println!(
            "{:<10} {:<15} {:>12} {:>10} {:>10} {:>14}",
            "Phase", "Question", "Exact", "Unknown", "Stale", "Best constant"
        );
        for (phase, rows) in [
            ("initial", &self.before),
            ("updated", &self.after),
            ("reloaded", &self.reloaded),
        ] {
            for (group, score) in rows {
                println!(
                    "{phase:<10} {group:<15} {:>12} {:>10} {:>10} {:>14}",
                    score.exact.to_string(),
                    score.unknown_replies,
                    score.stale_answers,
                    score.best_constant
                );
            }
        }
        for (group, count) in &self.both_correct {
            println!("Correct before and after the answer changed    {group:<15} {count}");
        }
        println!(
            "Identical replies after reload {}    Focus cleared {}",
            self.reload_parity, self.focus_cleared
        );
        for (label, time) in [
            ("Write", &self.write_latency),
            ("Question", &self.question_latency),
        ] {
            println!(
                "{label} latency in µs ({} turns)    p50 {:.1}    p95 {:.1}    max {:.1}",
                time.turns, time.p50_us, time.p95_us, time.max_us
            );
        }
        println!(
            "Checkpoint {} bytes    save {:.2} ms    load {:.2} ms",
            self.checkpoint_bytes, self.save_ms, self.load_ms
        );
    }
}

pub(crate) fn run(args: EvalArgs) -> Result<()> {
    args.seed
        .checked_add(u64::from(args.seeds - 1))
        .ok_or_else(|| BrainError::InvalidConfig("chat-eval seed range overflows u64".into()))?;
    for offset in 0..args.seeds {
        if args.audit {
            audit::run(args.seed + u64::from(offset), args.spiking, args.json)?;
            continue;
        }
        let report = evaluate(
            args.seed + u64::from(offset),
            args.facts as usize,
            args.spiking,
        )?;
        if args.json {
            println!(
                "{}",
                serde_json::to_string(&report).map_err(|e| BrainError::Task(e.to_string()))?
            );
        } else {
            report.print();
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeded_workload_has_fixed_denominators_and_genuine_changes() {
        let d = dialogue(1000, 37);
        assert_eq!(d, dialogue(1000, 37));
        assert_ne!(d.facts, dialogue(1000, 38).facts);
        assert_eq!(d.facts.len(), 1000);
        // 83 chains, 751 independent preferences, 151 changed preferences.
        assert_eq!(d.corrections.len(), 83 + 151);
        assert_eq!(d.probes.len(), 1000 + 6 * 83);
        for probe in &d.probes {
            if probe.replacement.is_some() {
                assert_ne!(probe.expected(false), probe.expected(true));
            }
        }
        let (pairs, rest) = d.probes[d.probes.len() - 166..].as_chunks::<2>();
        assert!(rest.is_empty());
        for [lead, follow] in pairs {
            assert_eq!((lead.group, follow.group), ("lead-in", "follow-up"));
            assert_ne!(lead.before, follow.before);
        }
    }

    #[test]
    fn scoring_keeps_unknowns_stale_answers_and_parse_failures() {
        let mut row = Score::default();
        let probe = Probe::answer("two hops", "a?".into(), "a", Some("b"));
        row.record(&probe, true, &Reply::Unknown);
        row.record(&probe, true, &Reply::Clarify("who?".into()));
        row.record(&probe, true, &Reply::Answer("a".into()));
        row.record(&probe, true, &Reply::Answer("b".into()));
        let other = Probe::answer("two hops", "c?".into(), "c", Some("d"));
        row.record(&other, true, &Reply::Answer("d".into()));
        assert_eq!((row.exact.hits, row.exact.total), (2, 5));
        assert_eq!(row.unknown_replies, 1);
        assert_eq!(row.stale_answers, 1);
        assert_eq!(row.best_constant, 4);
    }

    #[test]
    fn small_cpu_session_answers_updates_and_survives_a_real_reload() {
        let r = evaluate(42, 12, false).unwrap();
        assert_eq!((r.writes.hits, r.writes.total), (12, 12));
        assert_eq!((r.corrections.hits, r.corrections.total), (4, 4));
        assert_eq!(r.before["repeated"].exact.total, 3);
        assert_eq!(r.after["untouched"].exact.total, 8);
        assert_eq!(r.before["two hops"].best_constant, 1);
        for row in r
            .before
            .values()
            .chain(r.after.values())
            .chain(r.reloaded.values())
        {
            assert_eq!(row.exact.hits, row.exact.total);
        }
        for group in ["two hops", "three hops", "changed like", "changed link"] {
            assert_eq!(r.both_correct[group].hits, 2);
        }
        assert_eq!(r.reloaded["unset like"].unknown_replies, 2);
        assert_eq!(r.reloaded["unseen name"].unknown_replies, 2);
        assert_eq!(r.reloaded["follow-up"].exact.hits, 2);
        assert_eq!((r.reload_parity.hits, r.reload_parity.total), (24, 24));
        assert!(r.focus_cleared && r.checkpoint_bytes > 0);
        assert_eq!(r.write_latency.turns, 16);
        assert_eq!(r.question_latency.turns, 72);
    }
}
