//! Matched free-response probes. Only the teaching statements enter memory.
use super::{Count, Reply, Session};
use brain_core::{BrainError, Result};
use rand::{rngs::StdRng, seq::index, seq::SliceRandom, SeedableRng};
use serde::Serialize;

type Answer = Option<String>; // None is exclusively an explicit Reply::Unknown.

#[derive(Serialize)]
struct Probe {
    kind: &'static str,
    question: String,
    targets: [Answer; 2],
}

// Every word has the same form. In the second world only the friends trade
// places. The set of cues, answer vocabulary and statement order stay fixed.
fn script(seed: u64) -> (Vec<[String; 2]>, Vec<Probe>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let words: Vec<_> = index::sample(&mut rng, 1_000_000, 8)
        .iter()
        .map(|i| format!("w{i:06}"))
        .collect();
    let mut facts = Vec::new();
    let mut probes = Vec::new();
    for i in 0..2 {
        let root = &words[i];
        let son = &words[2 + i];
        let friends = [&words[4 + i], &words[5 - i]];
        let likes = [&words[6 + i], &words[7 - i]];
        let friend = friends[0];
        facts.push([(); 2].map(|_| format!("{son} is {root}'s son.")));
        facts.push(friends.map(|name| format!("{name} is {son}'s friend.")));
        facts.push([(); 2].map(|_| format!("{friend} likes {}.", likes[0])));
        let mut add = |kind, question, targets| {
            probes.push(Probe {
                kind,
                question,
                targets,
            })
        };
        add(
            "direct",
            format!("Who is {son}'s friend?"),
            friends.map(|s| Some(s.clone())),
        );
        add(
            "two hops",
            format!("Who is {root}'s son's friend?"),
            friends.map(|s| Some(s.clone())),
        );
        add(
            "three hops",
            format!("What does {root}'s son's friend like?"),
            likes.map(|s| Some(s.clone())),
        );
        add(
            "unchanged",
            format!("What does {friend} like?"),
            [(); 2].map(|_| Some(likes[0].clone())),
        );
        add(
            "missing",
            format!("What does {root}'s son like?"),
            [None, None],
        );
    }
    facts.shuffle(&mut rng);
    probes.shuffle(&mut rng);
    (facts, probes)
}

fn teach(session: &mut Session, facts: &[[String; 2]], world: usize) -> Result<Count> {
    let mut writes = Count::default();
    for pair in facts {
        writes.add(session.turn(&pair[world])? == Reply::Learned);
    }
    Ok(writes)
}

fn ask(session: &mut Session, probes: &[Probe]) -> Result<Vec<Answer>> {
    let snapshot = session.memory.state.clone();
    let weights = session.memory.network_weights_for_audit().to_vec();
    let mut replies = Vec::new();
    for probe in probes {
        session.focus = Default::default();
        session.evidence = Default::default();
        let reply = session.turn(&probe.question)?;
        if session.memory.state != snapshot || session.memory.network_weights_for_audit() != weights
        {
            return Err(BrainError::Task(format!(
                "Question modified memory or network weights: {}",
                probe.question
            )));
        }
        replies.push(match reply {
            Reply::Answer(word) => Some(word),
            Reply::Unknown => None,
            other => {
                return Err(BrainError::Task(format!(
                    "Unexpected reply {other:?} to {}",
                    probe.question
                )))
            }
        });
    }
    Ok(replies)
}

#[derive(Serialize)]
struct Audit {
    seed: u64,
    spiking: bool,
    facts: Vec<[String; 2]>,
    writes: [Count; 2],
    learned_rows: usize,
    vocabulary_size: usize,
    same_addresses_and_vocabulary: bool,
    probes: Vec<Probe>,
    before: Vec<Answer>,
    learned: Vec<Answer>,
    no_rows: Vec<Answer>,
    #[serde(skip_serializing_if = "Option::is_none")]
    no_middle: Option<Vec<Answer>>,
    restored: Vec<Answer>,
    swapped: Vec<Answer>,
    changed_both_correct: Count,
    stale_after_swap: usize,
    failures: Vec<String>,
}

fn evaluate(seed: u64, spiking: bool) -> Result<Audit> {
    let (facts, probes) = script(seed);
    let mut session = Session::new(seed, spiking)?;
    let before = ask(&mut session, &probes)?;
    let first = teach(&mut session, &facts, 0)?;
    let trained = session.memory.state.clone();
    let (learned_rows, vocabulary_size) = trained.audit_counts();
    let learned = ask(&mut session, &probes)?;

    #[cfg(all(target_os = "macos", feature = "metal"))]
    let no_middle = if spiking {
        session.memory.mute_middle_for_audit(true);
        let muted = ask(&mut session, &probes)?;
        session.memory.mute_middle_for_audit(false);
        Some(muted)
    } else {
        None
    };
    #[cfg(not(all(target_os = "macos", feature = "metal")))]
    let no_middle = None;

    session.memory.state.clear_rows_for_audit();
    if session.memory.state.audit_counts() != (0, vocabulary_size) {
        return Err(BrainError::Task(
            "Audit failed to isolate learned rows".into(),
        ));
    }
    let no_rows = ask(&mut session, &probes)?;
    session.memory.state = trained;
    let restored = ask(&mut session, &probes)?;

    // A fresh model avoids extra writes or an order advantage for the swap.
    let mut alternate = Session::new(seed, spiking)?;
    let second = teach(&mut alternate, &facts, 1)?;
    let swapped = ask(&mut alternate, &probes)?;
    let same_addresses_and_vocabulary = session
        .memory
        .state
        .same_addresses_and_vocabulary(&alternate.memory.state);
    let mut changed_both_correct = Count::default();
    let mut stale_after_swap = 0;
    for (i, probe) in probes.iter().enumerate() {
        let [a, b] = &probe.targets;
        if a != b {
            changed_both_correct.add(&learned[i] == a && &swapped[i] == b);
            stale_after_swap += usize::from(&swapped[i] == a);
        }
    }

    let mut report = Audit {
        seed,
        spiking,
        facts,
        writes: [first, second],
        learned_rows,
        vocabulary_size,
        same_addresses_and_vocabulary,
        probes,
        before,
        learned,
        no_rows,
        no_middle,
        restored,
        swapped,
        changed_both_correct,
        stale_after_swap,
        failures: Vec::new(),
    };
    report.validate();
    Ok(report)
}

impl Audit {
    fn validate(&mut self) {
        if self.learned_rows == 0 || self.vocabulary_size == 0 {
            self.failures
                .push("No learned rows or candidate answers to test".into());
        }
        if !self.same_addresses_and_vocabulary {
            self.failures
                .push("Swapping answers also changed row addresses or vocabulary".into());
        }
        for (label, replies) in [
            ("before teaching", &self.before),
            ("without rows", &self.no_rows),
        ]
        .into_iter()
        .chain(
            self.no_middle
                .as_ref()
                .map(|v| ("without middle activity", v)),
        ) {
            for (probe, reply) in self.probes.iter().zip(replies) {
                if let Some(word) = reply {
                    self.failures.push(format!(
                        "Unexpected answer {label}: {} -> {word}",
                        probe.question
                    ));
                }
            }
        }
    }

    fn print(&self) {
        let display = |word: &Answer| word.clone().unwrap_or_else(|| "?".into());
        println!(
            "Audit seed {}    {}    writes A {}  B {}    rows {}    vocabulary {}",
            self.seed,
            if self.spiking { "Metal" } else { "CPU" },
            self.writes[0],
            self.writes[1],
            self.learned_rows,
            self.vocabulary_size
        );
        println!(
            "? means unknown. A and B use the same questions with two friend links exchanged."
        );
        println!(
            "{:<10} {:<41} {:>8} {:>8} {:>8} {:>8}",
            "Probe", "Question", "A target", "A reply", "B target", "B reply"
        );
        for (i, p) in self.probes.iter().enumerate() {
            println!(
                "{:<10} {:<41} {:>8} {:>8} {:>8} {:>8}",
                p.kind,
                p.question,
                display(&p.targets[0]),
                display(&self.learned[i]),
                display(&p.targets[1]),
                display(&self.swapped[i])
            );
        }
        println!(
            "Changed questions correct in both worlds {}    B replies giving A's old target {}",
            self.changed_both_correct, self.stale_after_swap
        );
        let controls = |label, v: &[Answer]| {
            println!(
                "Unknown {label} {}/{}",
                v.iter().filter(|x| x.is_none()).count(),
                v.len()
            )
        };
        controls("before teaching", &self.before);
        controls("without learned rows", &self.no_rows);
        if let Some(v) = &self.no_middle {
            controls("without middle activity", v);
        }
        let agreement = self
            .restored
            .iter()
            .zip(&self.learned)
            .filter(|(a, b)| a == b)
            .count();
        println!(
            "Identical replies after restoring the rows {agreement}/{}",
            self.probes.len()
        );
    }
}

pub(super) fn run(seed: u64, spiking: bool, json: bool) -> Result<()> {
    let report = evaluate(seed, spiking)?;
    if json {
        println!(
            "{}",
            serde_json::to_string(&report).map_err(|e| BrainError::Task(e.to_string()))?
        );
    } else {
        report.print();
    }
    if !report.failures.is_empty() {
        return Err(BrainError::Task(format!(
            "Audit seed {seed}: {}",
            report.failures.join("; ")
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_answers_follow_the_swapped_links_and_recover_after_erasure() {
        for seed in [42, 43] {
            let r = evaluate(seed, false).unwrap();
            assert!(r.failures.is_empty(), "{:?}", r.failures);
            assert_eq!(r.facts.iter().filter(|[a, b]| a != b).count(), 2);
            assert_eq!(r.writes.each_ref().map(|w| w.hits), [6, 6]);
            assert_eq!(r.vocabulary_size, 6);
            assert!(r.before.iter().chain(&r.no_rows).all(Option::is_none));
            assert!(r.no_middle.is_none());
            assert_eq!(r.learned, r.restored);
            assert_eq!(r.changed_both_correct.hits, 6);
            assert_eq!(r.stale_after_swap, 0);
            for (i, probe) in r.probes.iter().enumerate() {
                assert_eq!([&r.learned[i], &r.swapped[i]], probe.targets.each_ref());
            }
        }
    }

    #[test]
    fn even_an_incorrect_answer_without_weights_invalidates_the_audit() {
        let mut report = evaluate(42, false).unwrap();
        report.no_rows[0] = Some("untaught".into());
        report.validate();
        assert_eq!(report.failures.len(), 1);
        assert!(report.failures[0].contains("untaught"));
    }

    #[test]
    fn probes_that_write_memory_fail_immediately() {
        let mut session = Session::new(42, false).unwrap();
        let (_, mut probes) = script(42);
        probes[0].question = "p1 likes v1.".into();
        let err = ask(&mut session, &probes).unwrap_err();
        assert!(err.to_string().contains("modified memory"));
    }

    #[cfg(all(target_os = "macos", feature = "metal"))]
    #[test]
    fn mute_the_middle_after_teaching_and_still_leave_all_weights_intact() {
        let r = evaluate(42, true).unwrap();
        assert!(r.failures.is_empty(), "{:?}", r.failures);
        assert!(r.learned.iter().any(Option::is_some));
        assert!(r.no_middle.unwrap().iter().all(Option::is_none));
        assert_eq!(r.learned, r.restored);
    }
}
