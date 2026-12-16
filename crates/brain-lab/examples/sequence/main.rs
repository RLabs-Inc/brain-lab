//! Experimental CPU sequence memory, independent of the dialogue interpreter.
mod eval;
mod propagation;
mod speak;

use brain_core::sequence::{
    Frame, GrowingMemory, Recycling, SequenceMemory, State, ACTIVE, CHANNELS,
};
use clap::{Parser, Subcommand};
use rand::{rngs::StdRng, seq::index, SeedableRng};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    io::{self, BufRead, IsTerminal, Write},
};

#[derive(Parser)]
#[command(
    about = "Teach an arbitrary sequence one observed word at a time",
    after_help = "Default and grow modes use => word for feedback. In speak, relay and wave modes a whole line teaches, and > starts a read-only query. Case and punctuation matter. No chat grammar or saved state."
)]
struct Args {
    /// Seed for the word encoder or first evaluation world
    #[arg(long, global = true, default_value_t = 42)]
    seed: u64,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(clap::Args)]
struct Trials {
    /// Number of consecutive independent worlds
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
    seeds: u32,
    /// Print one machine-readable line per seed
    #[arg(long)]
    json: bool,
}

#[derive(Subcommand)]
enum Command {
    /// Teach with full lines. Start a query with > for a read-only continuation
    Speak {
        /// Optional inhibition based on the learned pattern of coactivity
        #[arg(long, value_enum, default_value_t=speak::Gate::Open)]
        support: speak::Gate,
    },
    /// Learn associations across positions. Use > for a read-only continuation
    Relay {
        /// Give one extra association vote to the source selected before feedback
        #[arg(long)]
        timing_credit: bool,
        /// Let pairs of earlier events control the timing
        #[arg(long)]
        pairs: bool,
    },
    /// Observe every burst for 36 ticks after a prompt, including after an ending
    Wave {
        #[arg(long, value_enum, default_value_t=propagation::Wiring::Intact)]
        path: propagation::Wiring,
        /// Choose the learning and execution backend for this session
        #[arg(long, value_enum, default_value_t=propagation::Backend::Reference)]
        backend: propagation::Backend,
        /// Teach silence in gaps and for 24 ticks after every lesson
        #[arg(long)]
        quiet: bool,
    },
    /// Compare autonomous propagation, cut pathways and a whole-symbol baseline
    Propagation(Trials),
    /// Compare observed quiet ticks with ignoring gaps and trailing silence
    Quiet(Trials),
    /// Can a returning volley determine the order of two names?
    Ordering(Trials),
    /// Check each spike against the reference. Default macOS builds also run Metal
    Frontier {
        #[command(flatten)]
        trials: Trials,
        /// Time 1 and 240 streams across three graph sizes on the first world
        #[arg(long)]
        bench: bool,
    },
    /// Compare incremental learning and full rebuilds through a change of teacher
    LiveCheck {
        #[command(flatten)]
        trials: Trials,
        /// Only benchmark learning followed by one query on the first world
        #[arg(long, conflicts_with = "seeds")]
        bench: bool,
    },
    #[cfg(all(target_os = "macos", feature = "metal"))]
    /// Time full and sparse traversal on frozen graphs and controlled bursts
    Hardware {
        /// Repeat the concurrency sweep with the same packed graph on CPU and GPU
        #[arg(long, conflicts_with_all = ["concurrency", "grouped", "submission_input"])]
        matched: bool,
        /// Sweep independent streams on learned prompts and sustained cyclic activity
        #[arg(long, conflicts_with_all = ["grouped", "submission_input"])]
        concurrency: bool,
        /// Also compare striped and packed schedules, including sustained feedback
        #[arg(long, conflicts_with = "submission_input")]
        grouped: bool,
        /// Pipe a synthetic graph, stimuli and separate CPU checks to scripts/check-metal4.sh
        #[arg(long, conflicts_with = "json")]
        submission_input: bool,
        #[arg(long)]
        json: bool,
    },
    #[cfg(all(target_os = "macos", feature = "metal"))]
    /// Profile Metal scheduling for 1, 16 and 240 queries after each lesson
    Dispatch {
        /// Isolate teaching and inference with Metal stage timestamps
        #[arg(long, conflicts_with = "wide")]
        stages: bool,
        /// Compare 64 and 256 simultaneous arrivals using the same split-bit kernel
        #[arg(long)]
        wide: bool,
        #[arg(long)]
        json: bool,
    },
    /// Practice a shifted sentence form on old names and test new ones
    Practice(Trials),
    /// Change sentence length and measure transfer between learned forms
    Forms(Trials),
    /// Test learning two unfamiliar names in the same utterance
    Credit(Trials),
    /// Measure cross-position generation under four counterfactual conditions
    RelayEval(Trials),
    /// Vary the background experience before teaching one new word
    Exposure(Trials),
    /// Test inhibition and one-example learning on unseen words
    Support(Trials),
    /// Generate unseen full replies under two different teaching conventions
    ContinueEval(Trials),
    /// Learn one word at a time from plain lines and show prior forecasts
    Listen,
    /// Teach explicit outcomes with a shared pool of context cells
    Grow {
        /// Maximum context cells in addition to the onset population
        #[arg(long, default_value_t = 1440)]
        limit: usize,
        /// Allow older answers to be forgotten when the pool is full
        #[arg(long)]
        prune: bool,
    },
    /// Compare fixed allocation, local growth and recycling
    Structure(Trials),
    /// Test a shared end pulse against wider inputs at equal cell budgets
    Boundary(Trials),
    /// Compare sensory and motor channel counts at a fixed middle budget
    Layout(Trials),
    /// Vary context cells per channel while holding all lessons fixed
    Scale(Trials),
    /// Compare trained, disabled and explicit storage on identical examples
    Eval {
        #[arg(long,default_value_t=3,value_parser=clap::value_parser!(u32).range(1..))]
        seeds: u32,
        /// Print one machine-readable line per seed
        #[arg(long)]
        json: bool,
    },
}

fn random_frame(rng: &mut StdRng) -> Frame {
    let indices = index::sample(rng, CHANNELS, ACTIVE);
    Frame::new(std::array::from_fn(|i| indices.index(i) as u8)).expect("sample without replacement")
}

fn encode(seed: u64, word: &str) -> Frame {
    let digest = Sha256::new()
        .chain_update(b"brain-lab/sequence/v1")
        .chain_update(seed.to_le_bytes())
        .chain_update(word.as_bytes())
        .finalize();
    random_frame(&mut StdRng::from_seed(digest.into()))
}

// Quote all actual responses. A literal question mark is a possible word.
fn display(answer: Option<&str>) -> String {
    answer.map_or_else(|| "?".into(), |word| format!("{word:?}"))
}

enum Memory {
    Fixed(SequenceMemory),
    Growing(GrowingMemory),
}

impl Default for Memory {
    fn default() -> Self {
        Self::Fixed(SequenceMemory::default())
    }
}

#[derive(Default)]
struct Session {
    memory: Memory,
    // Only decode a complete motor pattern. Never search by cue or nearest word.
    vocabulary: BTreeMap<Frame, String>,
    // A single turn for delayed supervision. Never consulted during inference.
    pending: Option<Vec<Frame>>,
}

impl Session {
    fn present(&mut self, seed: u64, phrase: &str) -> Option<&str> {
        let lesson: Vec<_> = phrase
            .split_whitespace()
            .map(|word| encode(seed, word))
            .collect();
        let answer = match &self.memory {
            Memory::Fixed(n) => n.predict(&lesson),
            Memory::Growing(n) => n.predict(&lesson),
        };
        self.pending = Some(lesson);
        self.vocabulary.get(&answer?).map(String::as_str)
    }

    fn check_word(vocabulary: &BTreeMap<Frame, String>, code: Frame, word: &str) -> io::Result<()> {
        if vocabulary.get(&code).is_some_and(|known| known != word) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Two words share a code",
            ));
        }
        Ok(())
    }

    fn listen(&mut self, seed: u64, line: &str, out: &mut impl Write) -> io::Result<()> {
        if line.trim().is_empty() {
            return Ok(());
        }
        if line.chars().any(|c| c.is_control() && !c.is_whitespace()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Unsupported control character",
            ));
        }
        let Memory::Fixed(memory) = &mut self.memory else {
            return Err(io::Error::other("Listening needs the streaming circuit"));
        };
        let mut state = State::default();
        for word in line.split_whitespace() {
            // Resolve the previous output before encoding the next token.
            let prior = memory.response(&state);
            let label = display(
                prior
                    .and_then(|f| self.vocabulary.get(&f))
                    .map(String::as_str),
            );
            let event = encode(seed, word);
            Self::check_word(&self.vocabulary, event, word)?;
            writeln!(out, "{label:>12}  →  {word:?}")?;
            memory
                .observe(&mut state, event)
                .map_err(io::Error::other)?;
            self.vocabulary
                .entry(event)
                .or_insert_with(|| word.to_owned());
        }
        let next = memory
            .response(&state)
            .and_then(|f| self.vocabulary.get(&f));
        writeln!(out, "next  {}", display(next.map(String::as_str)))
    }

    fn line(&mut self, seed: u64, line: &str, out: &mut impl Write) -> io::Result<()> {
        let (phrase, observed) = match line.split_once("=>") {
            Some((p, y)) => (p.trim(), Some(y.trim())),
            None => (line.trim(), None),
        };
        if observed.is_some_and(|y| y.split_whitespace().count() != 1 || y.contains("=>"))
            || line.chars().any(|c| c.is_control() && !c.is_whitespace())
        {
            self.pending = None;
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Give one observed word after =>",
            ));
        }
        if !phrase.is_empty() {
            let answer = self.present(seed, phrase);
            writeln!(out, "{}", display(answer))?;
        }
        if let Some(word) = observed {
            let events = self.pending.take().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Present a sequence before teaching",
                )
            })?;
            let code = encode(seed, word);
            Self::check_word(&self.vocabulary, code, word)?;
            match &mut self.memory {
                Memory::Fixed(n) => n.teach(&events, code),
                Memory::Growing(n) => n.teach(&events, code),
            }
            .map_err(io::Error::other)?;
            self.vocabulary
                .entry(code)
                .or_insert_with(|| word.to_owned());
            match &self.memory {
                Memory::Fixed(_) => writeln!(out, "learned")?,
                Memory::Growing(n) => writeln!(
                    out,
                    "learned · {} context cells · {} recycled so far",
                    n.recruited(),
                    n.recycled()
                )?,
            }
        }
        Ok(())
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    use eval::continuation::propagation::{run as compare, Study};
    let args = Args::parse();
    let listen = matches!(args.command, Some(Command::Listen));
    let memory = match args.command {
        Some(Command::Speak { support }) => {
            return speak::run(
                args.seed,
                speak::Predictor::Delay(Default::default(), support.into()),
            )
        }
        Some(Command::Relay {
            timing_credit,
            pairs,
        }) => {
            use brain_core::sequence::delay::relay::{Credit, Relay};
            let rule = if timing_credit {
                Credit::Selected
            } else {
                Credit::Uniform
            };
            let model = Relay::with_credit(rule);
            return speak::run(
                args.seed,
                speak::Predictor::Relay(if pairs { model.with_pairs() } else { model }),
            );
        }
        Some(Command::Wave {
            path,
            quiet,
            backend,
        }) => {
            return speak::run(
                args.seed,
                speak::Engine::Wave(Box::new(propagation::Session::new(
                    backend,
                    path.into(),
                    quiet,
                )?)),
            )
        }
        Some(Command::Propagation(Trials { seeds, json })) => {
            return compare(args.seed, seeds, json, Study::Propagation)
        }
        Some(Command::Quiet(Trials { seeds, json })) => {
            return compare(args.seed, seeds, json, Study::Quiet)
        }
        Some(Command::Ordering(Trials { seeds, json })) => {
            return compare(args.seed, seeds, json, Study::Ordering)
        }
        Some(Command::Frontier { trials, bench }) => {
            return eval::continuation::propagation::frontier::run(
                args.seed,
                trials.seeds,
                trials.json,
                bench,
            )
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        Some(Command::Hardware {
            matched,
            concurrency,
            grouped,
            submission_input,
            json,
        }) => {
            if concurrency || matched {
                return eval::continuation::propagation::frontier::hardware::concurrency(
                    args.seed, json, matched,
                );
            }
            if submission_input {
                return eval::continuation::propagation::frontier::hardware::fixture_for_submission(
                    args.seed,
                );
            }
            return eval::continuation::propagation::frontier::hardware::run(
                args.seed, json, grouped,
            );
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        Some(Command::Dispatch { stages, wide, json }) => {
            return eval::continuation::propagation::frontier::dispatch::run(
                args.seed, stages, wide, json,
            )
        }
        Some(Command::LiveCheck { trials, bench }) => {
            return eval::continuation::propagation::frontier::live::run(
                args.seed,
                trials.seeds,
                trials.json,
                bench,
            )
        }
        Some(Command::Practice(Trials { seeds, json })) => {
            return eval::continuation::relay::forms::practice::run(args.seed, seeds, json)
        }
        Some(Command::Forms(Trials { seeds, json })) => {
            return eval::continuation::relay::forms::run(args.seed, seeds, json)
        }
        Some(Command::Credit(Trials { seeds, json })) => {
            return eval::continuation::relay::run(args.seed, seeds, json, true)
        }
        Some(Command::RelayEval(Trials { seeds, json })) => {
            return eval::continuation::relay::run(args.seed, seeds, json, false)
        }
        Some(Command::Exposure(Trials { seeds, json })) => {
            return eval::continuation::exposure::run(args.seed, seeds, json)
        }
        Some(Command::Support(Trials { seeds, json })) => {
            return eval::continuation::support::run(args.seed, seeds, json)
        }
        Some(Command::ContinueEval(Trials { seeds, json })) => {
            return eval::continuation::run(args.seed, seeds, json)
        }
        Some(Command::Eval { seeds, json }) => return eval::run(args.seed, seeds, json),
        Some(Command::Structure(Trials { seeds, json })) => {
            return eval::structure::run(args.seed, seeds, json)
        }
        Some(Command::Boundary(Trials { seeds, json })) => {
            return eval::boundary::run(args.seed, seeds, json)
        }
        Some(Command::Layout(Trials { seeds, json })) => {
            return eval::layout::run(args.seed, seeds, json)
        }
        Some(Command::Scale(Trials { seeds, json })) => {
            return eval::scale::run(args.seed, seeds, json)
        }
        Some(Command::Grow { limit, prune }) => {
            let policy = if prune {
                Recycling::OldestLeaf
            } else {
                Recycling::Never
            };
            Memory::Growing(GrowingMemory::new(limit, policy)?)
        }
        None | Some(Command::Listen) => Memory::default(),
    };
    let mut session = Session {
        memory,
        vocabulary: BTreeMap::new(),
        pending: None,
    };
    let stdin = io::stdin();
    let tty = stdin.is_terminal();
    let mut out = io::stdout().lock();
    if tty {
        if listen {
            writeln!(out,"Each line starts a new turn. Every word teaches. Left is the forecast, right is what arrived.")?;
        } else {
            writeln!(out,"Enter a sequence. Use => word after a sequence to teach. The first line is the prior guess.")?;
        }
        writeln!(
            out,
            "? means no decoded answer. The session ends on Ctrl-D and is never saved."
        )?;
    }
    let mut lines = stdin.lock().lines();
    loop {
        if tty {
            write!(out, "> ")?;
            out.flush()?;
        }
        let Some(line) = lines.next() else { break };
        let line = line?;
        let result = if listen {
            session.listen(args.seed, &line, &mut out)
        } else {
            session.line(args.seed, &line, &mut out)
        };
        if let Err(error) = result {
            if !tty
                || !matches!(
                    error.kind(),
                    io::ErrorKind::InvalidInput | io::ErrorKind::Other
                )
            {
                return Err(error.into());
            }
            eprintln!("{error}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn user_labels_arrive_after_predictions_and_change_only_one_sequence() {
        let mut session = Session::default();
        let mut output = vec![];
        for line in [
            "vax jor => ti",
            "jor vax => lok",
            "vax jor",
            "=> pul",
            "vax jor",
            "jor vax",
            "nu jor",
        ] {
            session.line(71, line, &mut output).unwrap();
        }
        assert_eq!(
            String::from_utf8(output).unwrap(),
            "?\nlearned\n?\nlearned\n\"ti\"\nlearned\n\"pul\"\n\"lok\"\n?\n"
        );
    }

    #[test]
    fn listener_uses_a_word_at_a_time_and_forgets_the_turn() {
        let mut session = Session::default();
        let mut output = Vec::new();
        for line in ["n8 zw foo", "m4 zw bar", "n8 zw"] {
            session.listen(17, line, &mut output).unwrap();
            assert!(session.pending.is_none());
        }
        let lines = String::from_utf8(output).unwrap();
        assert!(lines.ends_with("\"zw\"  →  \"zw\"\nnext  \"foo\"\n"));
        assert!(lines.starts_with("           ?  →  \"n8\"\n"));
    }

    #[test]
    fn eviction_requires_opt_in_and_cannot_answer_from_the_vocabulary() {
        for policy in [Recycling::Never, Recycling::OldestLeaf] {
            let mut session = Session {
                memory: Memory::Growing(GrowingMemory::new(ACTIVE, policy).unwrap()),
                vocabulary: BTreeMap::new(),
                pending: None,
            };
            let mut output = Vec::new();
            session.line(42, "aa bb => old", &mut output).unwrap();
            assert_eq!(session.present(42, "aa bb"), Some("old"));
            let result = session.line(42, "cc bb => new", &mut output);
            if policy == Recycling::Never {
                assert!(result.is_err());
                assert_eq!(session.present(42, "aa bb"), Some("old"));
                assert_eq!(session.present(42, "cc bb"), None);
                assert_eq!(session.vocabulary.len(), 1);
            } else {
                result.unwrap();
                assert_eq!(session.present(42, "aa bb"), None);
                assert_eq!(session.present(42, "cc bb"), Some("new"));
                assert_eq!(session.vocabulary.len(), 2);
                assert!(String::from_utf8(output)
                    .unwrap()
                    .ends_with("20 recycled so far\n"));
            }
        }
    }

    #[test]
    fn silence_is_distinct_from_a_literal_question_mark() {
        assert_eq!(display(None), "?");
        assert_eq!(display(Some("?")), "\"?\"");
    }

    #[test]
    fn invalid_revelation_cannot_update_a_stale_turn() {
        let mut session = Session::default();
        assert!(session.line(2, "=> x", &mut io::sink()).is_err());
        session.present(2, "x y");
        assert!(session.line(2, "=> x y", &mut io::sink()).is_err());
        assert!(session.line(2, "=> x", &mut io::sink()).is_err());
        assert!(matches!(session.memory, Memory::Fixed(ref n) if n.recruited() == 0));
        assert!(session.vocabulary.is_empty());
    }
}
