//! Online dialogue with separate persistent weights and transient working memory.
mod checkpoint;
pub(crate) mod eval;
mod language;
mod memory;

use std::io::{self, BufRead, IsTerminal, Write};
use std::path::PathBuf;

use brain_core::{BrainError, Result};
use checkpoint::Checkpoint;
use language::{Focus, Intent, Query};
use memory::Memory;

#[derive(Debug, clap::Args)]
#[command(
    after_help = "Teach a fact with 'Mira has a red key.' Ask 'Which key does Mira have?' or 'Why?'\nTry 'Ada likes jazz.' and 'What does Ada like?' Press Ctrl-D to leave."
)]
pub struct ChatArgs {
    /// Save every learned fact locally and resume this memory on the next run
    #[arg(long, value_name = "FILE")]
    memory: Option<PathBuf>,

    /// Use only Metal middle-layer activity to address memory (default uses CPU cues)
    #[arg(long)]
    spiking: bool,

    /// New memory seed (default 42). Existing memories retain their seed.
    #[arg(long)]
    seed: Option<u64>,

    /// Run a dialogue and print replies. Otherwise use the terminal or piped input.
    #[arg(long, conflicts_with = "interactive")]
    text: Option<String>,

    /// Prompt for input (the default when connected to a terminal)
    #[arg(long)]
    interactive: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Reply {
    Learned,
    Answer(String),
    Unknown,
    Clarify(String),
    Explanation(String),
}

impl Reply {
    fn message(&self) -> &str {
        match self {
            Self::Learned => "Got it.",
            Self::Unknown => "I don't know.",
            Self::Answer(s) | Self::Clarify(s) | Self::Explanation(s) => s,
        }
    }
}

#[derive(Default)]
struct Evidence(Vec<String>);

impl Evidence {
    fn add(&mut self, subject: &str, relation: &str, answer: &str) {
        let fact = match relation {
            "likes" | "owns" => format!("{subject} {relation} {answer}"),
            "is" => format!("category of {subject} = {answer}"),
            slot if slot.starts_with("has:") => format!("{subject}'s {} is {answer}", &slot[4..]),
            role => format!("{subject}'s {role} is {answer}"),
        };
        self.0.push(fact);
    }

    fn explain(&self) -> Reply {
        if self.0.is_empty() {
            Reply::Clarify("Ask a question first so I can show what I used.".into())
        } else {
            Reply::Explanation(format!("{}.", self.0.join(" → ")))
        }
    }
}

struct Session {
    memory: Memory,
    focus: Focus,
    evidence: Evidence,
}

impl Session {
    fn new(seed: u64, spiking: bool) -> Result<Self> {
        Ok(Self::from_memory(Memory::new(seed, spiking)?))
    }

    fn from_memory(memory: Memory) -> Self {
        Self {
            memory,
            focus: Focus::default(),
            evidence: Evidence::default(),
        }
    }

    fn save(&self, checkpoint: &Checkpoint) -> Result<()> {
        checkpoint.save(&self.memory.state)
    }

    fn load(checkpoint: &Checkpoint) -> Result<Option<Self>> {
        checkpoint
            .load()?
            .map(|state| Memory::restore(state).map(Self::from_memory))
            .transpose()
    }

    fn open(args: &ChatArgs, file: Option<&Checkpoint>) -> Result<Self> {
        if let Some(file) = file {
            if let Some(session) = Self::load(file)? {
                let state = &session.memory.state;
                if args.seed.is_some_and(|seed| seed != state.seed)
                    || (args.spiking && !state.spiking)
                {
                    return Err(BrainError::InvalidConfig(format!(
                        "This memory uses {} cues and seed {}. Omit the override or choose another file.",
                        if state.spiking { "Metal" } else { "CPU" }, state.seed
                    )));
                }
                return Ok(session);
            }
        }
        Self::new(args.seed.unwrap_or(42), args.spiking)
    }

    fn turn(&mut self, sentence: &str) -> Result<Reply> {
        let mut focus = self.focus.clone();
        let intent = match focus.parse(sentence) {
            Ok(intent) => intent,
            Err(prompt) => {
                // Do not apply a correction to a stale topic after a failed turn.
                self.focus = Focus::default();
                self.evidence = Evidence::default();
                return Ok(Reply::Clarify(prompt));
            }
        };
        if matches!(intent, Intent::Why) {
            return Ok(self.evidence.explain());
        }
        self.evidence = Evidence::default();
        let reply = match intent {
            Intent::Teach(q, value) => {
                if !self.memory.learn(&q.subject, &q.path[0], &value)? {
                    return Ok(Reply::Clarify(
                        "No spike activity. I couldn't record that fact.".into(),
                    ));
                }
                Reply::Learned
            }
            Intent::Ask(q) => self.resolve(q)?.map_or(Reply::Unknown, Reply::Answer),
            Intent::Check(q, expected) => {
                let class_check = matches!(
                    q.path.last().map(String::as_str),
                    Some("is" | "likes" | "owns")
                );
                match self.resolve(q)? {
                    Some(value) if value == expected => Reply::Answer("yes".into()),
                    Some(value) if class_check => self.classify(value, &expected, false)?,
                    Some(_) => Reply::Answer("no".into()),
                    None => Reply::Unknown,
                }
            }
            Intent::Kind(q, expected) => match self.resolve(q)? {
                Some(value) => self.classify(value, &expected, true)?,
                None => Reply::Unknown,
            },
            Intent::Why => unreachable!(),
        };
        self.focus = focus;
        Ok(reply)
    }

    // Re-read each edge at question time. Corrections take effect even for
    // previously asked paths. Never fill a missing edge from the prompt.
    fn lookup(&mut self, subject: &str, relation: &str) -> Result<Option<String>> {
        let value = self.memory.recall(subject, relation)?;
        if let Some(ref answer) = value {
            self.evidence.add(subject, relation, answer);
        } else {
            self.evidence
                .0
                .push(format!("no reliable '{relation}' answer for {subject}"));
        }
        Ok(value)
    }

    fn resolve(&mut self, query: Query) -> Result<Option<String>> {
        let mut current = query.subject;
        for relation in query.path {
            let Some(next) = self.lookup(&current, &relation)? else {
                return Ok(None);
            };
            current = next;
        }
        Ok(Some(current))
    }

    // Positive type evidence only. An incomplete taxonomy gives no proof
    // of a negative. Stop at a cycle or after eight extra lookups.
    fn classify(&mut self, mut value: String, category: &str, kind: bool) -> Result<Reply> {
        let mut visited = Vec::new();
        for _ in 0..8 {
            if visited.contains(&value) {
                self.evidence.0.push("the category chain repeats".into());
                return Ok(Reply::Unknown);
            }
            let Some(parent) = self.lookup(&value, "is")? else {
                return Ok(Reply::Unknown);
            };
            if parent == category {
                return Ok(Reply::Answer(if kind { value } else { "yes".into() }));
            }
            visited.push(value);
            value = parent;
        }
        self.evidence
            .0
            .push("the category lookup limit was reached".into());
        Ok(Reply::Unknown)
    }

    fn line(
        &mut self,
        text: &str,
        file: Option<&Checkpoint>,
        terminal: bool,
        output: &mut impl Write,
    ) -> Result<()> {
        for sentence in text
            .split_inclusive(['.', '?', '!', '\n'])
            .map(str::trim)
            .filter(|s| s.chars().any(char::is_alphanumeric))
        {
            let reply = self.turn(sentence)?;
            if reply == Reply::Learned {
                if let Some(file) = file {
                    // An I/O error ends the session before acknowledging a write.
                    self.save(file)?;
                }
                if !terminal {
                    continue;
                }
            }
            writeln!(output, "{}", reply.message())?;
        }
        Ok(())
    }
}

pub fn run(args: ChatArgs) -> Result<()> {
    let file = args.memory.as_deref().map(Checkpoint::open).transpose()?;
    let mut session = Session::open(&args, file.as_ref())?;
    let mut out = io::stdout().lock();
    if let Some(text) = args.text {
        return session.line(&text, file.as_ref(), false, &mut out);
    }
    let terminal = io::stdin().is_terminal();
    if terminal {
        let mode = if session.memory.state.spiking {
            "Metal spikes"
        } else {
            "CPU cues"
        };
        let persistence = if file.is_some() {
            "saved locally"
        } else {
            "temporary memory"
        };
        writeln!(out, "Brain Lab   ·   {mode}   ·   {persistence}")?;
        writeln!(
            out,
            "Try “Mira has a red key.” and “Which key does Mira have?”"
        )?;
        writeln!(out, "Ask “Why?” to see the steps. Press Ctrl-D to leave.")?;
    }
    let mut lines = io::stdin().lock().lines();
    loop {
        if terminal {
            write!(out, "> ")?;
            out.flush()?;
        }
        let Some(line) = lines.next() else { break };
        session.line(&line?, file.as_ref(), terminal, &mut out)?;
    }
    Ok(())
}
