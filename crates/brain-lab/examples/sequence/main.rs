//! Experimental CPU sequence memory, independent of the dialogue interpreter.
mod eval;

use brain_core::sequence::{Frame, SequenceMemory, State, ACTIVE, CHANNELS};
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
    after_help = "Enter a phrase alone to predict. Add => followed by one word to teach after guessing. You may give the outcome on its own next line. Case and punctuation matter. No chat grammar or saved state."
)]
struct Args {
    /// Seed for the word encoder or first evaluation world
    #[arg(long, global = true, default_value_t = 42)]
    seed: u64,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Learn one word at a time from plain lines and show prior forecasts
    Listen,
    /// Compare fixed allocation, local growth and recycling
    Structure {
        #[arg(long,default_value_t=1,value_parser=clap::value_parser!(u32).range(1..))]
        seeds: u32,
        #[arg(long)]
        json: bool,
    },
    /// Compare sensory and motor channel counts at a fixed middle budget
    Layout {
        #[arg(long,default_value_t=1,value_parser=clap::value_parser!(u32).range(1..))]
        seeds: u32,
        #[arg(long)]
        json: bool,
    },
    /// Vary context cells per channel while holding all lessons fixed
    Scale {
        #[arg(long,default_value_t=1,value_parser=clap::value_parser!(u32).range(1..))]
        seeds: u32,
        #[arg(long)]
        json: bool,
    },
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

#[derive(Default)]
struct Session {
    memory: SequenceMemory,
    // Only decode a complete motor pattern. Never search by cue or nearest word.
    vocabulary: BTreeMap<Frame, String>,
    // A single turn for delayed supervision. Never consulted during inference.
    pending: Option<Vec<Frame>>,
}

impl Session {
    fn present(&mut self, seed: u64, phrase: &str) -> Option<&str> {
        let mut state = State::default();
        let mut lesson = Vec::new();
        for word in phrase.split_whitespace() {
            let event = encode(seed, word);
            self.memory.step(&mut state, event);
            lesson.push(event);
        }
        self.pending = Some(lesson);
        let answer = self.memory.response(&state)?;
        self.vocabulary.get(&answer).map(String::as_str)
    }

    fn check_word(&self, code: Frame, word: &str) -> io::Result<()> {
        if self
            .vocabulary
            .get(&code)
            .is_some_and(|known| known != word)
        {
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
        let mut state = State::default();
        for word in line.split_whitespace() {
            // Resolve the previous output before encoding the next token.
            let prior = self.memory.response(&state);
            let label = display(
                prior
                    .and_then(|f| self.vocabulary.get(&f))
                    .map(String::as_str),
            );
            let event = encode(seed, word);
            self.check_word(event, word)?;
            writeln!(out, "{label:>12}  →  {word:?}")?;
            self.memory
                .observe(&mut state, event)
                .map_err(io::Error::other)?;
            self.vocabulary
                .entry(event)
                .or_insert_with(|| word.to_owned());
        }
        let next = self
            .memory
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
            self.check_word(code, word)?;
            self.memory.teach(&events, code).map_err(io::Error::other)?;
            self.vocabulary
                .entry(code)
                .or_insert_with(|| word.to_owned());
            writeln!(out, "learned")?;
        }
        Ok(())
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    if let Some(Command::Eval { seeds, json }) = args.command {
        return eval::run(args.seed, seeds, json);
    }
    if let Some(Command::Structure { seeds, json }) = args.command {
        return eval::structure::run(args.seed, seeds, json);
    }
    if let Some(Command::Layout { seeds, json }) = args.command {
        return eval::layout::run(args.seed, seeds, json);
    }
    if let Some(Command::Scale { seeds, json }) = args.command {
        return eval::scale::run(args.seed, seeds, json);
    }
    let listen = matches!(args.command, Some(Command::Listen));
    let mut session = Session::default();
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
        assert_eq!(session.memory.recruited(), 0);
        assert!(session.vocabulary.is_empty());
    }
}
