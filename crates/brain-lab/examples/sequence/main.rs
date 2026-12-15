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
            writeln!(out, "{}", answer.unwrap_or("?"))?;
        }
        if let Some(word) = observed {
            let events = self.pending.take().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Present a sequence before teaching",
                )
            })?;
            let code = encode(seed, word);
            if self
                .vocabulary
                .get(&code)
                .is_some_and(|known| known != word)
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Two answer words share a code",
                ));
            }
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
    let mut session = Session::default();
    let stdin = io::stdin();
    let tty = stdin.is_terminal();
    let mut out = io::stdout().lock();
    if tty {
        writeln!(out,"Enter a sequence. Use => word after a sequence to teach. The first line is the prior guess.")?;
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
        if let Err(error) = session.line(args.seed, &line?, &mut out) {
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
            "?\nlearned\n?\nlearned\nti\nlearned\npul\nlok\n?\n"
        );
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
