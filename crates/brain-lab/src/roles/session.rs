//! User-supplied lessons. Only the teacher sees the text after the delimiter.
use super::{identity, Frame, Readout, Roles};
use brain_core::{BrainError, Result};
use sha2::{Digest, Sha256};
use std::io::{self, BufRead, IsTerminal, Write};

#[derive(Debug, Clone, clap::Args)]
pub struct SessionArgs {
    /// Observe middle-layer spike traces instead of token identity (macOS)
    #[arg(long)]
    spiking: bool,
    /// Seed for token patterns and network wiring
    #[arg(long, default_value_t = 42)]
    seed: u64,
}

struct Tutor {
    readout: Readout,
    seed: u64,
    #[cfg(all(target_os = "macos", feature = "metal"))]
    brain: Option<crate::reservoir::Reservoir>,
}

impl Tutor {
    fn new(args: SessionArgs) -> Result<Self> {
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
        if args.spiking {
            return Err(BrainError::InvalidConfig(
                "Role spike traces require the macOS build with Metal.".into(),
            ));
        }
        Ok(Self {
            readout: Readout::default(),
            seed: args.seed,
            #[cfg(all(target_os = "macos", feature = "metal"))]
            brain: if args.spiking {
                Some(super::reservoir(args.seed)?)
            } else {
                None
            },
        })
    }

    fn observe(&mut self, words: &[&str]) -> Result<Vec<Frame>> {
        let tokens: Vec<_> = words
            .iter()
            .map(|word| {
                let hash = Sha256::new()
                    .chain_update(b"brain-lab/role-token/v1")
                    .chain_update(self.seed.to_le_bytes())
                    .chain_update(word.as_bytes())
                    .finalize();
                u64::from_le_bytes(hash[..8].try_into().unwrap())
            })
            .collect();
        #[cfg(all(target_os = "macos", feature = "metal"))]
        if let Some(brain) = &mut self.brain {
            return Ok(super::spike_frames(brain, &tokens)?.1);
        }
        Ok(identity(&tokens))
    }

    fn turn(&mut self, line: &str) -> Result<String> {
        let (phrase, labels) = match line.split_once("=>") {
            Some((phrase, labels)) => (phrase, Some(labels)),
            None => (line, None),
        };
        let words: Vec<_> = phrase.split_whitespace().collect();
        if words.len() < 2 {
            return Err(BrainError::InvalidConfig("Use at least two words".into()));
        }
        let target = labels
            .map(|text| teaching_positions(&words, text))
            .transpose()?;
        let frames = self.observe(&words)?;
        // Report the prediction before supplying any supervision on this turn.
        let prediction = match self.readout.predict(&frames) {
            Some([a, b]) => format!("{} [{}] → {} [{}]", words[a], a + 1, words[b], b + 1),
            None => "?".into(),
        };
        if let Some(roles) = target {
            self.readout.teach(&frames, roles);
            Ok(format!("before lesson  {prediction}"))
        } else {
            Ok(prediction)
        }
    }
}

fn teaching_positions(words: &[&str], labels: &str) -> Result<Roles> {
    let invalid = || {
        BrainError::InvalidConfig(
            "After => give two different words, each appearing once in the phrase".into(),
        )
    };
    let mut labels = labels.split_whitespace();
    let mut position = || {
        let label = labels.next()?;
        let mut matches = words.iter().enumerate().filter(|(_, word)| **word == label);
        let (i, _) = matches.next()?;
        matches.next().is_none().then_some(i)
    };
    let a = position().ok_or_else(invalid)?;
    let b = position().ok_or_else(invalid)?;
    if a == b || labels.next().is_some() {
        return Err(invalid());
    }
    Ok([a, b])
}

pub fn run_session(args: SessionArgs) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut tutor = Tutor::new(args)?;
    let input = io::stdin();
    let tty = input.is_terminal();
    if tty {
        println!("Enter a phrase to predict two roles. Append => source destination to teach.");
        println!(
            "Use two words from the phrase. Guesses come before updates. Ctrl-D ends the session."
        );
    }
    let mut lines = input.lock().lines();
    loop {
        if tty {
            print!("> ");
            io::stdout().flush()?;
        }
        let Some(line) = lines.next() else { break };
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        match tutor.turn(&line) {
            Ok(reply) => println!("{reply}"),
            Err(BrainError::InvalidConfig(message)) if tty => eprintln!("{message}"),
            Err(error) => return Err(error.into()),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tutor() -> Tutor {
        Tutor::new(SessionArgs {
            spiking: false,
            seed: 97,
        })
        .unwrap()
    }

    #[test]
    fn novel_words_switch_roles_when_the_same_cues_move() {
        let mut a = tutor();
        assert_eq!(a.turn("ab 11 22 cd").unwrap(), "?");
        assert_eq!(a.turn("ab xy zw cd => xy zw").unwrap(), "before lesson  ?");
        let weights = a.readout.weights.clone();
        assert_eq!(a.turn("ab 11 22 cd").unwrap(), "11 [2] → 22 [3]");
        assert_eq!(a.turn("11 cd ab 22").unwrap(), "22 [4] → 11 [1]");
        assert_eq!(a.turn("four completely new symbols").unwrap(), "?");
        assert_eq!(weights, a.readout.weights);
        let mut b = tutor();
        b.turn("ab xy zw cd => zw xy").unwrap();
        assert_eq!(b.turn("ab 11 22 cd").unwrap(), "22 [3] → 11 [2]");
    }

    #[test]
    fn invalid_teaching_is_atomic_and_labels_never_become_observations() {
        let mut a = tutor();
        for line in [
            "a",
            "x y =>",
            "x x y => x y",
            "x y => y z",
            "x y => x x",
            "x y => y x z",
        ] {
            assert!(a.turn(line).is_err());
        }
        assert!(a.readout.weights.is_empty());
        a.turn("x y => y x").unwrap();
        assert_eq!(a.readout.weights.len(), 2);
        assert_eq!(
            a.turn("x y => x y").unwrap(),
            "before lesson  y [2] → x [1]"
        );
        assert_eq!(a.turn("x y").unwrap(), "?");
    }
}
