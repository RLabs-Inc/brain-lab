//! Free generation and a minimal text host. No special marker within a line.
use super::{encode, propagation, Frame};

use brain_core::sequence::delay::{relay::Relay, DelayCircuit, Support, WINDOW};
use std::{
    collections::BTreeMap,
    io::{self, BufRead, IsTerminal, Write},
};

#[derive(Debug, PartialEq, Eq)]
pub(super) enum End {
    Stop,
    Silence,
    Limit,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Generation {
    pub words: Vec<Frame>,
    pub end: End,
}

// The predicted events are the only source of the continuation. No target,
// vocabulary, learned updates or task-dependent output length in this loop.
pub(super) fn generate(
    prompt: &[Frame],
    stop: Frame,
    mut predict: impl FnMut(&[Frame]) -> Option<Frame>,
) -> Generation {
    let mut history = prompt.to_vec();
    let mut end = End::Limit;
    for _ in 0..WINDOW {
        match predict(&history) {
            None => {
                end = End::Silence;
                break;
            }
            Some(event) if event == stop => {
                end = End::Stop;
                break;
            }
            Some(event) => history.push(event),
        }
    }
    Generation {
        words: history.split_off(prompt.len()),
        end,
    }
}

#[derive(Debug, Clone, Copy, Default, clap::ValueEnum, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Gate {
    #[default]
    Open,
    Adjacent,
    Shared,
    All,
}

impl From<Gate> for Support {
    fn from(gate: Gate) -> Self {
        match gate {
            Gate::Open => Self::Open,
            Gate::Adjacent => Self::Adjacent,
            Gate::Shared => Self::Shared,
            Gate::All => Self::All,
        }
    }
}

pub(super) enum Predictor {
    Delay(DelayCircuit, Support),
    Relay(Relay),
}

pub(super) enum Engine {
    Event(Predictor),
    Wave(Box<propagation::Session>),
}

impl Default for Engine {
    fn default() -> Self {
        Self::Event(Predictor::default())
    }
}

impl From<Predictor> for Engine {
    fn from(value: Predictor) -> Self {
        Self::Event(value)
    }
}

impl Default for Predictor {
    fn default() -> Self {
        Self::Delay(DelayCircuit::default(), Support::Open)
    }
}

impl Predictor {
    fn predict(&self, prior: &[Frame]) -> Option<Frame> {
        match self {
            Self::Relay(n) => n.predict(prior),
            Self::Delay(n, gate) => n.predict_with(prior, *gate),
        }
    }
    fn observe(&mut self, prior: &[Frame], next: Frame) {
        match self {
            Self::Relay(n) => n.observe(prior, next),
            Self::Delay(n, _) => n.observe(prior, next),
        }
    }
    fn recruited(&self) -> usize {
        match self {
            Self::Relay(n) => n.recruited(),
            Self::Delay(n, _) => n.recruited(),
        }
    }
}

#[derive(Default)]
struct Speaker {
    network: Engine,
    vocabulary: BTreeMap<Frame, String>,
}

impl Speaker {
    fn line(&mut self, seed: u64, line: &str, out: &mut impl Write) -> io::Result<()> {
        let line = line.trim();
        if line.is_empty() {
            return Ok(());
        }
        let invalid = |message| io::Error::new(io::ErrorKind::InvalidInput, message);
        if line.chars().any(|c| c.is_control() && !c.is_whitespace()) {
            return Err(invalid("Unsupported control character"));
        }
        let query = line.strip_prefix('>');
        let stop = encode(seed, "\0");
        let mut history = Vec::new();
        let mut new = BTreeMap::new();
        for word in query.unwrap_or(line).split_whitespace() {
            let code = encode(seed, word);
            if code == stop
                || self
                    .vocabulary
                    .get(&code)
                    .or_else(|| new.get(&code))
                    .is_some_and(|w| w != word)
            {
                return Err(invalid("Two events share a code"));
            }
            history.push(code);
            new.insert(code, word.to_string());
        }
        let network = match &mut self.network {
            Engine::Event(network) => network,
            Engine::Wave(n) => {
                if query.is_some() {
                    let trace = n.answer(&history)?;
                    return propagation::display(trace, &self.vocabulary, stop, out);
                }
                history.push(stop);
                n.learn(&history);
                self.vocabulary.extend(new);
                return writeln!(
                    out,
                    "taught {} events · {} detectors · {} quiet-only offsets",
                    history.len(),
                    n.network.recruited(),
                    n.network.quiet_only()
                );
            }
        };
        if query.is_some() {
            let response = generate(&history, stop, |x| network.predict(x));
            for word in response.words {
                match self.vocabulary.get(&word) {
                    Some(text) => write!(out, "{text:?} ")?,
                    None => write!(out, "[undecoded] ")?,
                }
            }
            return writeln!(
                out,
                "{}",
                match response.end {
                    End::Stop => "[end]",
                    End::Silence => "[silent]",
                    End::Limit => "[limit]",
                }
            );
        }
        history.push(stop);
        let mut right = 0;
        let mut wrong = 0;
        let mut silent = 0;
        for (i, &event) in history.iter().enumerate() {
            let prior = &history[..i];
            match network.predict(prior) {
                Some(guess) if guess == event => right += 1,
                Some(_) => wrong += 1,
                None => silent += 1,
            }
            network.observe(prior, event);
        }
        self.vocabulary.extend(new);
        writeln!(
            out,
            "before feedback · {right} right · {wrong} wrong · {silent} silent · {} cells",
            network.recruited()
        )
    }
}

pub(super) fn run(
    seed: u64,
    network: impl Into<Engine>,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut speaker = Speaker {
        network: network.into(),
        ..Speaker::default()
    };
    let input = io::stdin();
    let mut out = io::stdout().lock();
    let interactive = input.is_terminal();
    if interactive {
        writeln!(out, "Each full line teaches, including its ending. Start with > to request a continuation without teaching. Ctrl-D discards the session.")?;
    }
    for line in input.lock().lines() {
        if let Err(e) = speaker.line(seed, &line?, &mut out) {
            if interactive && e.kind() == io::ErrorKind::InvalidInput {
                eprintln!("{e}");
            } else {
                return Err(e.into());
            }
        }
        out.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::sequence::delay::wave::Path;

    #[test]
    fn queries_cannot_teach_or_add_decoding_words() {
        let mut speaker = Speaker::default();
        let mut output = Vec::new();
        speaker.line(11, "> on", &mut output).unwrap();
        assert!(speaker.vocabulary.is_empty());
        speaker.line(11, "on two three", &mut io::sink()).unwrap();
        let size = |s: &Speaker| match &s.network {
            Engine::Event(n) => n.recruited(),
            Engine::Wave(n) => n.network.recruited(),
        };
        let before = size(&speaker);
        speaker.line(11, "> on", &mut output).unwrap();
        speaker.line(11, "> stranger", &mut output).unwrap();
        assert_eq!(
            String::from_utf8(output).unwrap(),
            "[silent]\n\"two\" \"three\" [end]\n[silent]\n"
        );
        assert_eq!(speaker.vocabulary.len(), 3);
        assert_eq!(size(&speaker), before);
    }

    #[test]
    fn speech_order_follows_the_lesson_and_interrupted_output_is_visible() {
        for (path, quiet, reverse, expected) in [
            (
                Path::Intact,
                true,
                false,
                r#"+2 "here" +4 "red" +6 "meets" +8 "gold" +10 [end]"#,
            ),
            (
                Path::Intact,
                true,
                true,
                r#"+2 "here" +4 "gold" +6 "meets" +8 "red" +10 [end]"#,
            ),
            (
                Path::NoReturn,
                true,
                false,
                r#"+2 "here" +6 "meets" +10 [end]"#,
            ),
            (
                Path::Intact,
                false,
                false,
                r#"+2 "here" +4 "red" +6 "meets" +8 "gold" +10 [end] +14 [end]"#,
            ),
        ] {
            let mut speaker = Speaker {
                network: Engine::Wave(Box::new(
                    propagation::Session::new(propagation::Backend::Reference, path, quiet)
                        .unwrap(),
                )),
                ..Speaker::default()
            };
            for line in include_str!("../../../../examples/wave.txt")
                .lines()
                .filter(|l| !l.starts_with('>'))
            {
                let mut words: Vec<_> = line.split_whitespace().collect();
                if reverse {
                    words.swap(5, 7);
                }
                speaker.line(45, &words.join(" "), &mut io::sink()).unwrap();
            }
            let vocabulary = speaker.vocabulary.clone();
            let mut out = Vec::new();
            speaker
                .line(45, "> stranger ta juno ko", &mut io::sink())
                .unwrap();
            speaker.line(45, "> mira ta juno ko", &mut out).unwrap();
            assert_eq!(speaker.vocabulary, vocabulary);
            assert_eq!(
                String::from_utf8(out).unwrap(),
                format!("{expected} [observed 36 ticks]\n")
            );
        }
    }

    #[test]
    fn swapped_teaching_changes_the_joint_answer_without_a_second_lesson() {
        use brain_core::sequence::delay::relay::Credit;
        for (a, b) in [("v1", "v2"), ("v2", "v1")] {
            let mut speaker = Speaker {
                network: Predictor::Relay(Relay::with_credit(Credit::Selected)).into(),
                ..Speaker::default()
            };
            let mut before = Vec::new();
            let mut after = Vec::new();
            for line in include_str!("../../../../examples/relay.txt")
                .lines()
                .take(16)
            {
                speaker.line(42, line, &mut io::sink()).unwrap();
            }
            speaker.line(42, "> zia calls nova ?", &mut before).unwrap();
            speaker
                .line(
                    42,
                    &format!("nova calls zia ? {a} meets {b}"),
                    &mut io::sink(),
                )
                .unwrap();
            speaker.line(42, "> zia calls nova ?", &mut after).unwrap();
            assert_eq!(String::from_utf8(before).unwrap(), "[silent]\n");
            assert_eq!(
                String::from_utf8(after).unwrap(),
                format!("{b:?} \"meets\" {a:?} [end]\n")
            );
        }
    }

    #[test]
    fn the_next_step_sees_the_previous_guess_and_stops_at_the_limit() {
        let [a, b, c] = ["a", "b", "c"].map(|w| encode(42, w));
        let r = generate(&[a], c, |history| {
            if history.len() > 1 {
                assert_eq!(history.last(), Some(&b));
            }
            Some(b)
        });
        assert_eq!(r.words, vec![b; WINDOW]);
        assert_eq!(r.end, End::Limit);
    }
}
