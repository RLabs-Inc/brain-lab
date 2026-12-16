//! Stimulus schedule and observation window shared by the console and evaluator.
use super::Frame;
use brain_core::sequence::delay::wave::{Path, Volley, Wave, DELAYS};
use std::{
    collections::BTreeMap,
    io::{self, Write},
};

pub const TICKS: usize = 36;

pub fn paced(events: &[Frame]) -> Vec<Option<Frame>> {
    let mut ticks = Vec::new();
    for &event in events {
        if !ticks.is_empty() {
            ticks.push(None);
        }
        ticks.push(Some(event));
    }
    ticks
}

pub fn teach(n: &mut Wave, events: &[Frame], quiet: bool) {
    let mut ticks = paced(events);
    if quiet {
        ticks.resize(ticks.len() + DELAYS, None);
        n.teach_with_silence(&ticks);
    } else {
        n.teach(&ticks);
    }
}

pub struct Trace {
    pub premature: bool,
    pub output: [Volley; TICKS],
}

// All ticks run before a single output is decoded.
pub fn release(n: &Wave, path: Path, ticks: &[Option<Frame>]) -> Trace {
    let mut run = n.start(path);
    let mut premature = false;
    for &stimulus in ticks {
        premature |= run.tick(stimulus).count() > 0;
    }
    let output = std::array::from_fn(|_| run.tick(None));
    Trace { premature, output }
}

pub fn display(
    trace: Trace,
    vocabulary: &BTreeMap<Frame, String>,
    stop: Frame,
    out: &mut impl Write,
) -> io::Result<()> {
    if trace.premature {
        write!(out, "[fired during prompt] ")?;
    }
    if trace.output.iter().all(|v| v.count() == 0) {
        write!(out, "[silent] ")?;
    }
    for (i, volley) in trace.output.into_iter().enumerate() {
        if volley.count() == 0 {
            continue;
        }
        write!(out, "+{} ", i + 1)?;
        match volley.frame() {
            Some(event) if event == stop => write!(out, "[end] ")?,
            Some(event) => match vocabulary.get(&event) {
                Some(text) => write!(out, "{text:?} ")?,
                None => write!(out, "[undecoded] ")?,
            },
            None => write!(out, "[{} spikes] ", volley.count())?,
        }
    }
    writeln!(out, "[observed {TICKS} ticks]")
}

#[derive(Clone, Copy, Debug, clap::ValueEnum, serde::Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Wiring {
    Intact,
    Open,
    NoReturn,
    Clear,
}

impl From<Wiring> for Path {
    fn from(choice: Wiring) -> Self {
        match choice {
            Wiring::Intact => Self::Intact,
            Wiring::Open => Self::Open,
            Wiring::NoReturn => Self::NoReturn,
            Wiring::Clear => Self::Clear,
        }
    }
}
