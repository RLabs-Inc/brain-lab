//! Stimulus schedule and observation window shared by the console and evaluator.
use super::Frame;
use brain_core::frontier::{Graph, CHANNELS, SILENT};
use brain_core::sequence::delay::wave::{Path, Volley, Wave, DELAYS};
#[cfg(all(target_os = "macos", feature = "metal"))]
use brain_gpu::frontier::{Engine, Resident};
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

#[derive(Clone, Copy, Debug, clap::ValueEnum, PartialEq, Eq)]
pub enum Backend {
    Reference,
    Packet,
    #[cfg(all(target_os = "macos", feature = "metal"))]
    Metal,
}

enum Cache {
    Reference(Path),
    Packet(Option<Graph>),
    #[cfg(all(target_os = "macos", feature = "metal"))]
    Metal(Engine, Option<Resident>),
}

/// The teacher always writes the original weights. Repack lazily on the
/// first query after teaching. Subsequent queries reuse the same snapshot.
pub struct Session {
    pub(super) network: Wave,
    activity: [u32; CHANNELS],
    quiet: bool,
    cache: Cache,
}

impl Session {
    pub fn new(backend: Backend, path: Path, quiet: bool) -> io::Result<Self> {
        if backend != Backend::Reference && path != Path::Intact {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Path interventions require --backend reference",
            ));
        }
        let cache = match backend {
            Backend::Reference => Cache::Reference(path),
            Backend::Packet => Cache::Packet(None),
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Backend::Metal => Cache::Metal(Engine::new().map_err(io::Error::other)?, None),
        };
        Ok(Self {
            network: Wave::default(),
            activity: [0; CHANNELS],
            quiet,
            cache,
        })
    }

    pub fn learn(&mut self, events: &[Frame]) {
        match &mut self.cache {
            Cache::Reference(_) => {}
            Cache::Packet(g) => *g = None,
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Cache::Metal(_, g) => *g = None,
        }
        for e in events {
            for &ch in e.spikes() {
                let n = &mut self.activity[ch as usize];
                *n = n.saturating_add(1);
            }
        }
        teach(&mut self.network, events, self.quiet);
    }

    pub fn answer(&mut self, events: &[Frame]) -> io::Result<Trace> {
        let ticks = paced(events);
        let stimuli = || {
            let mut input: Vec<_> = ticks
                .iter()
                .map(|x| x.map_or(SILENT, |f| Volley::from(f).bits()))
                .collect();
            input.resize(input.len() + TICKS, SILENT);
            input
        };
        let compile = || {
            Graph::compile(&self.network.projections(), &self.activity).map_err(io::Error::other)
        };
        let result = match &mut self.cache {
            Cache::Reference(path) => return Ok(release(&self.network, *path, &ticks)),
            Cache::Packet(cache) => {
                let input = stimuli();
                let g = match cache {
                    Some(g) => g,
                    None => cache.insert(compile()?),
                };
                let mut trace = vec![SILENT; input.len()];
                g.run(&input, &mut trace).map_err(io::Error::other)?;
                trace
            }
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Cache::Metal(engine, cache) => {
                let input = stimuli();
                let g = match cache {
                    Some(g) => g,
                    None => cache.insert(engine.upload(&compile()?).map_err(io::Error::other)?),
                };
                g.batch(1, input.len())
                    .and_then(|mut b| b.run(&input))
                    .map_err(io::Error::other)?
                    .0
            }
        };
        let (prefix, tail) = result.split_at(ticks.len());
        let mut output = [Volley::default(); TICKS];
        for (v, &bits) in output.iter_mut().zip(tail) {
            *v = Volley::from_bits(bits)
                .ok_or_else(|| io::Error::other("Unexpected channel in packet trace"))?;
        }
        Ok(Trace {
            premature: prefix.iter().any(|&x| x != SILENT),
            output,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn queries_reuse_a_snapshot_and_teaching_invalidates_it() {
        let code = |start: u8| Frame::new(std::array::from_fn(|i| start + i as u8)).unwrap();
        let [a, b, c] = [0, 20, 40].map(code);
        for backend in [
            Backend::Packet,
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Backend::Metal,
        ] {
            let mut s = Session::new(backend, Path::Intact, true).unwrap();
            assert_eq!(s.answer(&[a]).unwrap().output[1].count(), 0);
            s.learn(&[a, b]);
            for _ in 0..2 {
                assert_eq!(s.answer(&[a]).unwrap().output[1].frame(), Some(b));
            }
            s.learn(&[a, c]);
            s.learn(&[a, c]);
            assert_eq!(s.answer(&[a]).unwrap().output[1].frame(), Some(c));
            assert!(Session::new(backend, Path::NoReturn, true).is_err());
        }
    }
}
