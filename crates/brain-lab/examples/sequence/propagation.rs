//! Stimulus schedule and observation window shared by the console and evaluator.
use super::Frame;
use brain_core::frontier::{live::Live, Graph, CHANNELS, SILENT};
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

pub fn lesson(events: &[Frame], quiet: bool) -> Vec<Option<Frame>> {
    let mut ticks = paced(events);
    if quiet {
        ticks.resize(ticks.len() + DELAYS, None);
    }
    ticks
}

pub fn teach(n: &mut Wave, events: &[Frame], quiet: bool) {
    let ticks = lesson(events, quiet);
    if quiet {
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
    /// Update permanent detector rows on the CPU
    Live,
    #[cfg(all(target_os = "macos", feature = "metal"))]
    /// Update the signed weights and run the resulting circuit on Metal
    MetalLive,
    #[cfg(all(target_os = "macos", feature = "metal"))]
    /// Use split-bit Metal with 256 arrival slots per tick instead of 64
    MetalWide,
    #[cfg(all(target_os = "macos", feature = "metal"))]
    Metal,
}

enum Cache {
    Reference(Path),
    Packet(Option<Graph>),
    Live(Box<Live>),
    #[cfg(all(target_os = "macos", feature = "metal"))]
    MetalLive(Box<brain_gpu::frontier::live::Live>),
    #[cfg(all(target_os = "macos", feature = "metal"))]
    Metal(Engine, Option<Resident>),
}

/// Snapshot backends compile on the first query after a lesson. The two
/// live backends own their weights and never train a backup Wave.
pub struct Session {
    network: Wave,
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
            Backend::Live => Cache::Live(Box::default()),
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Backend::MetalLive => Cache::MetalLive(Box::new(
                brain_gpu::frontier::live::Live::new().map_err(io::Error::other)?,
            )),
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Backend::MetalWide => Cache::MetalLive(Box::new(
                brain_gpu::frontier::live::Live::wide().map_err(io::Error::other)?,
            )),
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

    #[cfg(all(target_os = "macos", feature = "metal"))]
    pub fn device_cost(&self) -> Option<brain_gpu::frontier::live::Cost> {
        if let Cache::MetalLive(n) = &self.cache {
            Some(n.last_cost())
        } else {
            None
        }
    }

    pub fn size(&self) -> (usize, usize) {
        match &self.cache {
            Cache::Live(n) => (n.layout().rows(), n.layout().quiet_only()),
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Cache::MetalLive(n) => (n.rows(), n.quiet_only()),
            _ => (self.network.recruited(), self.network.quiet_only()),
        }
    }

    pub fn learn(&mut self, events: &[Frame]) -> io::Result<()> {
        match &mut self.cache {
            Cache::Live(n) => {
                n.teach(&lesson(events, self.quiet), self.quiet)
                    .map_err(io::Error::other)?;
                return Ok(());
            }
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Cache::MetalLive(n) => {
                n.observe(&lesson(events, self.quiet), self.quiet)
                    .map_err(io::Error::other)?;
                return Ok(());
            }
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
        Ok(())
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
            Cache::Live(n) => {
                let input = stimuli();
                let mut trace = vec![SILENT; input.len()];
                n.run(&input, &mut trace).map_err(io::Error::other)?;
                trace
            }
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Cache::MetalLive(n) => {
                let input = stimuli();
                n.batch(1, input.len())
                    .and_then(|mut b| b.run(&input))
                    .map_err(io::Error::other)?
                    .0
            }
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
            Backend::Live,
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Backend::MetalLive,
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Backend::MetalWide,
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Backend::Metal,
        ] {
            let mut s = Session::new(backend, Path::Intact, true).unwrap();
            assert_eq!(s.answer(&[a]).unwrap().output[1].count(), 0);
            s.learn(&[a, b]).unwrap();
            for _ in 0..2 {
                assert_eq!(s.answer(&[a]).unwrap().output[1].frame(), Some(b));
            }
            s.learn(&[a, c]).unwrap();
            s.learn(&[a, c]).unwrap();
            assert_eq!(s.answer(&[a]).unwrap().output[1].frame(), Some(c));
            assert!(Session::new(backend, Path::NoReturn, true).is_err());
        }
    }
}
