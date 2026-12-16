//! Compile a frozen network without knowing the language. Only this
//! evaluator has the original teacher, held-out prompts and expected words.
use super::{ordering, paced, teach, Frame, Path, Volley, Wave, World, TICKS};
use brain_core::frontier::{
    channels,
    history::{History, Image},
    Graph, Signal, Work, CHANNELS, SILENT,
};
#[cfg(all(target_os = "macos", feature = "metal"))]
use brain_gpu::frontier::{
    lanes::{Lanes, Traversal},
    Engine,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::error::Error;

#[cfg(all(target_os = "macos", feature = "metal"))]
pub(crate) mod dispatch;
#[cfg(all(target_os = "macos", feature = "metal"))]
pub(crate) mod hardware;
pub(crate) mod live;
mod timing;
type Result<T> = std::result::Result<T, Box<dyn Error>>;

struct Backend {
    #[cfg(all(target_os = "macos", feature = "metal"))]
    engine: Engine,
    #[cfg(all(target_os = "macos", feature = "metal"))]
    lanes: Vec<(Traversal, Lanes)>,
}
impl Backend {
    fn new() -> Result<Self> {
        #[cfg(all(target_os = "macos", feature = "metal"))]
        eprintln!(
            "Checking every tick on Wave, CPU history, CPU and Metal packets, sparse, full, adaptive, striped and packed SIMD histories"
        );
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
        eprintln!("Checking reference, CPU packets and CPU history");
        Ok(Self {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            engine: Engine::new()?,
            #[cfg(all(target_os = "macos", feature = "metal"))]
            lanes: Traversal::ALL
                .into_iter()
                .map(|method| Ok((method, Lanes::new(method)?)))
                .collect::<Result<_>>()?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Teaching {
    Original,
    Shuffled,
    Empty,
}

fn fit(w: &World, teacher: usize, mode: Teaching) -> (Wave, [u32; CHANNELS]) {
    let mut n = Wave::default();
    let mut activity = [0; CHANNELS];
    if mode != Teaching::Empty {
        for (i, l) in w.lessons.iter().enumerate() {
            let j = if mode == Teaching::Shuffled {
                w.scrambled[i]
            } else {
                i
            };
            let mut events = l.prompt.to_vec();
            events.extend(&w.lessons[j].replies[teacher]);
            events.push(w.stop);
            for &event in &events {
                for ch in channels(Volley::from(event).bits()) {
                    activity[ch] += 1;
                }
            }
            teach(&mut n, &events, true);
        }
    }
    (n, activity)
}

#[derive(Clone, Copy, Debug)]
enum Probe {
    Ordinary,
    NewName,
    NewCue,
    Pause,
}

struct Stimuli {
    ticks: usize,
    // Query-major buffers. No labels reach any backend.
    frames: Vec<Option<Frame>>,
    signals: Vec<Signal>,
}

impl Stimuli {
    fn new(w: &World, probe: Probe) -> Self {
        let mut frames = vec![];
        for l in &w.probes {
            let mut p = l.prompt;
            match probe {
                Probe::NewName => p[0] = w.unknown,
                Probe::NewCue => p[1] = w.unknown,
                _ => {}
            }
            let mut input = paced(&p);
            if matches!(probe, Probe::Pause) {
                input.insert(input.len() - 1, None);
            }
            frames.extend(input);
            frames.resize(frames.len() + TICKS, None);
        }
        let ticks = frames.len() / w.probes.len();
        let signals = frames
            .iter()
            .map(|x| x.map_or(SILENT, |f| Volley::from(f).bits()))
            .collect();
        Self {
            ticks,
            frames,
            signals,
        }
    }

    fn reference(&self, n: &Wave, streams: usize) -> Vec<Signal> {
        let mut trace = Vec::with_capacity(streams * self.ticks);
        for prompt in self.frames.chunks_exact(self.ticks).take(streams) {
            let mut run = n.start(Path::Intact);
            trace.extend(prompt.iter().map(|&x| run.tick(x).bits()));
        }
        trace
    }

    fn cpu(&self, g: &Graph, streams: usize) -> Result<(Vec<Signal>, Vec<Work>)> {
        let mut trace = vec![SILENT; streams * self.ticks];
        let work = self
            .signals
            .chunks_exact(self.ticks)
            .zip(trace.chunks_exact_mut(self.ticks))
            .map(|(input, output)| g.run(input, output))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok((trace, work))
    }
}

fn equal(name: &str, observed: &[Signal], expected: &[Signal], ticks: usize) -> Result<()> {
    if observed.len() != expected.len() {
        return Err(format!("{name} trace length mismatch").into());
    }
    if let Some(i) = observed.iter().zip(expected).position(|(x, y)| x != y) {
        return Err(format!(
            "{name} mismatch at stream {}, tick {}: {:?} vs {:?}",
            i / ticks,
            i % ticks,
            observed[i],
            expected[i]
        )
        .into());
    }
    Ok(())
}

fn totals(work: &[Work]) -> Work {
    work.iter().fold(Work::default(), |mut sum, x| {
        sum.candidates += x.candidates;
        sum.packets += x.packets;
        sum.visits += x.visits;
        sum
    })
}

fn verify(w: &World, teacher: usize, mode: Teaching, _backend: &Backend) -> Result<Value> {
    let (n, counts) = fit(w, teacher, mode);
    let cells = n.projections();
    let graph = Graph::compile(&cells, &counts)?;
    #[cfg(all(target_os = "macos", feature = "metal"))]
    let resident = _backend.engine.upload(&graph)?;
    let image = Image::compile(&cells)?;
    #[cfg(all(target_os = "macos", feature = "metal"))]
    let histories = {
        _backend
            .lanes
            .iter()
            .map(|(method, device)| Ok((*method, device.upload(&image)?)))
            .collect::<Result<Vec<_>>>()?
    };
    let history = History::new(image);
    let mut digest = Sha256::new();
    let mut cases = vec![];
    for probe in [Probe::Ordinary, Probe::NewName, Probe::NewCue, Probe::Pause] {
        let inputs = Stimuli::new(w, probe);
        let num = w.probes.len();
        let ticks = inputs.ticks;
        let expected = inputs.reference(&n, num);
        let (trace, work) = inputs.cpu(&graph, num)?;
        equal("packet CPU", &trace, &expected, ticks)?;
        let mut bits = vec![SILENT; trace.len()];
        for ((x, y), packet) in inputs
            .signals
            .chunks_exact(ticks)
            .zip(bits.chunks_exact_mut(ticks))
            .zip(&work)
        {
            let count = history.run(x, y)?;
            if (count.packets, count.visits) != (packet.packets, packet.visits) {
                return Err("CPU history work counts differ".into());
            }
        }
        equal("CPU history", &bits, &expected, ticks)?;
        #[cfg(all(target_os = "macos", feature = "metal"))]
        {
            let (spikes, counts) = resident.batch(num, ticks)?.run(&inputs.signals)?;
            equal("Metal", &spikes, &expected, ticks)?;
            if counts != work {
                return Err("Metal work counts differ".into());
            }
            let ledger = hardware::ledger(&cells, &inputs.signals, &expected, ticks, &work)?;
            for (method, model) in &histories {
                let (raw, tally) = model.batch(num, ticks)?.run(&inputs.signals)?;
                equal(method.name(), &raw, &expected, ticks)?;
                for (row, obs) in ledger.iter().zip(&tally) {
                    row.check(*method, obs)?;
                }
            }
        }
        for &word in trace.iter().flatten() {
            digest.update(word.to_le_bytes());
        }
        let active = trace
            .chunks_exact(ticks)
            .filter(|t| t.iter().any(|s| s != &SILENT))
            .count();
        let Work {
            candidates,
            packets,
            visits,
        } = totals(&work);
        cases.push(
            json!({"probe":format!("{probe:?}"),"ticks":trace.len(),"active":active,
            "candidates":candidates,"packets":packets,"visits":visits}),
        );
    }
    Ok(
        json!({"method":format!("{mode:?}"),"teacher":teacher,"cases":cases,"projections":cells.len(),
        "packed_bytes":std::mem::size_of_val(graph.words()),"sha256":format!("{:x}",digest.finalize())}),
    )
}

pub(crate) fn run(seed: u64, seeds: u32, json: bool, bench: bool) -> Result<()> {
    let last = seed
        .checked_add(u64::from(seeds - 1))
        .ok_or("seed overflow")?;
    let backend = Backend::new()?;
    for id in seed..=last {
        let w = ordering::two_cues(id);
        let mut runs = vec![];
        for teacher in 0..2 {
            for mode in [Teaching::Original, Teaching::Shuffled, Teaching::Empty] {
                runs.push(verify(&w, teacher, mode, &backend)?);
            }
        }
        if json {
            println!("{}", json!({"seed":id,"runs":runs}));
        } else {
            let ticks: u64 = runs
                .iter()
                .flat_map(|r| r["cases"].as_array().unwrap())
                .map(|p| p["ticks"].as_u64().unwrap())
                .sum();
            println!("World {id} · {ticks} ticks matched · {} emitting detectors · {} packed bytes for teacher A",runs[0]["projections"],runs[0]["packed_bytes"]);
        }
        if bench && id == seed {
            timing::measure(&w, &backend, json)?;
        }
    }
    Ok(())
}
