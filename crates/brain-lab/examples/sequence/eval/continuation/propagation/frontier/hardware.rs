//! Time equal, pre-encoded queries. Predictions, including the controlled
//! activity sweep, are checked outside the clock before we publish costs.
use super::{
    equal, fit, ordering, totals, Backend, Graph, Image, Probe, Result, Signal, Stimuli, Teaching,
    Work, CHANNELS, SILENT,
};
use brain_core::frontier::{Cell, Input};
use brain_gpu::frontier::{Measurement, Resident};
use serde_json::json;
use std::{hint::black_box, time::Instant};

pub(super) fn compare_work(
    sparse: bool,
    obs: &Work,
    base: &Work,
    x: &[Signal],
    edges: usize,
) -> Result<()> {
    let visits = if sparse {
        base.visits
    } else {
        (x.iter().filter(|s| **s == SILENT).count() * edges) as u64
    };
    if obs.packets != base.packets || obs.visits != visits {
        return Err(format!(
            "Unexpected packet/edge count {obs:?}, expected {} and {visits}",
            base.packets
        )
        .into());
    }
    Ok(())
}

struct Setup {
    graph: Graph,
    devices: [Resident; 3],
    rows: usize,
    sizes: [usize; 2],
    packing: [u128; 2],
    upload: [u128; 3],
}

impl Setup {
    fn new(backend: &Backend, cells: &[Cell], activity: &[u32; CHANNELS]) -> Result<Self> {
        let start = Instant::now();
        let graph = Graph::compile(cells, activity)?;
        let packet = start.elapsed().as_nanos();
        let start = Instant::now();
        let image = Image::compile(cells)?;
        let packing = [packet, start.elapsed().as_nanos()];
        let sizes = [std::mem::size_of_val(graph.words()), image.bytes()];
        let start = Instant::now();
        let device = backend.engine.upload(&graph)?;
        let first = start.elapsed().as_nanos();
        let start = Instant::now();
        let sparse = backend.lanes[0].upload(&image)?;
        let second = start.elapsed().as_nanos();
        let start = Instant::now();
        let dense = backend.lanes[1].upload(&image)?;
        let upload = [first, second, start.elapsed().as_nanos()];
        Ok(Self {
            graph,
            devices: [device, sparse, dense],
            rows: cells.len(),
            sizes,
            packing,
            upload,
        })
    }

    fn cpu(&self, x: &[Signal], ticks: usize) -> Result<Measurement> {
        let mut trace = vec![SILENT; x.len()];
        let mut work = Vec::with_capacity(x.len() / ticks);
        for (stimulus, out) in x.chunks_exact(ticks).zip(trace.chunks_exact_mut(ticks)) {
            work.push(self.graph.run(stimulus, out)?);
        }
        Ok(Measurement {
            trace,
            work,
            gpu: None,
        })
    }

    fn measure(&self, seed: u64, case: &str, x: &[Signal], ticks: usize, json: bool) -> Result<()> {
        const NAMES: [&str; 4] = ["cpu", "packets", "sparse", "full"];
        let streams = x.len() / ticks;
        let mut devices = self
            .devices
            .iter()
            .map(|d| d.batch(streams, ticks))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut wall = [[0u128; 31]; 4];
        let mut gpu = [[0u128; 31]; 4];
        let mut scores = [Work::default(); 4];
        let expected = self.cpu(x, ticks)?;
        for repeat in 0..36 {
            for offset in 0..4 {
                let i = (repeat + offset) % 4;
                let start = Instant::now();
                let result = black_box(if i == 0 {
                    self.cpu(x, ticks)?
                } else {
                    devices[i - 1].measure(x)?
                });
                let elapsed = start.elapsed().as_nanos();
                equal(NAMES[i], &result.trace, &expected.trace, ticks)?;
                if i <= 1 && result.work != expected.work {
                    return Err("Packet counts differ".into());
                }
                if i >= 2 {
                    for ((obs, base), input) in result
                        .work
                        .iter()
                        .zip(&expected.work)
                        .zip(x.chunks_exact(ticks))
                    {
                        compare_work(i == 2, obs, base, input, self.rows)?;
                    }
                }
                scores[i] = totals(&result.work);
                if repeat >= 5 {
                    wall[i][repeat - 5] = elapsed;
                    if i > 0 {
                        gpu[i][repeat - 5] =
                            result.gpu.ok_or("Missing Metal command time")?.as_nanos();
                    }
                }
            }
        }
        for i in 0..4 {
            wall[i].sort_unstable();
            gpu[i].sort_unstable();
            let index = usize::from(i >= 2);
            let work = scores[i];
            let mid = wall[i][15];
            let p95 = wall[i][29];
            let device = (i != 0).then_some(gpu[i][15]);
            let upload = i.checked_sub(1).map(|j| self.upload[j]);
            if json {
                println!(
                    "{}",
                    json!({"seed":seed,"case":case,"streams":streams,"ticks":ticks,
                    "method":NAMES[i],"rows":self.rows,"bytes":self.sizes[index],"pack_ns":self.packing[index],"upload_ns":upload,
                    "checks":work.candidates,"packets":work.packets,"visits":work.visits,
                    "wall_ns":mid,"p95_ns":p95,"gpu_ns":device})
                );
            } else {
                let us =
                    device.map_or_else(|| "—".to_string(), |v| format!("{:.2}", v as f64 / 1e3));
                println!("{case:10} ×{streams:3} · {:8} · median {:8.2} µs · p95 {:8.2} µs · GPU {us} µs · {} packets · {} visits",NAMES[i],mid as f64/1e3,p95 as f64/1e3,work.packets,work.visits);
            }
        }
        Ok(())
    }
}

// Every source requires a distinct spike in word 0. Motor projections
// occupy other words so the stimulus alone controls simultaneous activity.
// Low and high fan-out populations inhabit the very same graph.
fn fixture() -> Vec<Cell> {
    let tap = |i: usize| Input {
        signal: [1 << i, 0, 0, 0, 0, 0],
        delay: 1,
    };
    let mut cells = vec![];
    for i in 0..32 {
        let degree = if i < 16 { 2 } else { 32 };
        for j in 0..degree {
            let mut output = SILENT;
            output[1 + j % 5] = 1 << i;
            cells.push(Cell {
                source: tap(i),
                partner: (j != 0).then(|| tap((i + j) % 32)),
                strength: 1,
                output,
            });
        }
    }
    cells
}

pub(crate) fn run(seed: u64, json: bool) -> Result<()> {
    let backend = Backend::new()?;
    let w = ordering::two_cues(seed);
    let (n, activity) = fit(&w, 0, Teaching::Original);
    let query = Stimuli::new(&w, Probe::Ordinary);
    let network = Setup::new(&backend, &n.projections(), &activity)?;
    let actual = network.cpu(&query.signals, query.ticks)?;
    equal(
        "CPU",
        &actual.trace,
        &query.reference(&n, w.probes.len()),
        query.ticks,
    )?;
    for streams in [1, w.probes.len()] {
        network.measure(
            seed,
            "learned",
            &query.signals[..streams * query.ticks],
            query.ticks,
            json,
        )?;
    }
    let graph = Setup::new(&backend, &fixture(), &[0; CHANNELS])?;
    for (case, offset, size) in [
        ("quiet", 0, 0),
        ("low1", 0, 1),
        ("high1", 16, 1),
        ("low4", 0, 4),
        ("high4", 16, 4),
        ("low16", 0, 16),
        ("high16", 16, 16),
        ("all", 0, 32),
    ] {
        let mut x = [SILENT; 64];
        for event in x.iter_mut().step_by(2) {
            event[0] = (((1u64 << size) - 1) << offset) as u32;
        }
        graph.measure(seed, case, &x, x.len(), json)?;
    }
    Ok(())
}
