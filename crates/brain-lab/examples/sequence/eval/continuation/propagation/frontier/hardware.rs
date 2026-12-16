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

// Independent diagnostic. Replay observed CPU spikes through an uncompressed
// map of contact counts. Never pass this schedule to a model or shader.
#[derive(Default)]
pub(super) struct Ledger {
    peak: usize,
    scans: usize,
    checks: u64,
    packets: u64,
    visits: [u64; 3],
}

impl Ledger {
    pub(super) fn check(&self, i: usize, work: &Work) -> Result<()> {
        if (work.candidates, work.packets, work.visits)
            != (self.checks, self.packets, self.visits[i])
        {
            return Err(format!(
                "Bad work count {work:?}, expected {} checks, {} packets and {} visits",
                self.checks, self.packets, self.visits[i]
            )
            .into());
        }
        Ok(())
    }
}

pub(super) fn ledger(
    cells: &[Cell],
    x: &[Signal],
    y: &[Signal],
    ticks: usize,
    work: &[Work],
) -> Result<Vec<Ledger>> {
    use std::collections::{BTreeMap, BTreeSet};
    let mut contacts = BTreeMap::<Input, u64>::new();
    for c in cells {
        *contacts.entry(c.source).or_default() += 1;
        if let Some(b) = c.partner {
            contacts.entry(b).or_default();
        }
    }
    let masks = contacts
        .keys()
        .map(|t| t.signal)
        .collect::<BTreeSet<_>>()
        .len();
    let mut rows = vec![];
    for ((input, output), cpu) in x.chunks_exact(ticks).zip(y.chunks_exact(ticks)).zip(work) {
        let mut row = Ledger {
            checks: (ticks * masks) as u64,
            ..Default::default()
        };
        let mut due = vec![(0usize, 0usize, 0u64); ticks + brain_core::frontier::DELAYS];
        for (t, (&stimulus, &motor)) in input.iter().zip(output).enumerate() {
            if stimulus == SILENT {
                let (_, lists, edges) = due[t];
                let scan = 2 * lists >= cells.len().div_ceil(32);
                row.scans += usize::from(scan);
                row.visits[0] += edges;
                row.visits[1] += cells.len() as u64;
                row.visits[2] += if scan { cells.len() as u64 } else { edges };
            }
            let spikes = if stimulus == SILENT { motor } else { stimulus };
            if spikes == SILENT {
                continue;
            }
            for (tap, &n) in &contacts {
                if tap
                    .signal
                    .iter()
                    .zip(spikes)
                    .all(|(&need, have)| need & have == need)
                {
                    let slot = &mut due[t + tap.delay as usize];
                    slot.0 += 1;
                    slot.1 += usize::from(n != 0);
                    slot.2 += n;
                    row.packets += 1;
                    row.peak = row.peak.max(slot.0);
                }
            }
        }
        if row.packets != cpu.packets || row.visits[0] != cpu.visits {
            return Err("Diagnostic and packet scheduler disagree".into());
        }
        rows.push(row);
    }
    Ok(rows)
}

fn cpu(
    graph: &Graph,
    x: &[Signal],
    ticks: usize,
) -> std::result::Result<Measurement, &'static str> {
    let mut trace = vec![SILENT; x.len()];
    let mut work = Vec::with_capacity(x.len() / ticks);
    for (input, out) in x.chunks_exact(ticks).zip(trace.chunks_exact_mut(ticks)) {
        work.push(graph.run(input, out)?);
    }
    Ok(Measurement {
        trace,
        work,
        gpu: None,
    })
}

struct Setup {
    graph: Graph,
    devices: [Resident; 4],
    cells: Vec<Cell>,
    sizes: [usize; 2],
    packing: [u128; 2],
    upload: [u128; 4],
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
        let third = start.elapsed().as_nanos();
        let start = Instant::now();
        let adaptive = backend.lanes[2].upload(&image)?;
        let upload = [first, second, third, start.elapsed().as_nanos()];
        Ok(Self {
            graph,
            devices: [device, sparse, dense, adaptive],
            cells: cells.to_vec(),
            sizes,
            packing,
            upload,
        })
    }

    fn measure(&self, seed: u64, case: &str, x: &[Signal], ticks: usize, json: bool) -> Result<()> {
        const NAMES: [&str; 6] = ["cpu", "packets", "sparse", "full", "adaptive", "cpu8"];
        let streams = x.len() / ticks;
        let mut devices = self
            .devices
            .iter()
            .map(|d| d.batch(streams, ticks))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut wall = [[0u128; 31]; 6];
        let mut gpu = [[0u128; 31]; 6];
        let mut scores = [Work::default(); 6];
        let expected = cpu(&self.graph, x, ticks)?;
        let counts = ledger(&self.cells, x, &expected.trace, ticks, &expected.work)?;
        let peak = counts.iter().map(|r| r.peak).max().unwrap();
        let scans = counts.iter().map(|r| r.scans).sum::<usize>();
        let methods = if streams == 240 { 6 } else { 5 };
        let graph = &self.graph;

        std::thread::scope(|scope| -> Result<()> {
            let mut workers = vec![];
            if methods == 6 {
                for slice in x.chunks_exact(x.len() / 8) {
                    let (start, requests) = std::sync::mpsc::sync_channel::<()>(1);
                    let (done, results) = std::sync::mpsc::sync_channel(1);
                    scope.spawn(move || {
                        while requests.recv().is_ok() {
                            if done.send(cpu(graph, slice, ticks)).is_err() {
                                break;
                            }
                        }
                    });
                    workers.push((start, results));
                }
            }
            for repeat in 0..36 {
                for offset in 0..methods {
                    let i = (repeat + offset) % methods;
                    let start = Instant::now();
                    let result = black_box(match i {
                        0 => cpu(graph, x, ticks)?,
                        5 => {
                            for (tx, _) in &workers {
                                tx.send(())?;
                            }
                            let mut trace = Vec::with_capacity(x.len());
                            let mut work = Vec::with_capacity(streams);
                            for (_, rx) in &workers {
                                let part = rx.recv()??;
                                trace.extend(part.trace);
                                work.extend(part.work);
                            }
                            Measurement {
                                trace,
                                work,
                                gpu: None,
                            }
                        }
                        _ => devices[i - 1].measure(x)?,
                    });
                    let elapsed = start.elapsed().as_nanos();
                    equal(NAMES[i], &result.trace, &expected.trace, ticks)?;
                    if (2..=4).contains(&i) {
                        for (row, obs) in counts.iter().zip(&result.work) {
                            row.check(i - 2, obs)?;
                        }
                    } else if result.work != expected.work {
                        return Err("Packet counts differ".into());
                    }
                    scores[i] = totals(&result.work);
                    if repeat >= 5 {
                        wall[i][repeat - 5] = elapsed;
                        if (1..=4).contains(&i) {
                            gpu[i][repeat - 5] =
                                result.gpu.ok_or("Missing Metal command time")?.as_nanos();
                        }
                    }
                }
            }
            Ok(())
        })?;
        for i in 0..methods {
            wall[i].sort_unstable();
            gpu[i].sort_unstable();
            let index = usize::from((2..=4).contains(&i));
            let work = scores[i];
            let mid = wall[i][15];
            let p95 = wall[i][29];
            let device = (1..=4).contains(&i).then_some(gpu[i][15]);
            let upload = i.checked_sub(1).and_then(|j| self.upload.get(j));
            if json {
                println!(
                    "{}",
                    json!({"seed":seed,"case":case,"streams":streams,"ticks":ticks,
                    "method":NAMES[i],"rows":self.cells.len(),"bytes":self.sizes[index],"pack_ns":self.packing[index],"upload_ns":upload,
                    "checks":work.candidates,"packets":work.packets,"visits":work.visits,"peak":peak,"adaptive_scans":scans,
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
    let actual = cpu(&network.graph, &query.signals, query.ticks)?;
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
    use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};
    let mut rng = StdRng::seed_from_u64(seed);
    let mut mixed = [SILENT; 64];
    let mut sizes = std::array::from_fn::<_, 32, _>(|i| i + 1);
    sizes.shuffle(&mut rng);
    for (event, count) in mixed.iter_mut().step_by(2).zip(sizes) {
        let mut ids = std::array::from_fn::<_, 32, _>(|i| i);
        ids.shuffle(&mut rng);
        for &bit in &ids[..count] {
            event[0] |= 1 << bit;
        }
    }
    graph.measure(seed, "mixed", &mixed, mixed.len(), json)
}

/// Only for the native API comparison. Generate a fresh public synthetic
/// world. No user inputs, private model or persisted checkpoint are read.
pub(crate) fn fixture_for_submission(seed: u64) -> Result<()> {
    use std::io::{self, IsTerminal};
    if io::stdout().is_terminal() {
        return Err("Use scripts/check-metal4.sh to consume the fixture".into());
    }
    let w = ordering::two_cues(seed);
    let (n, activity) = fit(&w, 0, Teaching::Original);
    let query = Stimuli::new(&w, Probe::Ordinary);
    let oracle = query.reference(&n, w.probes.len());
    let cells = n.projections();
    let image = Image::compile(&cells)?;
    let graph = Graph::compile(&cells, &activity)?;
    let result = cpu(&graph, &query.signals, query.ticks)?;
    equal("CPU", &result.trace, &oracle, query.ticks)?;
    let counts: Vec<_> = ledger(&cells, &query.signals, &oracle, query.ticks, &result.work)?
        .into_iter()
        .flat_map(|row| [row.checks, row.packets, row.visits[0], 0])
        .collect();
    serde_json::to_writer(
        io::stdout().lock(),
        &json!({"seed":seed,"graph":image.words(),"ticks":query.ticks,
        "input":query.signals.as_flattened(),"oracle":oracle.as_flattened(),"counts":counts}),
    )?;
    Ok(())
}
