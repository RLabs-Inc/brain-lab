//! Time equal, pre-encoded queries. Predictions, including the controlled
//! activity sweep, are checked outside the clock before we publish costs.
use super::{
    equal, fit, ordering, totals, Backend, Graph, History, Image, Probe, Result, Signal, Stimuli,
    Teaching, Traversal, Work, CHANNELS, SILENT,
};
use brain_core::frontier::{Cell, Input};
use brain_gpu::frontier::{Measurement, Resident};
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet},
    hint::black_box,
    time::Instant,
};

// Independent diagnostic. Replay observed CPU spikes through an uncompressed
// map of contact counts. Never pass this schedule to a model or shader.
#[derive(Default)]
pub(super) struct Ledger {
    peak: usize,
    scans: usize,
    checks: u64,
    packets: u64,
    sparse: u64,
    full: u64,
    adaptive: u64,
    sparse_steps: u64,
    full_steps: u64,
    adaptive_steps: u64,
    striped_steps: u64,
    packed_steps: u64,
}

#[derive(Default)]
struct Due {
    packets: usize,
    lists: BTreeMap<Signal, Vec<u64>>,
}

impl Ledger {
    fn free_tick(&mut self, slot: &mut Due, rows: u64) {
        let full_steps = rows.div_ceil(32);
        let lists = slot.lists.values().flatten();
        let scan = 2 * lists.clone().count() as u64 >= full_steps;
        let edges: u64 = lists.clone().sum();
        let sparse_steps: u64 = lists.map(|n| n.div_ceil(32)).sum();
        self.scans += usize::from(scan);
        self.sparse += edges;
        self.full += rows;
        self.adaptive += if scan { rows } else { edges };
        self.sparse_steps += sparse_steps;
        self.full_steps += full_steps;
        self.adaptive_steps += if scan { full_steps } else { sparse_steps };

        // Earlier spikes had longer delays to the same arrival time.
        // Pop the shortest remaining delay of each active source.
        loop {
            let mut longest = 0;
            let mut total = 0;
            for n in slot.lists.values_mut().filter_map(Vec::pop) {
                longest = longest.max(n);
                total += n;
            }
            if total == 0 {
                break;
            }
            self.striped_steps += longest;
            self.packed_steps += total.div_ceil(32);
        }
    }

    fn steps(&self, method: Traversal) -> u64 {
        match method {
            Traversal::Full => self.full_steps,
            Traversal::Adaptive => self.adaptive_steps,
            Traversal::Striped => self.striped_steps,
            Traversal::Packed => self.packed_steps,
            Traversal::Sparse => self.sparse_steps,
        }
    }

    pub(super) fn check(&self, method: Traversal, work: &Work) -> Result<()> {
        let visits = match method {
            Traversal::Full => self.full,
            Traversal::Adaptive => self.adaptive,
            Traversal::Sparse | Traversal::Striped | Traversal::Packed => self.sparse,
        };
        if (work.candidates, work.packets, work.visits) != (self.checks, self.packets, visits) {
            return Err(format!(
                "Bad work count {work:?}, expected {} checks, {} packets and {} visits",
                self.checks, self.packets, visits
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
        let mut due = Vec::new();
        due.resize_with(ticks + brain_core::frontier::DELAYS, Due::default);
        for (t, (&stimulus, &motor)) in input.iter().zip(output).enumerate() {
            if stimulus == SILENT {
                row.free_tick(&mut due[t], cells.len() as u64);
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
                    slot.packets += 1;
                    if n > 0 {
                        slot.lists.entry(tap.signal).or_default().push(n);
                    }
                    row.packets += 1;
                    row.peak = row.peak.max(slot.packets);
                }
            }
        }
        if row.packets != cpu.packets || row.sparse != cpu.visits {
            return Err("Diagnostic and packet scheduler disagree".into());
        }
        rows.push(row);
    }
    Ok(rows)
}

#[derive(Clone, Copy)]
enum Host<'a> {
    Packet(&'a Graph),
    Bits(&'a History),
}

fn cpu(
    graph: Host<'_>,
    x: &[Signal],
    ticks: usize,
) -> std::result::Result<Measurement, &'static str> {
    let mut trace = vec![SILENT; x.len()];
    let mut work = Vec::with_capacity(x.len() / ticks);
    for (input, out) in x.chunks_exact(ticks).zip(trace.chunks_exact_mut(ticks)) {
        work.push(match graph {
            Host::Packet(g) => g.run(input, out)?,
            Host::Bits(g) => g.run(input, out)?,
        });
    }
    Ok(Measurement {
        trace,
        work,
        gpu: None,
    })
}

struct Device {
    method: Option<Traversal>,
    resident: Resident,
    upload: u128,
}

#[derive(Clone, Copy)]
enum Study {
    Original,
    Grouping,
    Matched,
}

#[derive(Clone, Copy)]
enum Method<'a> {
    Serial(Host<'a>),
    Parallel(Host<'a>),
    Metal(usize),
}

struct Setup {
    graph: Graph,
    history: Option<History>,
    devices: Vec<Device>,
    cells: Vec<Cell>,
    sizes: [usize; 3],
    packing: [u128; 3],
}

impl Setup {
    fn new(
        backend: &Backend,
        cells: &[Cell],
        activity: &[u32; CHANNELS],
        study: Study,
    ) -> Result<Self> {
        let start = Instant::now();
        let graph = Graph::compile(cells, activity)?;
        let packet = start.elapsed().as_nanos();
        let start = Instant::now();
        let image = Image::compile(cells)?;
        let mut packing = [packet, start.elapsed().as_nanos(), 0];
        let mut sizes = [std::mem::size_of_val(graph.words()), image.bytes(), 0];
        let mut devices = vec![];
        let start = Instant::now();
        let resident = backend.engine.upload(&graph)?;
        devices.push(Device {
            method: None,
            resident,
            upload: start.elapsed().as_nanos(),
        });
        for &(method, ref pipeline) in &backend.lanes {
            let grouped = matches!(method, Traversal::Striped | Traversal::Packed);
            if matches!(study, Study::Original) && grouped {
                continue;
            }
            let start = Instant::now();
            let resident = pipeline.upload(&image)?;
            devices.push(Device {
                method: Some(method),
                resident,
                upload: start.elapsed().as_nanos(),
            });
        }
        let history = matches!(study, Study::Matched).then(|| {
            let start = Instant::now();
            let history = History::new(image);
            packing[2] = packing[1] + start.elapsed().as_nanos();
            sizes[2] = history.bytes();
            history
        });
        Ok(Self {
            graph,
            history,
            devices,
            cells: cells.to_vec(),
            sizes,
            packing,
        })
    }

    fn measure(&self, seed: u64, case: &str, x: &[Signal], ticks: usize, json: bool) -> Result<()> {
        let streams = x.len() / ticks;
        let mut devices = self
            .devices
            .iter()
            .map(|d| d.resident.batch(streams, ticks))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let parallel = streams >= 8 && streams.is_multiple_of(8);
        let packet = Host::Packet(&self.graph);
        let history = self.history.as_ref().map(Host::Bits);
        let mut order = vec![Method::Serial(packet)];
        order.extend((0..devices.len()).map(Method::Metal));
        order.extend(history.map(Method::Serial));
        if parallel {
            order.push(Method::Parallel(packet));
            order.extend(history.map(Method::Parallel));
        }
        let device = |i: usize| match order[i] {
            Method::Metal(j) => Some(&self.devices[j]),
            _ => None,
        };
        let name = |i: usize| match order[i] {
            Method::Metal(j) => self.devices[j].method.map_or("packets", Traversal::name),
            Method::Serial(Host::Packet(_)) => "cpu",
            Method::Parallel(Host::Packet(_)) => "cpu8",
            Method::Serial(Host::Bits(_)) => "bits",
            Method::Parallel(Host::Bits(_)) => "bits8",
        };
        let methods = order.len();
        let mut wall = vec![[0u128; 31]; methods];
        let mut gpu = vec![[0u128; 31]; methods];
        let mut scores = vec![Work::default(); methods];
        let expected = cpu(Host::Packet(&self.graph), x, ticks)?;
        let counts = ledger(&self.cells, x, &expected.trace, ticks, &expected.work)?;
        let peak = counts.iter().map(|r| r.peak).max().unwrap();
        let scans = counts.iter().map(|r| r.scans).sum::<usize>();
        std::thread::scope(|scope| -> Result<()> {
            let mut workers = vec![];
            if parallel {
                for slice in x.chunks_exact(x.len() / 8) {
                    let (start, requests) = std::sync::mpsc::sync_channel::<Host<'_>>(1);
                    let (done, results) = std::sync::mpsc::sync_channel(1);
                    scope.spawn(move || {
                        while let Ok(source) = requests.recv() {
                            if done.send(cpu(source, slice, ticks)).is_err() {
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
                    let result = black_box(match order[i] {
                        Method::Serial(source) => cpu(source, x, ticks)?,
                        Method::Parallel(source) => {
                            for (tx, _) in &workers {
                                tx.send(source).map_err(|_| "CPU worker disconnected")?;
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
                        Method::Metal(j) => devices[j].measure(x)?,
                    });
                    let elapsed = start.elapsed().as_nanos();
                    equal(name(i), &result.trace, &expected.trace, ticks)?;
                    let comparison = match order[i] {
                        Method::Serial(Host::Bits(_)) | Method::Parallel(Host::Bits(_)) => {
                            Some(Traversal::Sparse)
                        }
                        _ => device(i).and_then(|d| d.method),
                    };
                    if let Some(method) = comparison {
                        for (row, obs) in counts.iter().zip(&result.work) {
                            row.check(method, obs)?;
                        }
                    } else if result.work != expected.work {
                        return Err("Packet counts differ".into());
                    }
                    scores[i] = totals(&result.work);
                    if repeat >= 5 {
                        wall[i][repeat - 5] = elapsed;
                        if device(i).is_some() {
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
            let method = device(i).and_then(|d| d.method);
            let steps = method.map(|m| counts.iter().map(|r| r.steps(m)).sum::<u64>());
            let index = match order[i] {
                Method::Serial(Host::Bits(_)) | Method::Parallel(Host::Bits(_)) => 2,
                _ => usize::from(method.is_some()),
            };
            let work = scores[i];
            let mid = wall[i][15];
            let p95 = wall[i][29];
            let upload = device(i).map(|d| d.upload);
            let command = device(i).map(|_| gpu[i][15]);
            if json {
                println!(
                    "{}",
                    json!({"seed":seed,"case":case,"streams":streams,"ticks":ticks,
                    "method":name(i),"rows":self.cells.len(),"bytes":self.sizes[index],"pack_ns":self.packing[index],"upload_ns":upload,
                    "checks":work.candidates,"packets":work.packets,"visits":work.visits,"peak":peak,"adaptive_scans":scans,
                    "wall_ns":mid,"p95_ns":p95,"gpu_ns":command,"steps":steps})
                );
            } else {
                let us =
                    command.map_or_else(|| "—".to_string(), |v| format!("{:.2}", v as f64 / 1e3));
                println!("{case:10} ×{streams:3} · {:8} · median {:8.2} µs · p95 {:8.2} µs · GPU {us} µs · {} packets · {} visits",name(i),mid as f64/1e3,p95 as f64/1e3,work.packets,work.visits);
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

// One fixed coincidence graph, indexed by either end of each active
// pair. The first 512 rows also fix mask numbering across layouts.
fn recurrent(advance: u32) -> Vec<Cell> {
    let tap = |i: u32, delay| Input {
        signal: [1 << i, 0, 0, 0, 0, 0],
        delay,
    };
    let mut cells = vec![];
    for delay in 1..=2 {
        for source in 18..32 {
            for partner in 0..32 {
                if cells.len() < 512 && (delay > 1 || source > partner) {
                    cells.push(Cell {
                        source: tap(source, delay),
                        partner: Some(tap(partner, 1)),
                        strength: 1,
                        output: tap(source, 1).signal,
                    });
                }
            }
        }
    }
    for left in 0..16 {
        for right in 16..18 {
            cells.push(Cell {
                source: tap(left, 1),
                partner: Some(tap(right, 1)),
                strength: 1,
                // Each of the 18 bits is needed again at the next tick.
                output: tap(
                    if right == 16 {
                        (left + advance) % 16
                    } else {
                        16 + left % 2
                    },
                    1,
                )
                .signal,
            });
        }
    }
    cells
}

fn feedback(backend: &Backend, seed: u64, json: bool) -> Result<()> {
    const TICKS: usize = 513;
    let mut x = [SILENT; TICKS];
    x[0][0] = (1 << 18) - 1;
    let mut cells = recurrent(0);
    let mut wanted = [x[0]; TICKS];
    wanted[0] = SILENT;
    for (case, lists) in [("loop16", 16), ("loop2", 2)] {
        if lists == 2 {
            for cell in &mut cells[512..] {
                std::mem::swap(&mut cell.source, cell.partner.as_mut().unwrap());
            }
        }
        let setup = Setup::new(backend, &cells, &[0; CHANNELS], Study::Grouping)?;
        let result = cpu(Host::Packet(&setup.graph), &x, TICKS)?;
        equal(case, &result.trace, &wanted, TICKS)?;
        let row = &ledger(&cells, &x, &result.trace, TICKS, &result.work)?[0];
        let free = TICKS as u64 - 1;
        if cells.len() != 544
            || row.packets != 18 * TICKS as u64
            || row.sparse != 32 * free
            || row.sparse_steps != lists * free
            || row.striped_steps != 32 / lists * free
            || row.packed_steps != free
        {
            return Err("Recurrent control changed its workload".into());
        }
        setup.measure(seed, case, &x, TICKS, json)?;
    }
    Ok(())
}

fn learned(backend: &Backend, seed: u64, study: Study) -> Result<(Setup, Stimuli)> {
    let w = ordering::two_cues(seed);
    let (n, activity) = fit(&w, 0, Teaching::Original);
    let query = Stimuli::new(&w, Probe::Ordinary);
    let network = Setup::new(backend, &n.projections(), &activity, study)?;
    let actual = cpu(Host::Packet(&network.graph), &query.signals, query.ticks)?;
    equal(
        "CPU",
        &actual.trace,
        &query.reference(&n, w.probes.len()),
        query.ticks,
    )?;
    Ok((network, query))
}

pub(crate) fn concurrency(seed: u64, json: bool, matched: bool) -> Result<()> {
    let study = if matched {
        Study::Matched
    } else {
        Study::Grouping
    };
    use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};
    const TICKS: usize = 513;
    const STREAMS: usize = 240;
    let backend = Backend::new()?;
    let (network, query) = learned(&backend, seed, study)?;
    let ring = Setup::new(&backend, &recurrent(1), &[0; CHANNELS], study)?;

    // A strict minimum among all rotations excludes both phase copies
    // and short cycles. Shuffle before choosing prefixes for the sweep.
    let mut rng = StdRng::seed_from_u64(seed);
    let mut orbits: Vec<_> = (1..=u16::MAX)
        .filter(|&m| m.count_ones() == 10 && (1..16).all(|k| m.rotate_left(k) > m))
        .collect();
    orbits.shuffle(&mut rng);
    let mut x = vec![SILENT; STREAMS * TICKS];
    let mut expected = vec![SILENT; x.len()];
    for (i, orbit) in orbits[..STREAMS].iter().enumerate() {
        let initial = orbit.rotate_left(rng.gen_range(0..16));
        let state = |t: usize| u32::from(initial.rotate_left(t as u32)) | (3 << 16);
        x[i * TICKS][0] = state(0);
        for t in 1..TICKS {
            expected[i * TICKS + t][0] = state(t);
        }
    }
    let actual = cpu(Host::Packet(&ring.graph), &x, TICKS)?;
    equal("rotation", &actual.trace, &expected, TICKS)?;
    if actual
        .work
        .iter()
        .any(|w| w.packets != 12 * TICKS as u64 || w.visits != 20 * (TICKS as u64 - 1))
    {
        return Err("Rotation changed the sustained workload".into());
    }
    for streams in [1, 8, 32, 64, 128, STREAMS] {
        network.measure(
            seed,
            "learned",
            &query.signals[..streams * query.ticks],
            query.ticks,
            json,
        )?;
        ring.measure(seed, "ring", &x[..streams * TICKS], TICKS, json)?;
    }
    Ok(())
}

pub(crate) fn run(seed: u64, json: bool, grouped: bool) -> Result<()> {
    let backend = Backend::new()?;
    let study = if grouped {
        Study::Grouping
    } else {
        Study::Original
    };
    let (network, query) = learned(&backend, seed, study)?;
    for streams in [1, query.signals.len() / query.ticks] {
        network.measure(
            seed,
            "learned",
            &query.signals[..streams * query.ticks],
            query.ticks,
            json,
        )?;
    }
    let graph = Setup::new(&backend, &fixture(), &[0; CHANNELS], study)?;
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
    graph.measure(seed, "mixed", &mixed, mixed.len(), json)?;
    if grouped {
        feedback(&backend, seed, json)?;
    }
    Ok(())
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
    let result = cpu(Host::Packet(&graph), &query.signals, query.ticks)?;
    equal("CPU", &result.trace, &oracle, query.ticks)?;
    let counts: Vec<_> = ledger(&cells, &query.signals, &oracle, query.ticks, &result.work)?
        .into_iter()
        .flat_map(|row| [row.checks, row.packets, row.sparse, 0])
        .collect();
    serde_json::to_writer(
        io::stdout().lock(),
        &json!({"seed":seed,"graph":image.words(),"ticks":query.ticks,
        "input":query.signals.as_flattened(),"oracle":oracle.as_flattened(),"counts":counts}),
    )?;
    Ok(())
}
