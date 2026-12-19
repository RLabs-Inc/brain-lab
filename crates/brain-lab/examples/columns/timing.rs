//! Warm latency. Each schedule retains its own state for the entire sweep.
//! No reference predictions enter a worker or a Metal buffer.
use super::{
    device::Fleet,
    inputs::{lessons, shuffled, Mode, Rows, LEN},
    wiring_name, Result,
};
use brain_core::columns::{Cell, Network, Spec};
use brain_gpu::columns::{Kernels, Schedule};
use serde_json::json;
use std::{hint::black_box, sync::mpsc::sync_channel, time::Instant};

const WARM: usize = 5;
const TRIALS: usize = 31;
const RUNS: usize = WARM + TRIALS;
const WORKERS: usize = 8;
const BATCH: usize = 256;

#[derive(Default, Clone)]
struct Times {
    wall: Vec<u128>,
    gpu: Vec<u128>,
}

struct Study<'a> {
    spec: Spec,
    fleet: Fleet<'a>,
    json: bool,
    cpu_setup_ns: u128,
}

impl Study<'_> {
    fn measure(
        &mut self,
        inputs: &[Rows],
        mut host: impl FnMut(usize, bool) -> Result<Vec<u32>>,
    ) -> Result<()> {
        let rows = inputs[0].batch().rows();
        let train = inputs[0].teach;
        let parallel = !train && rows == BATCH;
        let mut names = vec!["cpu".to_owned()];
        names.extend(Schedule::ALL.map(|s| format!("metal{}", s.threads())));
        if parallel {
            names.push("cpu8".to_owned());
        }
        let mut times = vec![Times::default(); names.len()];

        for (rep, request) in inputs.iter().enumerate() {
            let batch = request.batch();
            let mut reference = None;
            for offset in 0..names.len() {
                let i = (offset + rep) % names.len();
                let start = Instant::now();
                let (predictions, device) = if i == 0 || i > Schedule::ALL.len() {
                    (host(rep, i != 0)?, None)
                } else {
                    let schedule = Schedule::ALL[i - 1];
                    let (result, interval) =
                        self.fleet.models[i - 1].run(schedule, batch, false)?;
                    (
                        result.predictions,
                        Some(interval.ok_or("Missing Metal command interval")?),
                    )
                };
                black_box(&predictions);
                let wall = start.elapsed().as_nanos();
                if predictions.len() != rows
                    || reference
                        .as_ref()
                        .is_some_and(|first| first != &predictions)
                {
                    return Err(format!(
                        "{} predictions differ in trial {rep}, {rows} rows, teaching {train}",
                        names[i]
                    )
                    .into());
                }
                if reference.is_none() {
                    reference = Some(predictions);
                }
                if rep >= WARM {
                    times[i].wall.push(wall);
                    if let Some(d) = device {
                        times[i].gpu.push(d.as_nanos());
                    }
                }
            }
        }
        for (i, mut t) in times.into_iter().enumerate() {
            if t.wall.len() != TRIALS {
                return Err("Incomplete trials".into());
            }
            t.wall.sort_unstable();
            t.gpu.sort_unstable();
            let mid = t.wall[TRIALS / 2];
            let p95 = t.wall[(TRIALS * 95).div_ceil(100) - 1];
            let gpu = t.gpu.get(TRIALS / 2).copied();
            let mode = if train { "train" } else { "frozen" };
            let spec = self.spec;
            let aux = gpu.map(|_| self.fleet.models[i - 1].auxiliary_bytes());
            let setup = gpu.map_or(self.cpu_setup_ns, |_| self.fleet.allocation_ns[i - 1]);
            if self.json {
                println!(
                    "{}",
                    json!({"seed":spec.seed,"cells":spec.cells(),"wiring":wiring_name(spec),
                    "mode":mode,"rows":rows,"bytes_per_row":LEN,"method":names[i],
                    "population_bytes":spec.cells()*size_of::<Cell>(),"device_aux_bytes":aux,
                    "trials":TRIALS,"setup_ns":setup,"wall_ns":mid,"p95_ns":p95,"gpu_ns":gpu})
                );
            } else {
                let span = gpu.map_or_else(
                    || "—".to_string(),
                    |ns| format!("{:.2}", ns as f64 / 1000.0),
                );
                println!("{:9} · {:7} · {mode:6} ×{rows:3} · {:8} · {:9.2} µs · p95 {:9.2} µs · GPU {span} µs",
                    spec.cells(),wiring_name(spec),names[i],mid as f64/1000.0,p95 as f64/1000.0);
            }
        }
        Ok(())
    }

    fn frozen_batch(&mut self, network: &Network, inputs: &[Rows]) -> Result<()> {
        std::thread::scope(|scope| -> Result<()> {
            let mut workers = vec![];
            for id in 0..WORKERS {
                let (tx, requests) = sync_channel::<usize>(1);
                let (done, rx) = sync_channel(1);
                scope.spawn(move || {
                    while let Ok(rep) = requests.recv() {
                        let size = LEN * BATCH / WORKERS;
                        let x = &inputs[rep].bytes[id * size..(id + 1) * size];
                        let answers: Vec<_> = x
                            .as_chunks::<LEN>()
                            .0
                            .iter()
                            .map(|row| network.predict(row, |_| {}))
                            .collect();
                        if done.send(answers).is_err() {
                            break;
                        }
                    }
                });
                workers.push((tx, rx));
            }
            self.measure(inputs, |rep, parallel| {
                if !parallel {
                    return Ok(read(network, &inputs[rep]));
                }
                for (tx, _) in &workers {
                    tx.send(rep)?;
                }
                let mut out = Vec::with_capacity(BATCH);
                for (_, rx) in &workers {
                    out.extend(rx.recv()?);
                }
                Ok(out)
            })
        })
    }
}

fn read(network: &Network, rows: &Rows) -> Vec<u32> {
    rows.bytes
        .as_chunks::<LEN>()
        .0
        .iter()
        .map(|row| network.predict(row, |_| {}))
        .collect()
}

pub(super) fn run(spec: Spec, kernels: &Kernels, json: bool) -> Result<()> {
    if cfg!(debug_assertions) {
        return Err("Build the columns example with --release for timings".into());
    }
    let fleet = Fleet::new(kernels, spec)?;
    let start = Instant::now();
    let mut network = Network::new(spec);
    // Metal explicitly writes every cell on allocation. Do the same on
    // CPU to avoid charging lazy page initialization to early requests.
    black_box(&mut network).reset();
    let cpu_setup_ns = start.elapsed().as_nanos();
    let mut study = Study {
        spec,
        fleet,
        json,
        cpu_setup_ns,
    };
    let data = lessons(spec.seed, RUNS * 65 / 2);
    let order = shuffled(&data, spec.seed);
    let mut remaining = order.iter().copied();
    for size in [1, 64] {
        let requests: Vec<_> = (0..RUNS)
            .map(|_| Rows::new(remaining.by_ref().take(size), 0, Mode::Teach))
            .collect();
        study.measure(&requests, |rep, _| {
            Ok(network.run(requests[rep].batch(), false).predictions)
        })?;
        study.fleet.audit(&network)?;
    }
    let mut held = order.iter().copied().cycle();
    for size in [1, BATCH] {
        let requests: Vec<_> = (0..RUNS)
            .map(|_| Rows::new(held.by_ref().take(size), 0, Mode::Replay))
            .collect();
        if size == BATCH {
            study.frozen_batch(&network, &requests)?;
        } else {
            study.measure(&requests, |rep, _| Ok(read(&network, &requests[rep])))?;
        }
        study.fleet.audit(&network)?;
    }
    Ok(())
}
