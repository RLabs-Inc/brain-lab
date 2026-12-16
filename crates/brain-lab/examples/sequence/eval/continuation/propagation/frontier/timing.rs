//! Wall time includes a full trace. Growth controls copy real detectors
//! onto novel input masks without changing projections or the live inputs.
use super::*;
use brain_core::frontier::Cell;
use rand::{rngs::StdRng, seq::index, SeedableRng};
use std::{collections::BTreeMap, hint::black_box, time::Instant};

fn expand(base: &[Cell], copies: usize, shared: bool) -> (Vec<Cell>, Option<Signal>) {
    let mut cells = Vec::with_capacity(base.len() * copies);
    cells.extend_from_slice(base);
    let mut rng = StdRng::seed_from_u64(173);
    let mut witness = None;
    for k in 1..copies {
        let mut mapping = BTreeMap::new();
        let mut remap = |signal| {
            *mapping.entry(signal).or_insert_with(|| {
                let mut mask = SILENT;
                for i in index::sample(&mut rng, 180, if shared { 20 } else { 19 })
                    .iter()
                    .chain((!shared).then_some(180 + k % 12))
                {
                    mask[i / 32] |= 1 << (i % 32);
                }
                mask
            })
        };
        for mut c in base.iter().copied() {
            c.source.signal = remap(c.source.signal);
            if let Some(tap) = &mut c.partner {
                tap.signal = remap(tap.signal);
            } else {
                witness = Some(c.source.signal);
            }
            cells.push(c);
        }
    }
    (cells, witness)
}

// Median elapsed nanoseconds for an entire submission. Timing is separate
// from accuracy and excludes teacher lookup, graph packing and scoring.
fn median<T>(mut f: impl FnMut() -> Result<T>) -> Result<u128> {
    for _ in 0..5 {
        black_box(f()?);
    }
    let mut elapsed = [0; 31];
    for x in &mut elapsed {
        let t = Instant::now();
        let value = black_box(f()?);
        *x = t.elapsed().as_nanos();
        drop(value);
    }
    elapsed.sort_unstable();
    Ok(elapsed[15])
}

pub(super) fn measure(w: &World, _backend: &Backend, json: bool) -> Result<()> {
    let (n, activity) = fit(w, 0, Teaching::Original);
    let q = Stimuli::new(w, Probe::Ordinary);
    let start = Instant::now();
    let base = n.projections();
    let export_ns = start.elapsed().as_nanos();
    let sizes = [1, w.probes.len()];
    let reference = q.reference(&n, sizes[1]);
    let reference_ns = [
        median(|| Ok(q.reference(&n, sizes[0])))?,
        median(|| Ok(q.reference(&n, sizes[1])))?,
    ];
    let mut baseline = None;
    if !json {
        println!("Warm medians in microseconds per submission · work counts per submission");
    }
    for (copies, shared) in [(1, false), (16, false), (256, false), (256, true)] {
        let (cells, witness) = expand(&base, copies, shared);
        let population = if copies == 1 {
            "original"
        } else if shared {
            "shared"
        } else {
            "tagged"
        };
        for (routing, frequencies) in [("first", [0; CHANNELS]), ("rare", activity)] {
            let start = Instant::now();
            let graph = Graph::compile(&cells, &frequencies)?;
            let packing_ns = start.elapsed().as_nanos();
            #[cfg(all(target_os = "macos", feature = "metal"))]
            let (resident, upload_ns) = {
                let start = Instant::now();
                let resident = _backend.engine.upload(&graph)?;
                (resident, start.elapsed().as_nanos())
            };
            if copies > 1 {
                let mut signals = [SILENT; 25];
                signals[0] = witness.ok_or("No single-contact witness")?;
                let mut out = [SILENT; 25];
                graph.run(&signals, &mut out)?;
                #[cfg(all(target_os = "macos", feature = "metal"))]
                equal(
                    "cold source",
                    &resident.batch(1, signals.len())?.run(&signals)?.0,
                    &out,
                    signals.len(),
                )?;
                if out.iter().all(|x| x == &SILENT) {
                    return Err("Cold region never fired".into());
                }
            }
            for (i, &streams) in sizes.iter().enumerate() {
                let length = streams * q.ticks;
                let (trace, work) = q.cpu(&graph, streams)?;
                equal("packed CPU", &trace, &reference[..length], q.ticks)?;
                if streams == sizes[1] {
                    let earlier = baseline.get_or_insert_with(|| work.clone());
                    if earlier
                        .iter()
                        .zip(&work)
                        .any(|(a, b)| a.visits != b.visits || a.packets != b.packets)
                    {
                        return Err("Dormant connections added packets or detector visits".into());
                    }
                }
                let Work {
                    candidates,
                    packets,
                    visits,
                } = totals(&work);
                let cpu_ns = median(|| q.cpu(&graph, streams))?;
                #[cfg(all(target_os = "macos", feature = "metal"))]
                let (gpu_ns, setup_ns) = {
                    let start = Instant::now();
                    let mut batch = resident.batch(streams, q.ticks)?;
                    let setup = start.elapsed().as_nanos();
                    let inputs = &q.signals[..length];
                    let (result, counts) = batch.run(inputs)?;
                    equal("packed Metal", &result, &trace, q.ticks)?;
                    if counts != work {
                        return Err("Packed Metal work changed".into());
                    }
                    (Some(median(|| Ok(batch.run(inputs)?))?), Some(setup))
                };
                #[cfg(not(all(target_os = "macos", feature = "metal")))]
                let (gpu_ns, setup_ns, upload_ns) = (None::<u128>, None::<u128>, None::<u128>);
                if json {
                    println!(
                        "{}",
                        json!({"population":population,"copies":copies,"routing":routing,"streams":streams,"export_ns":export_ns,
                        "pack_ns":packing_ns,"upload_ns":upload_ns,"setup_ns":setup_ns,
                        "packed_bytes":std::mem::size_of_val(graph.words()),"projections":cells.len(),
                        "candidates":candidates,"packets":packets,"visits":visits,
                        "reference_ns":reference_ns[i],"cpu_ns":cpu_ns,"metal_ns":gpu_ns})
                    );
                } else {
                    let us = |ns: u128| ns as f64 / 1000.;
                    let gpu =
                        gpu_ns.map_or_else(|| "off".to_owned(), |ns| format!("{:.2}", us(ns)));
                    println!("{copies:3}× {population:8} {routing:5} {streams:3} queries · reference {:.2} · CPU {:.2} · Metal {gpu} · {candidates} candidate tests · {packets} packets · {visits} visits",us(reference_ns[i]),us(cpu_ns));
                }
            }
        }
    }
    Ok(())
}
