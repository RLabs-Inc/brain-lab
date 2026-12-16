//! Changed teachers on identical prompts. Score full autonomous traces.
//! Only this module chooses the lessons, observes diagnostic readback or
//! knows which of the two conventions is currently expected.
use super::super::{Arm, Model, Scores};
use super::{
    equal, ordering, Frame, Graph, Path, Result, Signal, Teaching, Volley, Wave, World, CHANNELS,
    SILENT, TICKS,
};
use crate::propagation::{lesson, paced};
use brain_core::frontier::live::Live;
#[cfg(all(target_os = "macos", feature = "metal"))]
use brain_gpu::frontier::live::Live as Device;
use serde::Serialize;
use serde_json::json;
use sha2::{Digest, Sha256};

mod bench;
type Prompt = [Frame; 4];
const PERIOD: usize = 7 + TICKS;

#[derive(Serialize, Default)]
struct Score {
    before: usize,
    after: usize,
    held: usize,
    held_silent: usize,
    held_opener: usize,
    held_names: usize,
    held_missing_names: usize,
    held_premature: usize,
    rebuilt_visits: u64,
    live_visits: u64,
    rebuilt_packets: u64,
    live_packets: u64,
    stale: usize,
    lost: usize,
    gained: usize,
    unknown_name: usize,
    unknown_all: usize,
    symbols_before: usize,
    symbols_after: usize,
    symbols_held: usize,
    symbols_stale: usize,
    ticks: usize,
    rows: usize,
    quiet_only: usize,
    touched: usize,
    observations: usize,
    topology_words: usize,
    command_words: usize,
    graph_words: usize,
    unchanged_topology: usize,
}

struct Check {
    cpu: Live,
    #[cfg(all(target_os = "macos", feature = "metal"))]
    gpu: Device,
    reference: Wave,
    compiled: Graph,
    digest: Sha256,
}

impl Check {
    fn new() -> Result<Self> {
        Ok(Self {
            cpu: Live::default(),
            #[cfg(all(target_os = "macos", feature = "metal"))]
            gpu: Device::new()?,
            reference: Wave::default(),
            compiled: Graph::compile(&[], &[0; CHANNELS])?,
            digest: Sha256::new(),
        })
    }

    fn observe(&mut self, events: &[Frame], s: &mut Score) -> Result<()> {
        let ticks = lesson(events, true);
        self.reference.teach_with_silence(&ticks);
        // A full new snapshot uses no state from either incremental layout.
        self.compiled = Graph::compile(&self.reference.projections(), &[0; CHANNELS])?;
        let op = self.cpu.teach(&ticks, true)?;
        let layout = self.cpu.layout();
        if layout.rows() != self.reference.recruited()
            || layout.quiet_only() != self.reference.quiet_only()
        {
            return Err("Recruited detector counts differ".into());
        }
        s.touched += op.touched;
        s.observations += op.observations;
        s.topology_words += op.topology_words;
        s.unchanged_topology += usize::from(op.topology_words == 0);
        s.command_words += op.command_words;
        s.rows = layout.rows();
        s.graph_words = layout.words().len();
        s.quiet_only = layout.quiet_only();
        #[cfg(all(target_os = "macos", feature = "metal"))]
        {
            let cost = self.gpu.observe(&ticks, true)?;
            if op.touched != cost.update.touched || op.new_rows != cost.update.new_rows {
                return Err("GPU and CPU recruitment diverged".into());
            }
            let (weights, motor) = self.gpu.audit()?;
            if weights != self.cpu.weights().as_flattened()
                || motor != self.cpu.motor().as_flattened()
            {
                return Err("Metal weights or motor projections diverged after teaching".into());
            }
        }
        Ok(())
    }

    fn query(&mut self, prompts: &[Prompt], s: &mut Score) -> Result<Vec<Signal>> {
        let mut signals = Vec::with_capacity(prompts.len() * PERIOD);
        let mut reference = Vec::with_capacity(prompts.len() * PERIOD);
        for p in prompts {
            let mut ticks = paced(p);
            ticks.resize(PERIOD, None);
            let mut oracle = self.reference.start(Path::Intact);
            for event in ticks {
                signals.push(event.map_or(SILENT, |f| Volley::from(f).bits()));
                reference.push(oracle.tick(event).bits());
            }
        }
        let mut out = vec![SILENT; signals.len()];
        let mut work = Vec::new();
        for (input, trace) in signals
            .as_chunks::<PERIOD>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<PERIOD>().0)
        {
            let cost = self.compiled.run(input, trace)?;
            s.rebuilt_visits += cost.visits;
            s.rebuilt_packets += cost.packets;
        }
        equal("fresh graph", &out, &reference, PERIOD)?;
        for (input, trace) in signals
            .as_chunks::<PERIOD>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<PERIOD>().0)
        {
            let cost = self.cpu.run(input, trace)?;
            s.live_visits += cost.visits;
            s.live_packets += cost.packets;
            work.push(cost);
        }
        equal("live CPU", &out, &reference, PERIOD)?;
        #[cfg(all(target_os = "macos", feature = "metal"))]
        {
            let (spikes, counts) = self.gpu.batch(prompts.len(), PERIOD)?.run(&signals)?;
            equal("live Metal", &spikes, &reference, PERIOD)?;
            if counts != work {
                return Err("Live CPU and Metal work counts differ".into());
            }
        }
        for &word in out.iter().flatten() {
            self.digest.update(word.to_le_bytes());
        }
        s.ticks += out.len();
        Ok(out)
    }
}

fn correct(trace: &[Signal], reply: &[Frame], stop: Frame) -> bool {
    // Include every intervening gap, the marker and all remaining silence.
    let mut expected = [SILENT; TICKS];
    for (i, &event) in reply.iter().chain([&stop]).enumerate() {
        expected[2 * i + 1] = Volley::from(event).bits();
    }
    trace[PERIOD - TICKS..] == expected
}

fn symbols(m: &Model, x: &Prompt, y: &[Frame], stop: Frame) -> usize {
    usize::from(Scores::default().score(m.present(x, 0), y, stop, 1).exact)
}

fn stream(w: &World, initial: usize, mode: Teaching) -> Result<serde_json::Value> {
    let mut check = Check::new()?;
    let mut table = Model::new(Arm::Symbols, w.stop)?;
    let mut previous = None::<Vec<bool>>;
    let mut phases = vec![];
    for teacher in [initial, 1 - initial, 1 - initial] {
        let mut s = Score::default();
        for (i, l) in w.lessons.iter().enumerate() {
            // The forecast is complete before the teacher or the feedback
            // order is inspected. No free prediction becomes a lesson.
            let prediction = check.query(&[l.prompt], &mut s)?;
            let table_prediction = table.present(&l.prompt, 0);
            let j = if mode == Teaching::Shuffled {
                w.scrambled[i]
            } else {
                i
            };
            let reply = &w.lessons[j].replies[teacher];
            s.before += usize::from(correct(&prediction, reply, w.stop));
            s.symbols_before += usize::from(
                Scores::default()
                    .score(table_prediction, reply, w.stop, 1)
                    .exact,
            );
            if mode != Teaching::Empty {
                let mut line = l.prompt.to_vec();
                line.extend(reply);
                line.push(w.stop);
                check.observe(&line, &mut s)?;
                table.teach(&line, true)?;
            }
            let novel = w.probes[i % w.probes.len()].prompt;
            let [_, c, b, q] = novel;
            let probes = [
                l.prompt,
                novel,
                [w.unknown, c, b, q],
                [w.unknown, w.alternate_label, w.novel_label, w.unknown],
            ];
            let out = check.query(&probes, &mut s)?;
            let traces = out.as_chunks::<PERIOD>().0;
            s.after += usize::from(correct(&traces[0], &l.replies[teacher], w.stop));
            s.symbols_after += symbols(&table, &l.prompt, &l.replies[teacher], w.stop);
            s.unknown_name += usize::from(traces[2].iter().any(|x| x != &SILENT));
            s.unknown_all += usize::from(traces[3].iter().any(|x| x != &SILENT));
        }
        let prompts: Vec<_> = w.probes.iter().map(|l| l.prompt).collect();
        let out = check.query(&prompts, &mut s)?;
        let mut now = vec![];
        for (l, trace) in w.probes.iter().zip(out.as_chunks::<PERIOD>().0) {
            let right = correct(trace, &l.replies[teacher], w.stop);
            s.held += usize::from(right);
            let (prefix, release) = trace.split_at(PERIOD - TICKS);
            let target = |i: usize| Volley::from(l.replies[teacher][i]).bits();
            s.held_premature += usize::from(prefix.iter().any(|v| v != &SILENT));
            s.held_silent += usize::from(release.iter().all(|v| v == &SILENT));
            s.held_opener += usize::from(release[1] == target(0));
            s.held_names += usize::from(release[3] == target(1) && release[7] == target(3));
            s.held_missing_names += usize::from(release[3] == SILENT && release[7] == SILENT);
            s.stale += usize::from(correct(trace, &l.replies[1 - teacher], w.stop));
            s.symbols_held += symbols(&table, &l.prompt, &l.replies[teacher], w.stop);
            s.symbols_stale += symbols(&table, &l.prompt, &l.replies[1 - teacher], w.stop);
            now.push(right);
        }
        if let Some(old) = previous {
            for (was, &is) in old.into_iter().zip(&now) {
                s.lost += usize::from(was && !is);
                s.gained += usize::from(!was && is);
            }
        }
        previous = Some(now);
        phases.push(s);
    }
    Ok(
        json!({"method":format!("{mode:?}"),"initial":initial,"phases":phases,"sha256":format!("{:x}",check.digest.finalize())}),
    )
}

pub(crate) fn run(seed: u64, seeds: u32, json: bool, time: bool) -> Result<()> {
    let last = seed
        .checked_add(u64::from(seeds - 1))
        .ok_or("seed overflow")?;
    #[cfg(all(target_os = "macos", feature = "metal"))]
    eprintln!("CPU reference, rebuild, incremental CPU and incremental Metal");
    #[cfg(not(all(target_os = "macos", feature = "metal")))]
    eprintln!("CPU reference, rebuild and incremental CPU");
    for id in seed..=last {
        let w = ordering::two_cues(id);
        if time {
            return bench::measure(&w, json);
        }
        let mut runs = vec![];
        for teacher in 0..2 {
            for mode in [Teaching::Original, Teaching::Shuffled, Teaching::Empty] {
                let report = stream(&w, teacher, mode)?;
                if !json {
                    println!("World {id} · initial teacher {teacher} · {mode:?}");
                    for phase in report["phases"].as_array().unwrap() {
                        println!("before {}/288 · replay {}/288 · held {}/240 · opposite {} · checks on {} ticks",
                            phase["before"],phase["after"],phase["held"],phase["stale"],phase["ticks"]);
                    }
                }
                runs.push(report);
            }
        }
        if json {
            println!("{}", json!({"seed":id,"runs":runs}));
        }
    }
    Ok(())
}
