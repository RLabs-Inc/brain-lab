//! Measure scheduling only. Use the same held queries after each update
//! and reject timing results if any trace, counter or final state differs.
use super::{ordering, paced, Frame, Result, Signal, Volley, World, SILENT, TICKS};
use crate::propagation::lesson;
use brain_core::frontier::live::Live;
use brain_gpu::frontier::live::cycle::{Cycle, Response, Schedule};
use serde_json::json;
use std::time::{Duration, Instant};

const PERIOD: usize = 7 + TICKS;

#[derive(Default)]
struct Sample {
    wall: Vec<u128>,
    stage: Vec<u128>,
    gpu: Vec<u128>,
    teach: Vec<u128>,
    query: Vec<u128>,
    submissions: usize,
}

fn median(v: &[u128]) -> Option<u128> {
    v.get(v.len() / 2).copied()
}

impl Sample {
    fn push(&mut self, elapsed: Duration, r: &Response) {
        self.wall.push(elapsed.as_nanos());
        self.stage.push(r.stage.as_nanos());
        self.gpu.extend(r.gpu.map(|d| d.as_nanos()));
        if let Some(spans) = r.passes {
            self.teach.push(spans.teach.as_nanos());
            self.query.push(spans.query.as_nanos());
        }
        self.submissions += r.submissions;
    }

    fn report(mut self, seed: u64, streams: usize, method: &str, json: bool) {
        self.wall.sort_unstable();
        self.stage.sort_unstable();
        self.gpu.sort_unstable();
        self.teach.sort_unstable();
        self.query.sort_unstable();
        let n = self.wall.len();
        let teach = median(&self.teach);
        let query = median(&self.query);
        let invalid = if method == "Sampled" {
            n - self.teach.len()
        } else {
            0
        };
        let wall = median(&self.wall).unwrap();
        let p95 = self.wall[(95 * n).div_ceil(100) - 1];
        let stage = median(&self.stage).unwrap();
        let gpu = median(&self.gpu);
        let missing = if self.submissions > 0 {
            n - self.gpu.len()
        } else {
            0
        };
        if json {
            println!(
                "{}",
                json!({"seed":seed,"streams":streams,"method":method,"cycles":n,"ticks":n*streams*PERIOD,
                "submissions":self.submissions,"wall_ns":wall,"p95_ns":p95,"stage_ns":stage,
                "gpu_ns":gpu,"missing":missing,"teach_ns":teach,"query_ns":query,"missing_passes":invalid})
            );
        } else {
            let device = gpu.map_or_else(|| "—".to_owned(), |s| format!("{:.1}", s as f64 / 1e3));
            println!("{streams:3} streams · {method:10} · wall {:.1} µs · p95 {:.1} µs · teaching prep {:.1} µs · GPU {device} µs · {} submissions · {missing} missing",
                wall as f64/1e3,p95 as f64/1e3,stage as f64/1e3,self.submissions);
            if method == "Sampled" {
                let us = |x: Option<u128>| {
                    x.map_or_else(|| "—".to_owned(), |s| format!("{:.2}", s as f64 / 1e3))
                };
                println!(
                    "    Metal teaching {} µs · inference {} µs · {invalid} missing pairs",
                    us(teach),
                    us(query)
                );
            }
        }
    }
}

fn reference(cpu: &mut Live, ticks: &[Option<Frame>], input: &[Signal]) -> Result<Response> {
    let begin = Instant::now();
    cpu.teach(ticks, true)?;
    // CPU stage includes the signed update itself.
    let stage = begin.elapsed();
    let mut trace = vec![SILENT; input.len()];
    let mut work = Vec::with_capacity(input.len() / PERIOD);
    for (x, y) in input
        .as_chunks::<PERIOD>()
        .0
        .iter()
        .zip(trace.as_chunks_mut::<PERIOD>().0)
    {
        work.push(cpu.run(x, y)?);
    }
    Ok(Response {
        trace,
        work,
        stage,
        gpu: None,
        passes: None,
        submissions: 0,
    })
}

fn compare(
    w: &World,
    seed: u64,
    streams: usize,
    stages: bool,
    wide: bool,
    json: bool,
) -> Result<()> {
    let schedules: &[Schedule] = if stages {
        &[Schedule::SplitBits, Schedule::Sampled]
    } else if wide {
        &[Schedule::SplitBits, Schedule::Wide]
    } else {
        &[
            Schedule::Fresh,
            Schedule::Reuse,
            Schedule::Combined,
            Schedule::SplitBits,
        ]
    };
    let mut cpu = Live::default();
    let mut devices = schedules
        .iter()
        .copied()
        .map(Cycle::new)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let count = devices.len() + 1;
    let mut samples: Vec<_> = (0..count).map(|_| Sample::default()).collect();
    for (i, l) in w.lessons.iter().enumerate() {
        let mut line = l.prompt.to_vec();
        line.extend(&l.replies[0]);
        line.push(w.stop);
        let ticks = lesson(&line, true);
        let mut input = vec![SILENT; streams * PERIOD];
        for (j, x) in input.as_chunks_mut::<PERIOD>().0.iter_mut().enumerate() {
            let p = &w.probes[(i + j) % w.probes.len()].prompt;
            for (dst, src) in x.iter_mut().zip(paced(p)) {
                *dst = src.map_or(SILENT, |f| Volley::from(f).bits());
            }
        }
        let mut expected: Option<Response> = None;
        for offset in 0..count {
            let k = (i + offset) % count;
            let begin = Instant::now();
            let result = if k == 0 {
                reference(&mut cpu, &ticks, &input)?
            } else {
                devices[k - 1].run(&ticks, true, &input, PERIOD)?
            };
            samples[k].push(begin.elapsed(), &result);
            if let Some(first) = &expected {
                if result.trace != first.trace || result.work != first.work {
                    return Err(
                        format!("Trace or counters differed on lesson {i}, method {k}").into(),
                    );
                }
            } else {
                expected = Some(result);
            }
        }
    }
    for device in devices {
        if device.audit()? != (cpu.weights().as_flattened(), cpu.motor().as_flattened()) {
            return Err("Final live weights or projections differed".into());
        }
    }
    for (i, sample) in samples.into_iter().enumerate() {
        let method = if i == 0 {
            "Cpu".to_owned()
        } else {
            format!("{:?}", schedules[i - 1])
        };
        sample.report(seed, streams, &method, json);
    }
    Ok(())
}

pub(crate) fn run(seed: u64, stages: bool, wide: bool, json: bool) -> Result<()> {
    let w = ordering::two_cues(seed);
    for streams in [1, 16, w.probes.len()] {
        compare(&w, seed, streams, stages, wide, json)?;
    }
    Ok(())
}
