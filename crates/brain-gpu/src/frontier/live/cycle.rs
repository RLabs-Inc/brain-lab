//! Compare schedules on a single lesson immediately followed by independent
//! queries. No teacher is visible to the inference encoder.
use super::super::Buffers;
pub use super::stages::Spans;
use super::stages::{Clock, Meter};
use super::{submit, Frame, Kernel, Live, Result};
use brain_core::{
    frontier::{Signal, Work},
    BrainError,
};
use metal::CommandBufferRef;
use objc::{runtime::Sel, Message};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Schedule {
    Fresh,
    Reuse,
    Combined,
    SplitBits,
    Sampled,
    Wide,
}

pub struct Cycle {
    model: Live,
    schedule: Schedule,
    scratch: Option<Buffers>,
    meter: Option<Meter>,
}

pub struct Response {
    pub trace: Vec<Signal>,
    pub work: Vec<Work>,
    /// Sum of completed buffer spans. None if any timestamp was missing.
    pub gpu: Option<Duration>,
    pub passes: Option<Spans>,
    /// Host recruitment and writing the teaching buffers.
    pub stage: Duration,
    pub submissions: usize,
}

// metal-rs 0.31 has no command time accessors. MTLCommandBuffer.h
// declares these two no-argument selectors as returning CFTimeInterval
// (double, in seconds). Read only on a completed macOS command buffer.
fn elapsed(cmd: &CommandBufferRef) -> Option<Duration> {
    // SAFETY: both selectors and their return types match MTLCommandBuffer.
    // The completed buffer is borrowed for the duration of both calls.
    let (start, end): (f64, f64) = unsafe {
        (
            cmd.send_message(Sel::register("GPUStartTime"), ()).ok()?,
            cmd.send_message(Sel::register("GPUEndTime"), ()).ok()?,
        )
    };
    if start <= 0. || end < start {
        return None;
    }
    Duration::try_from_secs_f64(end - start).ok()
}

impl Cycle {
    pub fn new(schedule: Schedule) -> Result<Self> {
        let kernel = match schedule {
            Schedule::SplitBits | Schedule::Sampled => Kernel::SplitBits,
            Schedule::Wide => Kernel::Wide,
            _ => Kernel::Live,
        };
        let model = Live::build(kernel)?;
        let meter = (schedule == Schedule::Sampled)
            .then(|| Meter::new(&model.resident.engine.gpu.device))
            .transpose()?;
        Ok(Self {
            model,
            meter,
            schedule,
            scratch: None,
        })
    }

    pub fn audit(&self) -> Result<(&[i32], &[u32])> {
        self.model.audit()
    }

    /// A cycle is a single state transition. If staging or execution fails,
    /// do not expose a stale prediction or allow retrying a partial update.
    pub fn run(
        &mut self,
        lesson: &[Option<Frame>],
        quiet: bool,
        inputs: &[Signal],
        ticks: usize,
    ) -> Result<Response> {
        if ticks == 0 || inputs.is_empty() || !inputs.len().is_multiple_of(ticks) {
            return Err(BrainError::InvalidConfig(
                "Expected one or more full inputs".into(),
            ));
        }
        let streams = inputs.len() / ticks;
        let model = &mut self.model;
        let start = Instant::now();
        let cost = model.stage(lesson, quiet)?;
        let stage = start.elapsed();
        let resident = &model.resident;
        // A growing graph can invalidate the counter bound, even for an
        // otherwise reusable batch.
        if self
            .scratch
            .as_ref()
            .is_some_and(|b| b.input.count == inputs.len() && b.ticks as usize == ticks)
        {
            resident.check_size(streams, ticks)?;
        } else {
            self.scratch = Some(resident.buffers(streams, ticks)?);
        }
        let buffers = self.scratch.as_mut().unwrap();
        buffers.write(inputs)?;
        let response = objc::rc::autoreleasepool(|| -> Result<Response> {
            let mut cmd = resident.engine.gpu.new_command_buffer();
            // Without an update there is no pair of passes to time.
            let meter = self.meter.as_ref().filter(|_| cost.update.touched != 0);
            let first = meter.map(|_| Clock::sample(&resident.engine.gpu.device));
            let mut gpu = Some(Duration::ZERO);
            let mut submissions = 1;
            if cost.update.touched != 0 {
                let enc = match meter {
                    Some(m) => m.encoder(&cmd, 0)?,
                    None => cmd.new_compute_command_encoder(),
                };
                model.encode(enc, cost.update.touched);
                if matches!(self.schedule, Schedule::Fresh | Schedule::Reuse) {
                    submit(&cmd)?;
                    gpu = elapsed(&cmd);
                    submissions += 1;
                    cmd = resident.engine.gpu.new_command_buffer();
                }
            }
            // Serial encoders on the same queue with tracked Metal buffers.
            let enc = match meter {
                Some(m) => m.encoder(&cmd, 2)?,
                None => cmd.new_compute_command_encoder(),
            };
            buffers.encode(resident, enc);
            submit(&cmd)?;
            let passes = meter
                .zip(first)
                .and_then(|(m, start)| m.read(start, Clock::sample(&resident.engine.gpu.device)));
            gpu = gpu.zip(elapsed(&cmd)).map(|(a, b)| a + b);
            let (trace, work) = buffers.read()?;
            Ok(Response {
                trace,
                work,
                gpu,
                passes,
                stage,
                submissions,
            })
        })?;
        if self.schedule == Schedule::Fresh {
            self.scratch = None;
        }
        model.complete(cost);
        Ok(response)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::{
        frontier::{live::Live as Cpu, SILENT},
        sequence::delay::wave::Volley,
    };

    #[test]
    fn combined_query_sees_current_lesson_even_when_the_shape_changes() {
        let code = |v: u8| Frame::new(std::array::from_fn(|i| v + i as u8)).unwrap();
        let [a, b, c] = [0, 30, 60].map(code);
        for policy in [
            Schedule::Fresh,
            Schedule::Reuse,
            Schedule::Combined,
            Schedule::SplitBits,
        ] {
            let mut cycle = Cycle::new(policy).unwrap();
            let mut cpu = Cpu::default();
            assert!(cycle.run(&[], true, &[SILENT], 0).is_err());
            for (streams, ticks, next) in [
                (1, 12, None),
                (1, 12, Some(b)),
                (2, 6, Some(b)),
                (1, 10, Some(c)),
                (1, 10, Some(c)),
            ] {
                let lesson = [Some(a), next];
                let u = cpu.teach(&lesson, true).unwrap();
                let mut inputs = vec![SILENT; streams * ticks];
                let mut expected = inputs.clone();
                let mut work = Vec::new();
                for (x, y) in inputs.chunks_mut(ticks).zip(expected.chunks_mut(ticks)) {
                    x[0] = Volley::from(a).bits();
                    work.push(cpu.run(x, y).unwrap());
                }
                let result = cycle.run(&lesson, true, &inputs, ticks).unwrap();
                assert_eq!(result.trace, expected);
                assert_eq!(result.work, work);
                let split = matches!(policy, Schedule::Fresh | Schedule::Reuse);
                assert_eq!(result.submissions, 1 + usize::from(split && u.touched != 0));
                assert_eq!(
                    cycle.audit().unwrap(),
                    (cpu.weights().as_flattened(), cpu.motor().as_flattened())
                );
            }
        }
    }

    #[test]
    fn full_wheel_slot_then_overflow_is_an_error_on_both_lane_mappings() {
        use brain_core::frontier::{CAP, DELAYS};
        let code = |v: u8| Frame::new(std::array::from_fn(|i| v + i as u8)).unwrap();
        for policy in [Schedule::Combined, Schedule::SplitBits] {
            let mut gpu = Cycle::new(policy).unwrap();
            let mut cpu = Cpu::default();
            let mut input = [SILENT; 2 * DELAYS + 1];
            // A simultaneous superposition drives every source. Each
            // packet arrives exactly one wheel revolution later.
            input[0] = [u32::MAX; 6];
            for i in 0..=CAP {
                let mut lesson = [None; DELAYS + 1];
                lesson[0] = Some(code(i as u8));
                lesson[DELAYS] = Some(code(150));
                cpu.teach(&lesson, false).unwrap();
                let mut out = [SILENT; 2 * DELAYS + 1];
                let expected = cpu.run(&input, &mut out);
                let actual = gpu.run(&lesson, false, &input, input.len());
                if i == CAP {
                    assert_eq!(expected.unwrap_err(), "Arrival queue full");
                    assert!(
                        matches!(actual,Err(BrainError::Gpu(ref msg)) if msg=="Arrival queue full")
                    );
                    assert!(gpu.audit().is_err());
                    assert!(gpu.run(&[], false, &input, input.len()).is_err());
                } else {
                    let result = actual.unwrap();
                    assert_eq!(result.trace, out);
                    assert_eq!(result.work, [expected.unwrap()]);
                    assert_eq!(result.work[0].packets, i as u64 + 1);
                }
            }
        }
    }

    #[test]
    fn wide_slot_is_still_bounded() {
        use crate::frontier::WIDE;
        let mut model = Live::wide().unwrap();
        let targets =
            [120, 140, 160].map(|v: u8| Frame::new(std::array::from_fn(|j| v + j as u8)).unwrap());
        let input = [[u32::MAX; 6], SILENT];
        let mut batch = [SILENT; 6];
        let mut sizes = [0; 3];
        let mut merged = SILENT;
        for i in 0..=WIDE {
            let group = i / 100;
            let x = Frame::new(std::array::from_fn(|j| match j {
                18 => 18 + (i % 100) as u8,
                19 => 118 + group as u8,
                _ => j as u8,
            }))
            .unwrap();
            let y = targets[group];
            sizes[group] += 1;
            for (out, word) in batch[2 * group].iter_mut().zip(Volley::from(x).bits()) {
                *out |= word;
            }
            for (out, word) in merged.iter_mut().zip(Volley::from(y).bits()) {
                *out |= word;
            }
            model.observe(&[Some(x), Some(y)], false).unwrap();
            if i + 1 == WIDE {
                let (output, counts) = model.batch(1, 2).unwrap().run(&input).unwrap();
                assert_eq!(output, [SILENT, merged]);
                assert_eq!(counts[0].packets, WIDE as u64);
                // Two concurrent streams exceed the local capacity. Check
                // their disjoint answers and reuse with changed inputs.
                let mut queries = model.batch(3, 2).unwrap();
                for rotation in 0..3 {
                    let (answers, work) = queries.run(&batch).unwrap();
                    for (j, counters) in work.iter().enumerate() {
                        let source = (j + rotation) % targets.len();
                        assert_eq!(answers[2 * j + 1], Volley::from(targets[source]).bits());
                        assert_eq!(counters.packets, sizes[source]);
                    }
                    batch.rotate_left(2);
                }
            }
        }
        let extra = model.batch(1, 2).unwrap().run(&input);
        assert!(matches!(extra,Err(BrainError::Gpu(ref msg)) if msg=="Arrival queue full"));
    }

    #[test]
    fn irregular_streams_with_collisions_match_after_every_update() {
        use rand::{rngs::StdRng, Rng, SeedableRng};
        let mut rng = StdRng::seed_from_u64(31);
        let codes: Vec<_> = (0..10)
            .map(|i| Frame::new(std::array::from_fn(|j| 16 * i + j as u8)).unwrap())
            .collect();
        let mut cpu = Cpu::default();
        use brain_core::sequence::delay::wave::{Path, Wave};
        let mut oracle = Wave::default();
        let mut devices = [Kernel::Live, Kernel::SplitBits].map(|k| Live::build(k).unwrap());
        let mut wide = Live::wide().unwrap();
        let (mut full, mut checked) = (0, 0);

        // The first two lessons force a collision. Later lessons vary
        // gaps, suppression, repetitions and the number of queries.
        let mut mixed = false;
        for i in 0..96 {
            let next = |i: usize| Some(codes[i]);
            let quiet = i % 3 == 2;
            let line = match i {
                0 => vec![next(0), None, next(4)],
                1 => vec![next(1), next(5)],
                _ => (0..rng.gen_range(3..=15))
                    .map(|_| {
                        if rng.gen_bool(0.45) {
                            None
                        } else {
                            next(rng.gen_range(0..codes.len()))
                        }
                    })
                    .collect(),
            };
            cpu.teach(&line, quiet).unwrap();
            if quiet {
                oracle.teach_with_silence(&line);
            } else {
                oracle.teach(&line);
            }
            for device in devices.iter_mut().chain([&mut wide]) {
                device.observe(&line, quiet).unwrap();
                assert_eq!(
                    device.audit().unwrap(),
                    (cpu.weights().as_flattened(), cpu.motor().as_flattened())
                );
            }
            // Check each stream separately. An overloaded read-only
            // query must not contaminate or suppress another trial.
            for _ in 0..(1 + i % 5) {
                let mut x = [SILENT; 55];
                let mut y = [SILENT; 55];
                x[0] = Volley::from(codes[0]).bits();
                x[1] = Volley::from(codes[1]).bits();
                for s in &mut x[4..19] {
                    if rng.gen_bool(0.25) {
                        *s = Volley::from(codes[rng.gen_range(0..codes.len())]).bits();
                    }
                }
                let mut wave = oracle.start(Path::Intact);
                let reference = x.map(|s| wave.tick(Volley::from_bits(s).unwrap().frame()).bits());
                let (wide_out, wide_work) = wide.batch(1, x.len()).unwrap().run(&x).unwrap();
                assert_eq!(wide_out, reference);
                let work = cpu.run(&x, &mut y);
                if work.is_ok() {
                    assert_eq!(y, reference);
                    checked += 1;
                    mixed |= y
                        .iter()
                        .any(|v| v.iter().map(|w| w.count_ones()).sum::<u32>() > 20);
                } else {
                    assert_eq!(work, Err("Arrival queue full"));
                    full += 1;
                }
                for gpu in &devices {
                    let actual = gpu.batch(1, x.len()).unwrap().run(&x);
                    match work {
                        Ok(expected) => {
                            let (output, counts) = actual.unwrap();
                            assert_eq!(output, reference);
                            assert_eq!(counts, [expected]);
                            assert_eq!(wide_work, counts);
                        }
                        Err(_) => assert!(
                            matches!(actual,Err(BrainError::Gpu(ref msg)) if msg=="Arrival queue full")
                        ),
                    }
                }
            }
        }
        eprintln!("Irregular streams: {checked} completed and {full} queue overflows");
        assert!(mixed);
        assert_eq!((checked, full), (278, 8));
    }
}
