//! Compare schedules on a single lesson immediately followed by independent
//! queries. No teacher is visible to the inference encoder.
use super::super::Buffers;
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
}

pub struct Cycle {
    model: Live,
    schedule: Schedule,
    scratch: Option<Buffers>,
}

pub struct Response {
    pub trace: Vec<Signal>,
    pub work: Vec<Work>,
    /// Sum of completed buffer spans. None if any timestamp was missing.
    pub gpu: Option<Duration>,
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
        let kernel = if schedule == Schedule::SplitBits {
            Kernel::SplitBits
        } else {
            Kernel::Live
        };
        Ok(Self {
            model: Live::build(kernel)?,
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
            let mut gpu = Some(Duration::ZERO);
            let mut submissions = 1;
            if cost.update.touched != 0 {
                model.encode(&cmd, cost.update.touched);
                if matches!(self.schedule, Schedule::Fresh | Schedule::Reuse) {
                    submit(&cmd)?;
                    gpu = elapsed(&cmd);
                    submissions += 1;
                    cmd = resident.engine.gpu.new_command_buffer();
                }
            }
            // Serial encoders on the same queue with tracked Metal buffers.
            buffers.encode(resident, &cmd);
            submit(&cmd)?;
            gpu = gpu.zip(elapsed(&cmd)).map(|(a, b)| a + b);
            let (trace, work) = buffers.read()?;
            Ok(Response {
                trace,
                work,
                gpu,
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
}
