//! One submission per batch, with independent clocks and no host readout
//! between ticks. Buffers persist between calls to the same batch.
pub mod lanes;
pub mod live;
use crate::{GpuBuffer, GpuDevice};
use brain_core::{
    frontier::{Graph, Signal, Work, CAP, DELAYS},
    BrainError, Result,
};
use metal::{
    CommandBufferRef, ComputeCommandEncoderRef, ComputePipelineState, MTLCommandBufferStatus,
    MTLSize,
};

use objc::{runtime::Sel, Message};
use std::{rc::Rc, time::Duration};

#[derive(Clone)]
pub struct Engine {
    gpu: Rc<GpuDevice>,
    pipeline: Rc<ComputePipelineState>,
    spill: usize,
}

const WIDE: usize = 256;

enum Kernel {
    Frozen,
    Live,
    SplitBits,
    Wide,
}

impl Engine {
    pub fn new() -> Result<Self> {
        Self::build(Kernel::Frozen)
    }

    fn build(kernel: Kernel) -> Result<Self> {
        let mut gpu = GpuDevice::new_quiet()?;
        let split = matches!(kernel, Kernel::SplitBits | Kernel::Wide);
        let spill = if matches!(kernel, Kernel::Wide) {
            WIDE - CAP
        } else {
            0
        };
        let available = gpu.device.max_threadgroup_memory_length();
        if (4 * DELAYS * (CAP + 1)) as u64 > available {
            return Err(BrainError::Gpu(
                "Timing wheel exceeds threadgroup memory".into(),
            ));
        }
        let src = format!(
            "#define DELAYS {DELAYS}u\n#define CAP {CAP}u\n#define SPILL {spill}u\n{}",
            include_str!("../shaders/frontier.metal")
        );
        let src = if matches!(kernel, Kernel::Frozen) {
            src
        } else {
            format!(
                "#define LIVE_ROWS 1\n{src}\n{}",
                include_str!("../shaders/teach.metal")
            )
        };
        let src = if split {
            format!("#define SPLIT_BITS 1\n{src}")
        } else {
            src
        };
        gpu.load_shaders(&src)?;
        let pipeline = gpu.get_pipeline("frontier")?;
        let required = pipeline.static_threadgroup_memory_length();
        if required > available {
            return Err(BrainError::Gpu(format!(
                "Kernel needs {required} bytes per threadgroup, device allows {available}"
            )));
        }
        if split && pipeline.thread_execution_width() != 32 {
            return Err(BrainError::Gpu(
                "Bit distribution requires 32 SIMD lanes".into(),
            ));
        }
        Ok(Self {
            gpu: Rc::new(gpu),
            pipeline: Rc::new(pipeline),
            spill,
        })
    }

    pub fn upload(&self, graph: &Graph) -> Result<Resident> {
        self.upload_words(graph.words())
    }

    fn upload_words(&self, words: &[u32]) -> Result<Resident> {
        if std::mem::size_of_val(words) as u64 > self.gpu.device.max_buffer_length() {
            return Err(BrainError::InvalidConfig(
                "Graph exceeds Metal buffer limit".into(),
            ));
        }
        Ok(Resident {
            engine: self.clone(),
            motor: None,
            graph: GpuBuffer::from_slice(&self.gpu.device, words),
        })
    }
}

pub struct Resident {
    engine: Engine,
    graph: GpuBuffer<u32>,
    motor: Option<GpuBuffer<u32>>,
}

impl Resident {
    pub fn batch(&self, streams: usize, ticks: usize) -> Result<Batch<'_>> {
        Ok(Batch {
            resident: self,
            buffers: self.buffers(streams, ticks)?,
        })
    }

    fn buffers(&self, streams: usize, ticks: usize) -> Result<Buffers> {
        self.check_size(streams, ticks)?;
        let dev = &self.engine.gpu.device;
        let len = streams * ticks;
        Ok(Buffers {
            ticks: ticks as u32,
            input: GpuBuffer::new(dev, len),
            output: GpuBuffer::new(dev, len),
            stats: GpuBuffer::new(dev, streams),
            spill: (self.engine.spill != 0)
                .then(|| GpuBuffer::new(dev, streams * DELAYS * self.engine.spill)),
        })
    }

    fn check_size(&self, streams: usize, ticks: usize) -> Result<()> {
        let dev = &self.engine.gpu.device;
        let len = streams.saturating_mul(ticks);
        let spill = streams.saturating_mul(DELAYS * self.engine.spill);
        // Each directory, packet and edge can be visited at most once per
        // tick. Bound shader counters and byte addressing before dispatch.
        if len == 0
            || spill > u32::MAX as usize
            || spill as u64 * 4 > dev.max_buffer_length()
            || len > u32::MAX as usize / 6
            || ticks.saturating_mul(self.graph.count) > u32::MAX as usize
            || len as u64 * std::mem::size_of::<Signal>() as u64 > dev.max_buffer_length()
        {
            return Err(BrainError::InvalidConfig(
                "Invalid batch size or counter range".into(),
            ));
        }
        Ok(())
    }
}

pub struct Batch<'a> {
    resident: &'a Resident,
    buffers: Buffers,
}

struct Buffers {
    ticks: u32,
    input: GpuBuffer<Signal>,
    output: GpuBuffer<Signal>,
    stats: GpuBuffer<[u32; 4]>,
    spill: Option<GpuBuffer<u32>>,
}

// metal-rs 0.31 has no command time accessors. MTLCommandBuffer.h
// declares these two no-argument selectors as returning CFTimeInterval
// (double, in seconds). Read only on a completed macOS command buffer.
pub(crate) fn elapsed(cmd: &CommandBufferRef) -> Option<Duration> {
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

pub struct Measurement {
    pub trace: Vec<Signal>,
    pub work: Vec<Work>,
    pub gpu: Option<Duration>,
}

impl Batch<'_> {
    pub fn run(&mut self, inputs: &[Signal]) -> Result<(Vec<Signal>, Vec<Work>)> {
        let output = self.execute(inputs, false)?;
        Ok((output.trace, output.work))
    }

    pub fn measure(&mut self, inputs: &[Signal]) -> Result<Measurement> {
        self.execute(inputs, true)
    }

    fn execute(&mut self, inputs: &[Signal], time: bool) -> Result<Measurement> {
        self.buffers.write(inputs)?;
        objc::rc::autoreleasepool(|| {
            let cmd = self.resident.engine.gpu.new_command_buffer();
            self.buffers
                .encode(self.resident, cmd.new_compute_command_encoder());
            submit(&cmd)?;
            let gpu = if time { elapsed(&cmd) } else { None };
            let (trace, work) = self.buffers.read()?;
            Ok(Measurement { trace, work, gpu })
        })
    }
}

pub(crate) fn submit(cmd: &CommandBufferRef) -> Result<()> {
    cmd.commit();
    cmd.wait_until_completed();
    if cmd.status() != MTLCommandBufferStatus::Completed {
        return Err(BrainError::Gpu(format!(
            "Event dispatch failed: {:?}",
            cmd.status()
        )));
    }
    Ok(())
}

impl Buffers {
    fn write(&mut self, inputs: &[Signal]) -> Result<()> {
        if inputs.len() != self.input.count {
            return Err(BrainError::InvalidConfig("Wrong input length".into()));
        }
        self.input.write(inputs);
        Ok(())
    }
    fn encode(&self, resident: &Resident, encoder: &ComputeCommandEncoderRef) {
        let pipeline = &resident.engine.pipeline;
        encoder.set_compute_pipeline_state(pipeline);
        for (i, buf) in [
            &resident.graph.buffer,
            &self.input.buffer,
            &self.output.buffer,
            &self.stats.buffer,
        ]
        .into_iter()
        .enumerate()
        {
            encoder.set_buffer(i as u64, Some(buf), 0);
        }
        if let Some(motor) = &resident.motor {
            encoder.set_buffer(5, Some(&motor.buffer), 0);
        }
        if let Some(spill) = &self.spill {
            encoder.set_buffer(6, Some(&spill.buffer), 0);
        }
        encoder.set_bytes(4, 4, (&self.ticks as *const u32).cast());
        encoder.dispatch_thread_groups(
            MTLSize::new(self.stats.count as u64, 1, 1),
            MTLSize::new(pipeline.thread_execution_width(), 1, 1),
        );
        encoder.end_encoding();
    }
    fn read(&self) -> Result<(Vec<Signal>, Vec<Work>)> {
        let mut work = Vec::with_capacity(self.stats.count);
        for &[c, p, v, failed] in self.stats.as_slice() {
            if failed != 0 {
                return Err(BrainError::Gpu("Arrival queue full".into()));
            }
            work.push(Work {
                candidates: c.into(),
                packets: p.into(),
                visits: v.into(),
            });
        }
        Ok((self.output.read(), work))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::frontier::{Cell, Input, SILENT};

    #[test]
    fn mixed_bursts_delays_and_overload_match_cpu() {
        let engine = Engine::new().unwrap();
        let input = |x, delay| Input {
            signal: [x, 0, 0, 0, 0, 0],
            delay,
        };
        let edge = |v| Cell {
            source: input(v, 1),
            partner: None,
            strength: 1,
            output: [2, 0, 0, 0, 0, 0],
        };
        let mut cells: Vec<_> = (1..=CAP as u32 + 1).map(edge).collect();
        cells.push(Cell {
            source: input(2, 1),
            partner: Some(input(1, DELAYS as u32)),
            strength: 1,
            output: [4, 0, 0, 0, 0, 0],
        });
        let graph = Graph::compile(&cells, &[0; 192]).unwrap();
        let resident = engine.upload(&graph).unwrap();
        let mut batch = resident.batch(1, DELAYS + 3).unwrap();
        let mut ticks = [SILENT; DELAYS + 3];
        ticks[0][0] = 127;
        assert!(batch
            .run(&ticks)
            .unwrap_err()
            .to_string()
            .contains("queue full"));
        ticks[0][0] = 1;
        let mut expected = [SILENT; DELAYS + 3];
        let work = graph.run(&ticks, &mut expected).unwrap();
        assert_eq!(expected[DELAYS][0], 6);
        assert_eq!(batch.run(&ticks).unwrap(), (expected.to_vec(), vec![work]));
    }

    #[test]
    fn a_firing_launches_the_next_inputs() {
        let engine = Engine::new().unwrap();
        let mask = |v| [v, 0, 0, 0, 0, 0];
        let cells = [(1, 2), (2, 4)].map(|(from, to)| Cell {
            source: Input {
                signal: mask(from),
                delay: 2,
            },
            partner: None,
            strength: 1,
            output: mask(to),
        });
        let graph = Graph::compile(&cells, &[0; 192]).unwrap();
        let resident = engine.upload(&graph).unwrap();
        let mut batch = resident.batch(1, 5).unwrap();
        let (out, _) = batch
            .run(&[mask(1), SILENT, SILENT, SILENT, SILENT])
            .unwrap();
        assert_eq!(out, [SILENT, SILENT, mask(2), SILENT, mask(4)]);
    }
}
