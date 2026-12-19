//! Persistent populations. A training command owns one threadgroup and
//! consumes its rows in order. Frozen groups share only read-only weights.
use crate::{
    frontier::{elapsed, submit},
    GpuBuffer, GpuDevice,
};
use brain_core::{
    columns::{Batch, Cell, Output, Spec, Spikes, Wiring, COLUMNS, MAX_LEN, MAX_ROWS, SILENCE},
    BrainError, Result,
};
use metal::{ComputePipelineState, MTLSize};
use std::time::Duration;

#[derive(Clone, Copy, Debug)]
#[repr(usize)]
pub enum Schedule {
    One,
    Two,
    Four,
    Eight,
}

impl Schedule {
    pub const ALL: [Self; 4] = [Self::One, Self::Two, Self::Four, Self::Eight];
    pub fn threads(self) -> usize {
        COLUMNS << self as usize
    }
}

pub struct Kernels {
    gpu: GpuDevice,
    pipelines: Vec<ComputePipelineState>,
}

impl Kernels {
    pub fn new() -> Result<Self> {
        let mut gpu = GpuDevice::new_quiet()?;
        let mut pipelines = Vec::new();
        for schedule in Schedule::ALL {
            let source = format!(
                "#define SHARE {}u\n{}",
                schedule.threads() / COLUMNS,
                include_str!("../shaders/columns.metal")
            );
            gpu.load_shaders(&source)?;
            let pipeline = gpu.get_pipeline("columns")?;
            if pipeline.thread_execution_width() != COLUMNS as u64
                || pipeline.max_total_threads_per_threadgroup() < schedule.threads() as u64
                || pipeline.static_threadgroup_memory_length()
                    > gpu.device.max_threadgroup_memory_length()
            {
                return Err(BrainError::Gpu(format!(
                    "Unsupported Metal column schedule {schedule:?}"
                )));
            }
            pipelines.push(pipeline);
        }
        Ok(Self { gpu, pipelines })
    }
    pub fn name(&self) -> &str {
        self.gpu.device.name()
    }
    pub fn recommended_bytes(&self) -> u64 {
        self.gpu.device.recommended_max_working_set_size()
    }
    pub fn allocate(&self, spec: Spec) -> Result<Resident<'_>> {
        let device = &self.gpu.device;
        if (spec.cells() * size_of::<Cell>()) as u64 > device.max_buffer_length() {
            return Err(BrainError::InvalidConfig(
                "Population exceeds device buffer limit".into(),
            ));
        }
        let cells = GpuBuffer::new(device, spec.cells());
        cells.fill([0; 2]);
        Ok(Resident {
            spec,
            kernels: self,
            cells,
            events: GpuBuffer::new(device, MAX_ROWS * MAX_LEN),
            teachers: GpuBuffer::new(device, MAX_ROWS),
            predictions: GpuBuffer::new(device, MAX_ROWS),
            // Bind a valid single tick even when tracing is disabled.
            trace: GpuBuffer::new(device, 1),
        })
    }
}

pub struct Resident<'a> {
    spec: Spec,
    kernels: &'a Kernels,
    cells: GpuBuffer<Cell>,
    events: GpuBuffer<u8>,
    teachers: GpuBuffer<u8>,
    predictions: GpuBuffer<u32>,
    trace: GpuBuffer<Spikes>,
}

impl Resident<'_> {
    pub fn cells(&self) -> &[Cell] {
        self.cells.as_slice()
    }
    pub fn auxiliary_bytes(&self) -> u64 {
        [
            &self.events.buffer,
            &self.teachers.buffer,
            &self.predictions.buffer,
            &self.trace.buffer,
        ]
        .iter()
        .map(|b| b.length())
        .sum()
    }

    pub fn run(
        &mut self,
        schedule: Schedule,
        batch: Batch<'_>,
        trace: bool,
    ) -> Result<(Output, Option<Duration>)> {
        let teach = batch.labels().is_some();
        let params = [
            self.spec.width(),
            self.spec.seed,
            batch.row_len() as u32,
            batch.rows() as u32,
            u32::from(teach),
            u32::from(self.spec.wiring == Wiring::Plastic),
            u32::from(trace),
        ];
        self.events.write(batch.bytes());
        if let Some(ys) = batch.labels() {
            self.teachers.write(ys);
        }
        self.predictions.as_mut_slice()[..batch.rows()].fill(u32::MAX);
        if trace {
            if self.trace.count < batch.bytes().len() {
                self.trace = GpuBuffer::new(&self.kernels.gpu.device, batch.bytes().len());
            }
            self.trace.as_mut_slice()[..batch.bytes().len()].fill([u32::MAX; COLUMNS]);
        }
        let time = objc::rc::autoreleasepool(|| -> Result<_> {
            let cmd = self.kernels.gpu.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.kernels.pipelines[schedule as usize]);
            enc.set_bytes(0, size_of_val(&params) as u64, params.as_ptr().cast());
            for (i, buf) in [
                &self.cells.buffer,
                &self.events.buffer,
                &self.teachers.buffer,
                &self.predictions.buffer,
                &self.trace.buffer,
            ]
            .iter()
            .enumerate()
            {
                enc.set_buffer((i + 1) as u64, Some(buf), 0);
            }
            let groups = if teach { 1 } else { batch.rows() };
            enc.dispatch_thread_groups(
                MTLSize::new(groups as u64, 1, 1),
                MTLSize::new(schedule.threads() as u64, 1, 1),
            );
            enc.end_encoding();
            submit(&cmd)?;
            Ok(elapsed(&cmd))
        })?;
        let predictions = self.predictions.as_slice()[..batch.rows()].to_vec();
        if predictions.iter().any(|&y| y > SILENCE) {
            return Err(BrainError::Gpu("Unwritten or invalid prediction".into()));
        }
        let trace = if trace {
            self.trace.as_slice()[..batch.bytes().len()].to_vec()
        } else {
            vec![]
        };
        Ok((Output { predictions, trace }, time))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::columns::Network;

    #[test]
    fn uneven_commands_mixed_feedback_and_silence() {
        let kernels = Kernels::new().unwrap();
        for schedule in Schedule::ALL {
            for wiring in [Wiring::Plastic, Wiring::Fixed] {
                let spec = Spec::new(4096, 42, wiring).unwrap();
                let mut cpu = Network::new(spec);
                let mut gpu = kernels.allocate(spec).unwrap();
                let lean = gpu.auxiliary_bytes();
                let mut trace_ticks = 1;
                for (rows, len, teach, trace) in [
                    (7, 4, false, false),
                    (1, 1, true, true),
                    (512, 2, true, true),
                    (31, 13, false, true),
                    (37, 32, true, true),
                    (23, 12, true, false),
                    (512, 1, false, false),
                    (33, 12, false, true),
                ] {
                    let x: Vec<_> = (0..rows * len).map(|i| (i * 131 + i / 37) as u8).collect();
                    let ys: Vec<_> = (0..rows).map(|i| (i * 255) as u8).collect();
                    let batch = Batch::new(&x, len, teach.then_some(ys.as_slice())).unwrap();
                    let expected = cpu.run(batch, trace);
                    let (actual, _) = gpu.run(schedule, batch, trace).unwrap();
                    if trace {
                        trace_ticks = trace_ticks.max(rows * len);
                    }
                    assert_eq!(
                        gpu.auxiliary_bytes(),
                        lean + ((trace_ticks - 1) * size_of::<Spikes>()) as u64
                    );
                    assert_eq!(
                        actual.predictions, expected.predictions,
                        "{schedule:?} {wiring:?}"
                    );
                    assert_eq!(
                        actual
                            .trace
                            .iter()
                            .zip(&expected.trace)
                            .position(|(x, y)| x != y),
                        None,
                        "{schedule:?} {wiring:?}"
                    );
                    assert_eq!(actual.trace.len(), expected.trace.len());
                    assert_eq!(
                        cpu.cells()
                            .iter()
                            .zip(gpu.cells())
                            .position(|(x, y)| x != y),
                        None,
                        "{schedule:?} {wiring:?}"
                    );
                }
            }
        }
    }
}
