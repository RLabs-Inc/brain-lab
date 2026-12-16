//! CPU recruitment with a resident, GPU-written signed weight and motor
//! bank. Teaching borrows the entire device model mutably. A batch cannot
//! outlive its graph or overlap a replacement of its buffers.
pub mod cycle;
mod stages;
use super::{submit, Batch, Engine, Kernel, Resident};
use crate::GpuBuffer;
use brain_core::{
    frontier::live::{Layout, Update},
    sequence::Frame,
    BrainError, Result,
};
use metal::{ComputeCommandEncoderRef, ComputePipelineState, MTLSize};

#[derive(Clone, Copy, Debug, Default)]
pub struct Cost {
    pub update: Update,
    /// Bytes written to shared memory including relocations and commands.
    pub written: usize,
    pub relocated: usize,
    pub allocated: usize,
}

pub struct Live {
    layout: Layout,
    resident: Resident,
    weights: GpuBuffer<i32>,
    commands: GpuBuffer<u32>,
    teach: ComputePipelineState,
    valid: bool,
    last: Cost,
}

const _: () = assert!(brain_core::sequence::ACTIVE == 20 && brain_core::sequence::CHANNELS == 180);
fn invalid(msg: &str) -> BrainError {
    BrainError::Gpu(msg.into())
}

fn grow<T: bytemuck::Pod>(
    engine: &Engine,
    buf: &mut GpuBuffer<T>,
    size: usize,
    keep: usize,
    cost: &mut Cost,
) -> Result<()> {
    if buf.count >= size {
        return Ok(());
    }
    let next = size
        .checked_next_power_of_two()
        .ok_or_else(|| invalid("Capacity overflow"))?;
    if next > u32::MAX as usize
        || next as u64 * std::mem::size_of::<T>() as u64 > engine.gpu.device.max_buffer_length()
    {
        return Err(invalid("Resident buffer too large"));
    }
    let fresh = GpuBuffer::new(&engine.gpu.device, next);
    if keep > 0 {
        fresh.write(&buf.as_slice()[..keep]);
        let bytes = keep * std::mem::size_of::<T>();
        cost.relocated += bytes;
        cost.written += bytes;
    }
    *buf = fresh;
    Ok(())
}

impl Live {
    pub fn new() -> Result<Self> {
        Self::build(Kernel::Live)
    }

    /// Explicitly reserve 256 packets per arrival slot. Uses the split-bit
    /// lane mapping. No automatic retries after a failed query.
    pub fn wide() -> Result<Self> {
        Self::build(Kernel::Wide)
    }

    fn build(kernel: Kernel) -> Result<Self> {
        let engine = Engine::build(kernel)?;
        let teach = engine.gpu.get_pipeline("teach")?;
        if teach.thread_execution_width() != 32 {
            return Err(invalid("Teaching requires 32 SIMD lanes"));
        }
        let layout = Layout::default();
        let device = &engine.gpu.device;
        Ok(Self {
            weights: GpuBuffer::zeros(device, 1),
            commands: GpuBuffer::zeros(device, 1),
            resident: Resident {
                graph: GpuBuffer::from_slice(device, layout.words()),
                motor: Some(GpuBuffer::zeros(device, 1)),
                engine,
            },
            layout,
            teach,
            valid: true,
            last: Cost::default(),
        })
    }

    pub fn last_cost(&self) -> Cost {
        self.last
    }
    pub fn rows(&self) -> usize {
        self.layout.rows()
    }
    pub fn quiet_only(&self) -> usize {
        self.layout.quiet_only()
    }

    pub fn batch(&self, streams: usize, ticks: usize) -> Result<Batch<'_>> {
        if !self.valid {
            return Err(invalid("Resident update did not complete"));
        }
        self.resident.batch(streams, ticks)
    }

    /// Diagnostic readback, outside the inference path.
    pub fn audit(&self) -> Result<(&[i32], &[u32])> {
        if !self.valid {
            return Err(invalid("Resident update did not complete"));
        }
        Ok((
            &self.weights.as_slice()[..self.rows() * 180],
            &self.resident.motor.as_ref().unwrap().as_slice()[..self.rows() * 7],
        ))
    }

    pub fn observe(&mut self, ticks: &[Option<Frame>], quiet: bool) -> Result<Cost> {
        let cost = self.stage(ticks, quiet)?;
        if cost.update.touched != 0 {
            objc::rc::autoreleasepool(|| {
                let cmd = self.resident.engine.gpu.new_command_buffer();
                self.encode(cmd.new_compute_command_encoder(), cost.update.touched);
                submit(&cmd)
            })?;
        }
        self.complete(cost);
        Ok(cost)
    }

    fn stage(&mut self, ticks: &[Option<Frame>], quiet: bool) -> Result<Cost> {
        if !self.valid {
            return Err(invalid("Resident update did not complete"));
        }
        self.valid = false;
        let old_words = self.layout.words().len();
        let old_rows = self.layout.rows();
        let plan = self.layout.prepare(ticks, quiet).map_err(invalid)?;
        let words = self.layout.words();
        let rows = self.layout.rows();
        let mut cost = Cost {
            update: plan.stats,
            ..Cost::default()
        };
        let graph = &mut self.resident.graph;
        let motor = self.resident.motor.as_mut().unwrap();
        let engine = &self.resident.engine;
        grow(engine, graph, words.len(), old_words, &mut cost)?;
        grow(engine, motor, rows * 7, old_rows * 7, &mut cost)?;
        grow(
            engine,
            &mut self.weights,
            rows * 180,
            old_rows * 180,
            &mut cost,
        )?;
        grow(
            engine,
            &mut self.commands,
            plan.commands().len(),
            0,
            &mut cost,
        )?;
        cost.allocated = 4 * (graph.count + motor.count + self.weights.count + self.commands.count);
        for range in plan.edits() {
            graph.as_mut_slice()[range.clone()].copy_from_slice(&words[range.clone()]);
        }
        cost.written += 4 * (plan.stats.topology_words + plan.stats.command_words);
        if plan.stats.touched != 0 {
            self.commands.write(plan.commands());
        }
        Ok(cost)
    }

    fn encode(&self, enc: &ComputeCommandEncoderRef, touched: usize) {
        let motor = self.resident.motor.as_ref().unwrap();
        enc.set_compute_pipeline_state(&self.teach);
        enc.set_buffer(0, Some(&self.commands.buffer), 0);
        enc.set_buffer(1, Some(&self.weights.buffer), 0);
        enc.set_buffer(2, Some(&motor.buffer), 0);
        enc.dispatch_thread_groups(MTLSize::new(touched as u64, 1, 1), MTLSize::new(32, 1, 1));
        enc.end_encoding();
    }

    fn complete(&mut self, cost: Cost) {
        self.last = cost;
        self.valid = true;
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
    fn exact_device_updates_survive_growth_repeats_and_cancelled_answers() {
        let mut gpu = Live::new().unwrap();
        let mut cpu = Cpu::default();
        let code = |v: u8| Frame::new(std::array::from_fn(|i| v + i as u8)).unwrap();
        let [a, b, c] = [0, 25, 50].map(code);
        let mut x = [SILENT; 27];
        x[0] = Volley::from(a).bits();
        let mut lesson = |t: &[Option<Frame>]| {
            let cost = gpu.observe(t, true).unwrap();
            let update = cpu.teach(t, true).unwrap();
            assert_eq!(cost.update.touched, update.touched);
            let (weights, motor) = gpu.audit().unwrap();
            assert_eq!(weights, cpu.weights().as_flattened());
            assert_eq!(motor, cpu.motor().as_flattened());
            let mut y = [SILENT; 27];
            let work = cpu.run(&x, &mut y).unwrap();
            let response = gpu.batch(1, 27).unwrap().run(&x).unwrap();
            assert_eq!(response, (y.to_vec(), vec![work]));
            (cost, y[1])
        };
        lesson(&[Some(a), None]);
        for (target, winner) in [
            (b, None),
            (b, Some(b)),
            (c, None),
            (c, None),
            (c, None),
            (c, Some(c)),
        ] {
            let (_, y) = lesson(&[Some(a), Some(target)]);
            assert_eq!(y, winner.map_or(SILENT, |f| Volley::from(f).bits()));
        }
        let (cost, _) = lesson(&[Some(a), Some(c)]);
        assert_eq!((cost.update.topology_words, cost.relocated), (0, 0));
        for i in 0..48 {
            let b = code(3 * i);
            lesson(&[
                Some(a),
                None,
                Some(b),
                Some(a),
                None,
                Some(b),
                Some(b),
                None,
            ]);
        }
    }
}
