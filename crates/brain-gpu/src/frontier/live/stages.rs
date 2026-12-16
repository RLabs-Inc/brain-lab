//! Optional profiling only. Each of the two passes gets a distinct pair
//! of timestamp slots. No clock or source data goes into the shaders.
use super::{invalid, Result};
use metal::{
    CommandBufferRef, ComputeCommandEncoderRef, ComputePassDescriptor, CounterSampleBuffer,
    CounterSampleBufferDescriptor, DeviceRef, MTLCounterSamplingPoint, MTLStorageMode, NSRange,
};
use std::time::Duration;

pub struct Meter(CounterSampleBuffer);

#[derive(Debug, Clone, Copy)]
pub struct Spans {
    pub teach: Duration,
    pub query: Duration,
}

#[derive(Clone, Copy)]
pub struct Clock {
    cpu: u64,
    gpu: u64,
}

impl Clock {
    pub fn sample(device: &DeviceRef) -> Self {
        let (mut cpu, mut gpu) = (0, 0);
        device.sample_timestamps(&mut cpu, &mut gpu);
        Self { cpu, gpu }
    }
}

fn convert(first: Clock, last: Clock, raw: &[u64]) -> Option<Spans> {
    let &[a, b, c, d] = raw else { return None };
    let cpu = last.cpu.checked_sub(first.cpu)?;
    let gpu = last.gpu.checked_sub(first.gpu)?;
    if cpu == 0
        || gpu == 0
        || a == 0
        || a < first.gpu
        || d > last.gpu
        || raw.contains(&u64::MAX)
        || !(a < b && b <= c && c < d)
    {
        return None;
    }
    let scaled = |ticks: u64| {
        let ns = (u128::from(ticks) * u128::from(cpu) + u128::from(gpu) / 2) / u128::from(gpu);
        Duration::from_nanos(ns as u64)
    };
    Some(Spans {
        teach: scaled(b - a),
        query: scaled(d - c),
    })
}

impl Meter {
    pub fn new(device: &DeviceRef) -> Result<Self> {
        if !device.supports_counter_sampling(MTLCounterSamplingPoint::AtStageBoundary) {
            return Err(invalid("No Metal stage-boundary sampling on this device"));
        }
        let timestamp = device
            .counter_sets()
            .into_iter()
            .find(|s| s.name() == "timestamp")
            .ok_or_else(|| invalid("No Metal timestamp counter set"))?;
        let desc = CounterSampleBufferDescriptor::new();
        desc.set_storage_mode(MTLStorageMode::Shared);
        desc.set_counter_set(&timestamp);
        desc.set_sample_count(4);
        device
            .new_counter_sample_buffer_with_descriptor(&desc)
            .map(Self)
            .map_err(|e| invalid(&e))
    }

    pub fn encoder<'a>(
        &self,
        cmd: &'a CommandBufferRef,
        start: u64,
    ) -> Result<&'a ComputeCommandEncoderRef> {
        let pass = ComputePassDescriptor::new();
        let slot = pass
            .sample_buffer_attachments()
            .object_at(0)
            .ok_or_else(|| invalid("No Metal sample attachment"))?;
        slot.set_sample_buffer(&self.0);
        slot.set_start_of_encoder_sample_index(start);
        slot.set_end_of_encoder_sample_index(start + 1);
        Ok(cmd.compute_command_encoder_with_descriptor(pass))
    }

    pub fn read(&self, first: Clock, last: Clock) -> Option<Spans> {
        let raw = self.0.resolve_counter_range(NSRange::new(0, 4));
        convert(first, last, &raw)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn conversion_rejects_stale_samples_and_scales_tick_units() {
        let first = Clock { cpu: 400, gpu: 40 };
        let last = Clock { cpu: 800, gpu: 240 };
        let spans = convert(first, last, &[50, 70, 100, 200]).unwrap();
        assert_eq!(spans.teach.as_nanos(), 40);
        assert_eq!(spans.query.as_nanos(), 200);
        for bad in [
            [39, 70, 100, 200],
            [50, 70, 60, 200],
            [0, 0, 0, 0],
            [50, 70, 100, u64::MAX],
            [50, 70, 100, 241],
        ] {
            assert!(convert(first, last, &bad).is_none());
        }
        assert!(convert(first, first, &[40, 50, 60, 70]).is_none());
    }
}
