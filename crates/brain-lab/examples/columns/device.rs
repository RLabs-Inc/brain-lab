use super::Result;
use brain_core::columns::{Batch, Cell, Network, Output, Spec};
use brain_gpu::columns::{Kernels, Resident, Schedule};

pub struct Fleet<'a> {
    pub allocation_ns: Vec<u128>,
    pub models: Vec<Resident<'a>>,
}

impl<'a> Fleet<'a> {
    pub fn new(kernels: &'a Kernels, spec: Spec) -> Result<Self> {
        let bytes = (spec.cells() * size_of::<Cell>() * Schedule::ALL.len()) as u64;
        if bytes > kernels.recommended_bytes() {
            return Err(
                "Four simultaneous replicas exceed recommended Metal working set. Reduce --cells."
                    .into(),
            );
        }
        let mut models = vec![];
        let mut allocation_ns = vec![];
        for _ in Schedule::ALL {
            let start = std::time::Instant::now();
            models.push(kernels.allocate(spec)?);
            allocation_ns.push(start.elapsed().as_nanos());
        }
        Ok(Self {
            models,
            allocation_ns,
        })
    }

    pub fn check(&mut self, batch: Batch<'_>, expected: &Output, trace: bool) -> Result<()> {
        for (schedule, model) in Schedule::ALL.into_iter().zip(&mut self.models) {
            let (actual, _) = model.run(schedule, batch, trace)?;
            let threads = schedule.threads();
            if actual.predictions != expected.predictions {
                let row = actual
                    .predictions
                    .iter()
                    .zip(&expected.predictions)
                    .position(|(a, b)| a != b);
                return Err(format!("{threads} threads, prediction mismatch at {row:?}").into());
            }
            let spikes = if trace { &expected.trace[..] } else { &[] };
            if actual.trace != spikes {
                let tick = actual.trace.iter().zip(spikes).position(|(a, b)| a != b);
                return Err(format!("{threads} threads, spike mismatch at {tick:?}").into());
            }
        }
        Ok(())
    }

    pub fn audit(&self, reference: &Network) -> Result<()> {
        for (schedule, model) in Schedule::ALL.into_iter().zip(&self.models) {
            if model.cells() != reference.cells() {
                let i = model
                    .cells()
                    .iter()
                    .zip(reference.cells())
                    .position(|(a, b)| a != b)
                    .ok_or("Unequal population lengths")?;
                return Err(format!(
                    "{} threads changed cell {i}: {:?} vs {:?}",
                    schedule.threads(),
                    model.cells()[i],
                    reference.cells()[i]
                )
                .into());
            }
        }
        Ok(())
    }
}
