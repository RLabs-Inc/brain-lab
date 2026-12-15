//! Fixed spiking network shared by the context and binding experiments.
//! Each presentation starts from rest. Only the caller's readout can learn.
use brain_gpu::{ContinuousBrain, FlatSynapseConfig, GpuDevice, KernelRegistry, ZoneConfig};

pub const INPUT: usize = 180;
pub const MIDDLE: usize = 540;
const OUTPUT: usize = 180;

pub struct Reservoir {
    device: GpuDevice,
    kernels: KernelRegistry,
    brain: ContinuousBrain,
}

impl Reservoir {
    pub fn new(wiring: u32, input_weight: f32) -> brain_core::Result<Self> {
        let mut device = GpuDevice::new_quiet()?;
        let kernels = KernelRegistry::new(&mut device)?;
        let (d, k) = (&device, &kernels);
        let brain = ContinuousBrain::new(
            d,
            k,
            &ZoneConfig::new(INPUT, MIDDLE, OUTPUT),
            &FlatSynapseConfig {
                connections_per_neuron: 600,
                capacity_multiplier: 1.0,
                ..Default::default()
            },
            Default::default(),
            Default::default(),
            wiring,
            None,
        )?;
        brain.set_input_weight(d, k, input_weight)?;

        Ok(Self {
            device,
            kernels,
            brain,
        })
    }

    pub fn keep_sensory_only(&mut self) {
        let brain = &mut self.brain;
        // No downstream spike can influence another neuron. Keep the
        // sensory projection plus the intrinsic dynamics of every neuron.
        let pre = brain.pre_indices.as_slice();
        let post = brain.post_indices.as_slice();
        for (i, active) in brain.active.as_mut_slice().iter_mut().enumerate() {
            if pre[i] >= INPUT as u32 || post[i] < INPUT as u32 {
                *active = 0;
            }
        }
        brain.invalidate_sparse();
    }

    pub fn present(&mut self, patterns: &[Vec<u32>], ticks: u32) -> brain_core::Result<()> {
        self.observe_tokens(patterns, ticks, |_, _| {})
    }

    /// Start from rest once and observe input and middle activity at each
    /// word boundary. The caller decides which observations to retain.
    pub fn observe_tokens(
        &mut self,
        patterns: &[Vec<u32>],
        ticks: u32,
        mut observe: impl FnMut(&[f32], &[f32]),
    ) -> brain_core::Result<()> {
        // Drain Metal's temporary objects between prompts in long sessions.
        objc::rc::autoreleasepool(|| self.simulate(patterns, ticks, &mut observe))
    }

    fn simulate(
        &mut self,
        patterns: &[Vec<u32>],
        ticks: u32,
        observe: &mut impl FnMut(&[f32], &[f32]),
    ) -> brain_core::Result<()> {
        let (b, d, k) = (&mut self.brain, &self.device, &self.kernels);
        b.ensure_sparse_valid(d, k)?;
        b.reset_dynamics(d, k)?;
        for pattern in patterns {
            for t in 0..ticks {
                b.reset_currents(d, k)?;
                if t == 0 {
                    b.inject_input(pattern, 250.0);
                }
                b.transmit_dispatch(d, k, true)?;
                b.tick_neurons(d, k)?;
                b.update_traces(d, k, b.stdp.trace_decay)?;
                b.tick += 1;
            }
            let traces = b.trace.as_slice();
            observe(&traces[b.input_zone.clone()], &traces[b.network_zone.clone()]);
        }
        Ok(())
    }

    pub fn middle(&self) -> &[f32] {
        &self.brain.trace.as_slice()[self.brain.network_zone.clone()]
    }

    pub(crate) fn weights_for_audit(&self) -> &[f32] {
        self.brain.weights.as_slice()
    }

    #[cfg(test)]
    pub fn disconnect_inputs_for_test(&self) -> brain_core::Result<()> {
        self.brain.set_input_weight(&self.device, &self.kernels, 0.0)
    }

    pub fn input(&self) -> &[f32] {
        &self.brain.trace.as_slice()[self.brain.input_zone.clone()]
    }
}
