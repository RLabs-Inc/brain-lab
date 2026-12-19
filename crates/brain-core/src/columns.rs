//! One recurrent competition per column. Only spike IDs cross column
//! boundaries. Neither the lesson generator nor the evaluator lives here.

pub const COLUMNS: usize = 32;
pub const BRANCHES: u32 = 8;
pub const SILENCE: u32 = 256;
pub const MAX_ROWS: usize = 512;
pub const MAX_LEN: usize = 32;
pub type Spikes = [u32; COLUMNS];
/// Incoming source and packed state. Bits 0..7 are the motor byte, 8..9
/// its strength, 10..11 the input strength, 12..13 diagnostic flags.
pub type Cell = [u32; 2];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wiring {
    Fixed,
    Plastic,
}

#[derive(Clone, Copy, Debug)]
pub struct Spec {
    width: u32,
    pub seed: u32,
    pub wiring: Wiring,
}

impl Spec {
    pub fn new(cells: usize, seed: u32, wiring: Wiring) -> Result<Self, &'static str> {
        if !cells.is_power_of_two() || !(4096..=1 << 28).contains(&cells) {
            return Err("Population must be a power of two from 4096 through 268435456");
        }
        Ok(Self {
            width: (cells / COLUMNS) as u32,
            seed,
            wiring,
        })
    }
    pub fn width(self) -> u32 {
        self.width
    }
    pub fn cells(self) -> usize {
        self.width as usize * COLUMNS
    }
}

/// All rows have equal length. A batch with feedback is an ordered
/// training stream. A batch without feedback is a set of frozen reads.
#[derive(Clone, Copy)]
pub struct Batch<'a> {
    bytes: &'a [u8],
    len: usize,
    labels: Option<&'a [u8]>,
}

impl<'a> Batch<'a> {
    pub fn new(
        bytes: &'a [u8],
        len: usize,
        labels: Option<&'a [u8]>,
    ) -> Result<Self, &'static str> {
        if !(1..=MAX_LEN).contains(&len)
            || bytes.is_empty()
            || !bytes.len().is_multiple_of(len)
            || bytes.len() / len > MAX_ROWS
            || labels.is_some_and(|ys| ys.len() != bytes.len() / len)
        {
            return Err(
                "Expected 1..512 complete rows of 1..32 bytes and one target per teaching row",
            );
        }
        Ok(Self { bytes, len, labels })
    }
    pub fn bytes(self) -> &'a [u8] {
        self.bytes
    }
    pub fn row_len(self) -> usize {
        self.len
    }
    pub fn rows(self) -> usize {
        self.bytes.len() / self.len
    }
    pub fn labels(self) -> Option<&'a [u8]> {
        self.labels
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct Output {
    pub predictions: Vec<u32>,
    pub trace: Vec<Spikes>,
}

fn mix(mut x: u32) -> u32 {
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb352d);
    x = (x ^ (x >> 15)).wrapping_mul(0x846ca68b);
    x ^ (x >> 16)
}

fn adapt(previous: u32, strength: u32, observed: u32) -> (u32, u32) {
    if strength == 0 || previous == observed {
        (observed, (strength + 1).min(3))
    } else if strength == 1 {
        (0, 0)
    } else {
        (previous, strength - 1)
    }
}

fn vote(ports: impl Iterator<Item = u32>) -> u32 {
    let mut counts = [0u8; 256];
    let (mut high, mut winner) = (1, SILENCE);
    for port in ports {
        let n = &mut counts[port as usize];
        *n += 1;
        if *n > high {
            high = *n;
            winner = port;
        } else if *n == high {
            winner = SILENCE;
        }
    }
    winner
}

pub struct Network {
    spec: Spec,
    salts: Spikes,
    cells: Vec<Cell>,
}

impl Network {
    pub fn new(spec: Spec) -> Self {
        Self {
            spec,
            salts: std::array::from_fn(|i| mix(spec.seed ^ (i as u32).wrapping_mul(0x9e3779b9))),
            cells: vec![[0; 2]; spec.cells()],
        }
    }

    /// Clear all learned contacts and diagnostic flags, retaining the wiring.
    pub fn reset(&mut self) {
        self.cells.fill([0; 2]);
    }

    pub fn cells(&self) -> &[Cell] {
        &self.cells
    }

    fn address(&self, col: usize, local: u32) -> usize {
        col * self.spec.width as usize + local as usize
    }

    fn step(&self, prior: &Spikes, byte: u8) -> Spikes {
        let width = self.spec.width;
        let signal = u32::from(byte).wrapping_mul(0x85ebca6b);
        std::array::from_fn(|i| {
            let previous = prior[i];
            let neighbor = prior[(i + COLUMNS - 1) % COLUMNS];
            let sensory = if neighbor == width {
                signal
            } else {
                signal ^ mix(neighbor ^ 0xbb67ae85)
            };
            let salt = self.salts[i];
            let first = mix(previous ^ salt);
            let stride = mix(first ^ 0x243f6a88) | 1;
            let mut best = 95;
            let mut active = width;
            for branch in 0..BRANCHES {
                let id = first.wrapping_add(branch.wrapping_mul(stride)) & (width - 1);
                let mut drive = (mix(id ^ salt ^ sensory) >> 24) as i32;
                if self.spec.wiring == Wiring::Plastic {
                    let [source, state] = self.cells[self.address(i, id)];
                    if source != previous {
                        drive -= 32 * ((state >> 10) & 3) as i32;
                    }
                }
                if drive > best {
                    best = drive;
                    active = id;
                }
            }
            active
        })
    }

    fn read(&self, active: &Spikes) -> u32 {
        vote(active.iter().enumerate().filter_map(|(col, &id)| {
            if id == self.spec.width {
                return None;
            }
            let state = self.cells[self.address(col, id)][1];
            (state & (3 << 8) != 0).then_some(state & 255)
        }))
    }

    /// Frozen requests are independent and may be distributed to workers.
    pub fn predict(&self, bytes: &[u8], mut record: impl FnMut(Spikes)) -> u32 {
        let mut active = [self.spec.width; COLUMNS];
        for &x in bytes {
            active = self.step(&active, x);
            record(active);
        }
        self.read(&active)
    }

    fn lesson(&mut self, bytes: &[u8], mut record: impl FnMut(Spikes)) -> Spikes {
        let mut prior = [self.spec.width; COLUMNS];
        for &x in bytes {
            let active = self.step(&prior, x);
            for (col, &id) in active.iter().enumerate() {
                if id == self.spec.width {
                    continue;
                }
                let index = self.address(col, id);
                let [source, state] = &mut self.cells[index];
                *state |= 1 << 12;
                if self.spec.wiring == Wiring::Plastic {
                    let (next, s) = adapt(*source, (*state >> 10) & 3, prior[col]);
                    *source = next;
                    *state = (*state & !(3 << 10)) | (s << 10);
                }
            }
            record(active);
            prior = active;
        }
        prior
    }

    fn feedback(&mut self, active: &Spikes, y: u8) {
        for (col, &id) in active.iter().enumerate() {
            if id == self.spec.width {
                continue;
            }
            let index = self.address(col, id);
            let state = &mut self.cells[index][1];
            let (port, s) = adapt(*state & 255, (*state >> 8) & 3, y.into());
            *state = (*state & !1023) | (1 << 13) | (s << 8) | port;
        }
    }

    pub fn run(&mut self, batch: Batch<'_>, trace_spikes: bool) -> Output {
        let mut predictions = Vec::with_capacity(batch.rows());
        let mut trace = Vec::with_capacity(if trace_spikes { batch.bytes.len() } else { 0 });
        let mut record = |step| {
            if trace_spikes {
                trace.push(step)
            }
        };
        for (i, row) in batch.bytes.chunks_exact(batch.len).enumerate() {
            if let Some(labels) = batch.labels {
                let active = self.lesson(row, &mut record);
                predictions.push(self.read(&active));
                self.feedback(&active, labels[i]);
            } else {
                predictions.push(self.predict(row, &mut record));
            }
        }
        Output { predictions, trace }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dimensions_and_batches_reject_invalid_inputs() {
        for n in [0, 2048, 4097, 1 << 29] {
            assert!(Spec::new(n, 1, Wiring::Fixed).is_err());
        }
        assert!(Batch::new(&[], 1, None).is_err());
        assert!(Batch::new(&[0], 0, None).is_err());
        assert!(Batch::new(&[0; 33], 33, None).is_err());
        assert!(Batch::new(&[0; 5], 2, None).is_err());
        assert!(Batch::new(&[0; 513], 1, None).is_err());
        assert!(Batch::new(&[0; 4], 2, Some(&[1])).is_err());
    }

    #[test]
    fn abstain_on_tied_or_single_votes_and_allow_zero() {
        assert_eq!(vote([0].into_iter()), SILENCE);
        assert_eq!(vote([0, 0, 255, 255].into_iter()), SILENCE);
        assert_eq!(vote([0, 255, 255, 0, 0].into_iter()), 0);
        assert_eq!(adapt(255, 3, 0), (255, 2));
        assert_eq!(adapt(255, 1, 0), (0, 0));
    }

    #[test]
    fn predictions_precede_updates_and_probes_are_frozen() {
        for wiring in [Wiring::Plastic, Wiring::Fixed] {
            let mut net = Network::new(Spec::new(4096, 42, wiring).unwrap());
            let first = net.run(Batch::new(&[7; 3], 1, Some(&[0, 255, 255])).unwrap(), true);
            assert_eq!(first.predictions, [SILENCE, 0, SILENCE]);
            assert_eq!(first.trace.len(), 3);
            let snapshot = net.cells.clone();
            assert_eq!(
                net.run(Batch::new(&[7], 1, None).unwrap(), false)
                    .predictions,
                [255]
            );
            assert_eq!(snapshot, net.cells);
            net.reset();
            assert!(net.cells().iter().all(|c| *c == [0; 2]));
        }
    }
}
