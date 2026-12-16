//! Immutable binary coincidence graph. A tick carries packets referencing
//! outgoing contacts. Only active packets and their contacts need processing.
//! No per-query array indexed by the number of learned detectors.
pub mod history;
pub mod live;
use std::collections::BTreeMap;

pub type Signal = [u32; 6];
pub const CHANNELS: usize = 192;
pub const DELAYS: usize = 24;
pub const CAP: usize = 64;
pub const SILENT: Signal = [0; 6];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Input {
    pub signal: Signal,
    pub delay: u32,
}

#[derive(Clone, Copy)]
pub struct Cell {
    pub source: Input,
    pub partner: Option<Input>,
    pub strength: u32,
    pub output: Signal,
}

/// Index by one compulsory contact. Lower activity wins, then lower channel.
fn anchor(mask: Signal, activity: &[u32; CHANNELS]) -> usize {
    channels(mask).min_by_key(|&ch| activity[ch]).unwrap()
}

pub fn channels(mask: Signal) -> impl Iterator<Item = usize> {
    mask.into_iter().enumerate().flat_map(|(i, mut bits)| {
        std::iter::from_fn(move || {
            if bits == 0 {
                return None;
            }
            let j = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            Some(i * 32 + j)
        })
    })
}

pub struct Graph(Vec<u32>);

// Flat u32 addresses shared with Metal. Directory entries [first,count]
// point to 8-word assemblies [mask x6,first,count], then 3-word packets
// [delay,first,count], then 8-word edges [partner or 0,strength,mask x6].
// Zero cannot be a packet address.
impl Graph {
    pub fn compile(cells: &[Cell], activity: &[u32; CHANNELS]) -> Result<Self, &'static str> {
        let mut sources = BTreeMap::<Signal, BTreeMap<u32, Vec<&Cell>>>::new();
        for cell in cells {
            for tap in [Some(cell.source), cell.partner].into_iter().flatten() {
                if tap.signal == SILENT || !(1..=DELAYS as u32).contains(&tap.delay) {
                    return Err("Empty input or delay outside the timing wheel");
                }
                sources
                    .entry(tap.signal)
                    .or_default()
                    .entry(tap.delay)
                    .or_default();
            }
            if cell.partner == Some(cell.source) || cell.strength == 0 || cell.output == SILENT {
                return Err("Duplicate contact or empty projection");
            }
            sources
                .get_mut(&cell.source.signal)
                .unwrap()
                .get_mut(&cell.source.delay)
                .unwrap()
                .push(cell);
        }
        let mut order: Vec<_> = sources.into_iter().collect();
        order.sort_by_cached_key(|(mask, _)| anchor(*mask, activity));
        let mut packet = 2 * CHANNELS + 8 * order.len();
        let mut edge = packet + 3 * order.iter().map(|(_, delays)| delays.len()).sum::<usize>();
        let words = edge + 8 * cells.len();
        if words > u32::MAX as usize {
            return Err("Graph too large for 32-bit addresses");
        }
        let mut data = vec![0u32; words];
        let mut ids = BTreeMap::new();
        for (i, (mask, delays)) in order.iter().enumerate() {
            let index = 2 * anchor(*mask, activity);
            let a = 2 * CHANNELS + 8 * i;
            if data[index + 1] == 0 {
                data[index] = a as u32;
            }
            data[index + 1] += 1;
            data[a..a + 6].copy_from_slice(mask);
            data[a + 6] = packet as u32;
            data[a + 7] = delays.len() as u32;
            for &delay in delays.keys() {
                ids.insert(
                    Input {
                        signal: *mask,
                        delay,
                    },
                    packet as u32,
                );
                packet += 3;
            }
        }
        for (mask, delays) in order {
            for (delay, edges) in delays {
                let p = ids[&Input {
                    signal: mask,
                    delay,
                }] as usize;
                data[p] = delay;
                data[p + 1] = edge as u32;
                data[p + 2] = edges.len() as u32;
                for c in edges {
                    data[edge] = c.partner.map_or(0, |b| ids[&b]);
                    data[edge + 1] = c.strength;
                    data[edge + 2..edge + 8].copy_from_slice(&c.output);
                    edge += 8;
                }
            }
        }
        debug_assert_eq!(edge, words);
        Ok(Self(data))
    }

    pub fn words(&self) -> &[u32] {
        &self.0
    }

    /// Nonzero sensory masks clamp their tick. Every other tick runs freely.
    pub fn run(&self, inputs: &[Signal], output: &mut [Signal]) -> Result<Work, &'static str> {
        self.execute(inputs, output, None)
    }

    fn execute(
        &self,
        inputs: &[Signal],
        output: &mut [Signal],
        rows: Option<&[[u32; 7]]>,
    ) -> Result<Work, &'static str> {
        let stride = if rows.is_some() { 2 } else { 8 };
        if inputs.len() != output.len() {
            return Err("Trace lengths must match");
        }
        let mut work = Work::default();
        let mut wheel = [[0u32; CAP]; DELAYS];
        let mut sizes = [0usize; DELAYS];
        let g = &self.0;
        for (tick, (&stimulus, motor)) in inputs.iter().zip(output).enumerate() {
            let now = tick % DELAYS;
            let due = &wheel[now][..sizes[now]];
            let mut best = 0;
            *motor = SILENT;
            if stimulus == SILENT {
                for &addr in due {
                    let p = addr as usize;
                    work.visits += u64::from(g[p + 2]);
                    let first = g[p + 1] as usize;
                    for e in (first..first + stride * g[p + 2] as usize).step_by(stride) {
                        let partner = g[e];
                        if partner != 0 && !due.contains(&partner) {
                            continue;
                        }
                        let projection = match rows {
                            None => &g[e + 1..e + 8],
                            Some(table) => &table[g[e + 1] as usize][..],
                        };
                        let strength = projection[0];
                        if strength < best {
                            continue;
                        }
                        if strength > best {
                            best = strength;
                            *motor = SILENT;
                        }
                        for (bits, add) in motor.iter_mut().zip(&projection[1..]) {
                            *bits |= add;
                        }
                    }
                }
            }
            sizes[now] = 0;
            let spikes = if stimulus == SILENT { *motor } else { stimulus };
            for ch in channels(spikes) {
                let start = g[ch * 2] as usize;
                let count = g[ch * 2 + 1] as usize;
                work.candidates += count as u64;
                for a in (start..start + 8 * count).step_by(8) {
                    if !spikes.iter().zip(&g[a..a + 6]).all(|(v, m)| v & m == *m) {
                        continue;
                    }
                    let first = g[a + 6] as usize;
                    for p in (first..first + 3 * g[a + 7] as usize).step_by(3) {
                        if g[p] == 0 {
                            continue;
                        }
                        let slot = (now + g[p] as usize) % DELAYS;
                        if sizes[slot] == CAP {
                            return Err("Arrival queue full");
                        }
                        wheel[slot][sizes[slot]] = p as u32;
                        sizes[slot] += 1;
                        work.packets += 1;
                    }
                }
            }
        }
        Ok(work)
    }
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct Work {
    pub candidates: u64,
    pub packets: u64,
    pub visits: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bit(v: u32) -> Signal {
        [v, 0, 0, 0, 0, 0]
    }
    fn tap(v: u32, delay: u32) -> Input {
        Input {
            signal: bit(v),
            delay,
        }
    }
    fn cell(v: u32, delay: u32, out: u32) -> Cell {
        Cell {
            source: tap(v, delay),
            partner: None,
            strength: 1,
            output: bit(out),
        }
    }

    #[test]
    fn coincident_winners_merge_before_reentry_and_weaker_projections_lose() {
        let mut cells = [
            cell(1, 2, 4),
            cell(2, 1, 8),
            cell(1, 2, 16),
            cell(12, 1, 32),
        ];
        cells[0].strength = 2;
        cells[1].strength = 2;
        for scores in [
            [0; CHANNELS],
            std::array::from_fn(|i| (CHANNELS - i) as u32),
        ] {
            let g = Graph::compile(&cells, &scores).unwrap();
            let mut out = [SILENT; 4];
            let w = g.run(&[bit(1), bit(2), SILENT, SILENT], &mut out).unwrap();
            assert_eq!(out, [SILENT, SILENT, bit(12), bit(32)]);
            assert_eq!(w.visits, 4);
        }
    }

    #[test]
    fn both_arrivals_must_have_the_same_due_tick_even_at_wraparound() {
        let mut pair = cell(2, 1, 4);
        pair.partner = Some(tap(1, DELAYS as u32));
        let g = Graph::compile(&[pair], &[0; CHANNELS]).unwrap();
        for pos in [DELAYS - 2, DELAYS - 1] {
            let mut input = [SILENT; DELAYS + 2];
            input[0] = bit(1);
            input[pos] = bit(2);
            let mut out = [SILENT; DELAYS + 2];
            g.run(&input, &mut out).unwrap();
            let mut expected = [SILENT; DELAYS + 2];
            if pos == DELAYS - 1 {
                expected[DELAYS] = bit(4);
            }
            assert_eq!(out, expected);
        }
    }

    #[test]
    fn invalid_graphs_and_overflow_fail_explicitly() {
        for invalid in [cell(0, 1, 1), cell(1, 0, 1), cell(1, 25, 1), cell(1, 1, 0)] {
            assert!(Graph::compile(&[invalid], &[0; CHANNELS]).is_err());
        }
        let cells: Vec<_> = (1..=CAP as u32 + 1).map(|v| cell(v, 1, 2)).collect();
        let graph = Graph::compile(&cells, &[0; CHANNELS]).unwrap();
        assert_eq!(
            graph.run(&[bit(127)], &mut [SILENT]),
            Err("Arrival queue full")
        );
        assert!(graph.run(&[bit(127)], &mut []).is_err());
    }
}
