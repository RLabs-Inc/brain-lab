//! Online topology for delayed coincidences. Each detector has a permanent
//! row number independent of movement of the source's outgoing list.
//! The host only allocates addresses and groups observations. A separate
//! executor owns the signed weights and the current projection for each row.
use super::{anchor, channels, Graph, Signal, Work, CHANNELS, DELAYS, SILENT};
use crate::sequence::{delay::wave::Volley, Frame, ACTIVE, CHANNELS as WIDTH};
use std::{collections::BTreeMap, ops::Range};

type Result<T> = std::result::Result<T, &'static str>;

#[derive(Clone, Copy, Debug, Default)]
pub struct Update {
    pub new_rows: usize,
    pub touched: usize,
    pub observations: usize,
    pub topology_words: usize,
    pub command_words: usize,
}

/// Training records only. IDs are unique per command and the observations
/// inside a command are ordered. Do not give this buffer to inference.
#[derive(Default)]
pub struct Plan {
    edits: Vec<Range<usize>>,
    commands: Vec<u32>,
    pub stats: Update,
}

impl Plan {
    pub fn edits(&self) -> &[Range<usize>] {
        &self.edits
    }
    pub fn commands(&self) -> &[u32] {
        &self.commands
    }

    fn group(&mut self, mut events: Vec<(u32, i32, Signal)>) {
        // Stable ordering preserves saturation and repeated evidence.
        events.sort_by_key(|e| e.0);
        self.stats.observations = events.len();
        self.stats.touched = events.chunk_by(|x, y| x.0 == y.0).count();
        self.commands.resize(4 * self.stats.touched, 0);
        for (i, group) in events.chunk_by(|x, y| x.0 == y.0).enumerate() {
            let (id, init, _) = group[0];
            let offset = self.commands.len() as u32;
            self.commands[i * 4..i * 4 + 4].copy_from_slice(&[
                id,
                init as u32,
                offset,
                group.len() as u32,
            ]);
            for e in group {
                self.commands.extend_from_slice(&e.2);
            }
        }
        self.stats.command_words = self.commands.len();
        self.edits.sort_unstable_by_key(|r| r.start);
        let mut merged = Vec::<Range<usize>>::new();
        for r in self.edits.drain(..) {
            if let Some(prev) = merged.last_mut() {
                if r.start <= prev.end {
                    prev.end = prev.end.max(r.end);
                    continue;
                }
            }
            merged.push(r);
        }
        self.stats.topology_words = merged.iter().map(|r| r.len()).sum();
        self.edits = merged;
    }
}

enum Slot {
    Quiet(i32),
    Row(u32),
}

pub struct Layout {
    graph: Graph,
    sources: BTreeMap<Signal, usize>,
    keys: BTreeMap<(usize, usize), Slot>,
    activity: [u32; CHANNELS],
    rows: usize,
    valid: bool,
}

impl Default for Layout {
    fn default() -> Self {
        Self {
            graph: Graph(vec![0; CHANNELS * 2]),
            sources: BTreeMap::new(),
            keys: BTreeMap::new(),
            activity: [0; CHANNELS],
            rows: 0,
            valid: true,
        }
    }
}

impl Layout {
    pub fn words(&self) -> &[u32] {
        self.graph.words()
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn quiet_only(&self) -> usize {
        self.keys.len() - self.rows
    }
    pub fn valid(&self) -> bool {
        self.valid
    }

    fn allocate(&mut self, len: usize) -> Result<usize> {
        let start = self.graph.0.len();
        let end = start
            .checked_add(len)
            .filter(|&n| n <= u32::MAX as usize)
            .ok_or("Topology exceeds 32-bit address range")?;
        self.graph.0.resize(end, 0);
        Ok(start)
    }

    // Both assembly directories and packet fan-outs use [start,count].
    // Only moving a full list copies its previous contents. Old ranges are
    // unreachable but charged to the allocated footprint.
    fn append(&mut self, head: usize, record: &[u32], plan: &mut Plan) -> Result<()> {
        let n = self.graph.0[head + 1] as usize;
        let width = record.len();
        let mut start = self.graph.0[head] as usize;
        if n == 0 || n.is_power_of_two() {
            let next = self.allocate(width * (2 * n).max(1))?;
            self.graph.0.copy_within(start..start + n * width, next);
            start = next;
            self.graph.0[head] = start as u32;
            if n > 0 {
                plan.edits.push(next..next + n * width);
            }
        }
        self.graph.0[head + 1] += 1;
        plan.edits.push(head..head + 2);
        let pos = start + n * width;
        self.graph.0[pos..pos + width].copy_from_slice(record);
        plan.edits.push(pos..pos + width);
        Ok(())
    }

    fn source(&mut self, signal: Signal, plan: &mut Plan) -> Result<usize> {
        for c in channels(signal) {
            self.activity[c] = self.activity[c].saturating_add(1);
        }
        if let Some(&address) = self.sources.get(&signal) {
            return Ok(address);
        }
        let ch = anchor(signal, &self.activity);
        let base = self.allocate(3 * DELAYS)?;
        plan.edits.push(base..base + 3 * DELAYS);
        let mut record = [0; 8];
        record[..6].copy_from_slice(&signal);
        record[6] = base as u32;
        record[7] = DELAYS as u32;
        self.append(ch * 2, &record, plan)?;
        self.sources.insert(signal, base);
        Ok(base)
    }

    /// Errors invalidate the layout. No executor may serve a partial lesson.
    pub fn prepare(&mut self, ticks: &[Option<Frame>], quiet: bool) -> Result<Plan> {
        if !self.valid {
            return Err("Invalid topology after incomplete lesson");
        }
        self.valid = false;
        let mut plan = Plan::default();
        let mut events = Vec::new();
        let mut prior = [None; DELAYS];
        for &next in ticks {
            let target = next.map_or(SILENT, |x| Volley::from(x).bits());
            if next.is_some() || quiet {
                let taps = prior
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &base)| base.map(|b: usize| (b + i * 3, i + 1)));
                for (j, source) in taps.clone().enumerate() {
                    for other in std::iter::once(None).chain(taps.clone().skip(j + 1).map(Some)) {
                        let partner = other.map_or(0, |p| p.0);
                        let key = (source.0, partner);
                        let (id, init) = match self.keys.entry(key).or_insert(Slot::Quiet(0)) {
                            Slot::Quiet(n) if next.is_none() => {
                                *n = n.saturating_sub(1);
                                continue;
                            }
                            Slot::Row(id) => (*id, 1), // Positive sentinel means already allocated.
                            slot @ Slot::Quiet(_) => {
                                let id =
                                    u32::try_from(self.rows).map_err(|_| "Too many weight rows")?;
                                let Slot::Quiet(offset) = std::mem::replace(slot, Slot::Row(id))
                                else {
                                    unreachable!()
                                };
                                self.rows += 1;
                                plan.stats.new_rows += 1;
                                for (addr, d) in [Some(source), other].into_iter().flatten() {
                                    if self.graph.0[addr] == 0 {
                                        self.graph.0[addr] = d as u32;
                                        plan.edits.push(addr..addr + 1);
                                    }
                                }
                                self.append(source.0 + 1, &[partner as u32, id], &mut plan)?;
                                (id, offset)
                            }
                        };
                        if events.len() >= u32::MAX as usize / 10 {
                            return Err("Lesson command buffer too long");
                        }
                        events.push((id, init, target));
                    }
                }
            }
            prior.rotate_right(1);
            prior[0] = if next.is_some() {
                Some(self.source(target, &mut plan)?)
            } else {
                None
            };
        }
        plan.group(events);
        self.valid = true;
        Ok(plan)
    }
}

/// CPU comparison for the GPU plasticity kernel. Only the projection
/// (strength followed by six words) is read by the packet executor.
#[derive(Default)]
pub struct Live {
    layout: Layout,
    weights: Vec<[i32; WIDTH]>,
    motor: Vec<[u32; 7]>,
}

impl Live {
    pub fn layout(&self) -> &Layout {
        &self.layout
    }
    pub fn weights(&self) -> &[[i32; WIDTH]] {
        &self.weights
    }
    pub fn motor(&self) -> &[[u32; 7]] {
        &self.motor
    }
    pub fn teach(&mut self, ticks: &[Option<Frame>], quiet: bool) -> Result<Update> {
        let plan = self.layout.prepare(ticks, quiet)?;
        self.weights.resize(self.layout.rows(), [0; WIDTH]);
        self.motor.resize(self.layout.rows(), [0; 7]);
        let data = plan.commands();
        for header in data[..plan.stats.touched * 4].as_chunks::<4>().0 {
            let id = header[0] as usize;
            let row = &mut self.weights[id];
            if header[1] as i32 <= 0 {
                row.fill(header[1] as i32);
            }
            let start = header[2] as usize;
            for obs in data[start..start + 6 * header[3] as usize]
                .as_chunks::<6>()
                .0
            {
                for (ch, w) in row.iter_mut().enumerate() {
                    let positive = (obs[ch / 32] >> (ch % 32)) & 1 != 0;
                    *w = w.saturating_add(if positive { 1 } else { -1 });
                }
            }
            let mut strength = i32::MAX;
            let mut count = 0;
            let mut output = [0; 7];
            for (ch, &weight) in row.iter().enumerate() {
                if weight > 0 {
                    strength = strength.min(weight);
                    output[1 + ch / 32] |= 1u32 << (ch % 32);
                    count += 1;
                }
            }
            output[0] = strength as u32;
            self.motor[id] = if count == ACTIVE { output } else { [0; 7] };
        }
        Ok(plan.stats)
    }

    pub fn run(&self, input: &[Signal], output: &mut [Signal]) -> Result<Work> {
        if !self.layout.valid() {
            return Err("Cannot query an incomplete lesson");
        }
        self.layout.graph.execute(input, output, Some(&self.motor))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sequence::delay::wave::{Path, Wave};
    fn code(start: u8) -> Frame {
        Frame::new(std::array::from_fn(|i| start + i as u8)).unwrap()
    }

    #[test]
    fn quiet_offsets_and_repeated_votes_cancel_then_restore_a_row() {
        let [a, b, c] = [0, 25, 50].map(code);
        let mut model = Live::default();
        model.teach(&[Some(a), None], true).unwrap();
        assert_eq!(model.layout().quiet_only(), 1);
        let plan = model.teach(&[Some(a), Some(b)], true).unwrap();
        assert_eq!(plan.new_rows, 1);
        assert_eq!(model.motor()[0], [0; 7]);
        for (target, winner) in [(b, Some(b)), (c, None), (c, None), (c, None), (c, Some(c))] {
            let update = model.teach(&[Some(a), Some(target)], true).unwrap();
            assert_eq!(update.new_rows, 0);
            let mut out = [SILENT; 2];
            model
                .run(&[Volley::from(a).bits(), SILENT], &mut out)
                .unwrap();
            assert_eq!(out[1], winner.map_or(SILENT, |f| Volley::from(f).bits()));
        }
        let plan = model.teach(&[Some(a), Some(c)], true).unwrap();
        assert_eq!(plan.topology_words, 0);
        assert_eq!(plan.touched, 1);
    }

    #[test]
    fn growth_and_repeated_observations_match_reference() {
        let mut live = Live::default();
        let mut oracle = Wave::default();
        let a = code(0);
        for i in 1..=48 {
            let b = code(i * 3);
            let lesson = [
                Some(a),
                None,
                Some(b),
                Some(a),
                None,
                Some(b),
                Some(b),
                None,
            ];
            let update = live.teach(&lesson, true).unwrap();
            oracle.teach_with_silence(&lesson);
            assert_eq!(live.layout.rows(), oracle.recruited());
            assert_eq!(live.layout.quiet_only(), oracle.quiet_only());
            assert!(update.touched < update.observations);
            for first in [a, b, code(3)] {
                let mut x = [SILENT; 32];
                x[0] = Volley::from(first).bits();
                let mut output = [SILENT; 32];
                live.run(&x, &mut output).unwrap();
                let mut r = oracle.start(Path::Intact);
                let truth = std::array::from_fn(|i| r.tick((i == 0).then_some(first)).bits());
                assert_eq!(output, truth);
            }
        }
    }
}
