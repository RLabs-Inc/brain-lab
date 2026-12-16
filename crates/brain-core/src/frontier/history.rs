//! Frozen coincidence graph shared by CPU and SIMD history execution.
//! One bit names a source mask. No language information is stored here.
use super::{Cell, Input, Signal, Work, CAP, DELAYS, SILENT};
use crate::{BrainError, Result};
use std::collections::BTreeMap;

pub const WIDTH: usize = 32;
const _: () = assert!(DELAYS <= WIDTH);

pub struct Image(Vec<u32>);

fn invalid(s: &str) -> BrainError {
    BrainError::InvalidConfig(s.into())
}

impl Image {
    /// Read-only packing used to give both native Metal APIs the same graph.
    pub fn words(&self) -> &[u32] {
        &self.0
    }
    pub fn bytes(&self) -> usize {
        std::mem::size_of_val(self.0.as_slice())
    }

    pub fn compile(cells: &[Cell]) -> Result<Self> {
        // Layout: 6 words per mask, one delay bitmap per source, one
        // transmitter bitmap per delay, then a range per (source,delay).
        // The final bank stores a tap pair per edge and 7 projection words.
        let mut ids = BTreeMap::<Signal, usize>::new();
        for c in cells {
            if c.strength == 0 || c.output == SILENT || c.partner == Some(c.source) {
                return Err(invalid("Empty projection or repeated contact"));
            }
            for tap in [Some(c.source), c.partner].into_iter().flatten() {
                if tap.signal == SILENT || !(1..=DELAYS as u32).contains(&tap.delay) {
                    return Err(invalid("Invalid input or delay"));
                }
                let next = ids.len();
                ids.entry(tap.signal).or_insert(next);
                if ids.len() > WIDTH {
                    return Err(invalid(
                        "SIMD history supports at most 32 different source masks",
                    ));
                }
            }
        }
        let ranges = 8 * WIDTH;
        let size = ranges + 2 * WIDTH * DELAYS;
        if cells.len() > (u32::MAX as usize - size - 1) / 8 {
            return Err(invalid("SIMD image too large"));
        }
        let mut words = vec![0; size + 1 + 8 * cells.len()];
        words[size] = cells.len() as u32;
        let mut lists = vec![Vec::new(); WIDTH * DELAYS];
        for (mask, &lane) in &ids {
            words[6 * lane..6 * lane + 6].copy_from_slice(mask);
        }
        let tap = |x: Input| ids[&x.signal] + WIDTH * (x.delay as usize - 1);
        for c in cells {
            for x in [Some(c.source), c.partner].into_iter().flatten() {
                words[7 * WIDTH + x.delay as usize - 1] |= 1 << ids[&x.signal];
            }
            let a = tap(c.source);
            words[6 * WIDTH + a % WIDTH] |= 1 << (a / WIDTH);
            lists[a].push((c.partner.map_or(a, tap), c));
        }
        let mut index = 0;
        for (a, list) in lists.into_iter().enumerate() {
            words[ranges + 2 * a] = index as u32;
            words[ranges + 2 * a + 1] = list.len() as u32;
            for (b, c) in list {
                // A single contact uses the same tap twice. A partner-only
                // tap participates in arrival counts but owns no edge.
                words[size + 1 + index] = (a | (b << 16)) as u32;
                let p = size + 1 + cells.len() + 7 * index;
                words[p] = c.strength;
                words[p + 1..p + 7].copy_from_slice(&c.output);
                index += 1;
            }
        }
        Ok(Self(words))
    }
}

struct Delay {
    offset: usize,
    senders: u32,
    primary: u32,
}

const BYTES: usize = std::mem::size_of::<Signal>();

/// CPU control for small frozen graphs. Index compatible sources for each
/// individual input byte. No outputs or example stimuli enter the index.
pub struct History {
    image: Image,
    compatible: Box<[[u32; 256]; BYTES]>,
    delays: Vec<Delay>,
    sources: u64,
}

impl History {
    pub fn new(image: Image) -> Self {
        let words = image.words();
        let mut compatible = Box::new([[0; 256]; BYTES]);
        let mut sources = 0;
        for (lane, mask) in words[..6 * WIDTH].as_chunks::<6>().0.iter().enumerate() {
            if mask.iter().all(|&m| m == 0) {
                continue;
            }
            sources += 1;
            for (row, need) in compatible
                .iter_mut()
                .zip(mask.iter().flat_map(|v| v.to_le_bytes()))
            {
                for (value, set) in row.iter_mut().enumerate() {
                    if value as u8 & need == need {
                        *set |= 1 << lane;
                    }
                }
            }
        }
        let mut delays = vec![];
        for offset in 0..DELAYS {
            let senders = words[7 * WIDTH + offset];
            if senders == 0 {
                continue;
            }
            let mut primary = 0;
            for lane in 0..WIDTH {
                if words[6 * WIDTH + lane] & (1 << offset) != 0 {
                    primary |= 1 << lane;
                }
            }
            delays.push(Delay {
                offset,
                senders,
                primary,
            });
        }
        Self {
            image,
            compatible,
            delays,
            sources,
        }
    }

    /// Packed data payloads, excluding allocator and container overhead.
    pub fn bytes(&self) -> usize {
        self.image.bytes()
            + std::mem::size_of_val(&*self.compatible)
            + std::mem::size_of_val(self.delays.as_slice())
    }

    fn matched(&self, signal: &Signal) -> u32 {
        let mut set = u32::MAX;
        for (i, word) in signal.iter().enumerate() {
            for (j, byte) in word.to_le_bytes().into_iter().enumerate() {
                set &= self.compatible[4 * i + j][byte as usize];
            }
        }
        set
    }

    pub fn run(
        &self,
        inputs: &[Signal],
        output: &mut [Signal],
    ) -> std::result::Result<Work, &'static str> {
        if inputs.len() != output.len() {
            return Err("Trace lengths must match");
        }
        let mut past = [0u32; DELAYS];
        let mut future = [0u32; DELAYS];
        let mut work = Work::default();
        let (ranges, edges) = self.image.words()[8 * WIDTH..].split_at(2 * WIDTH * DELAYS);
        let (pairs, motor) = edges[1..].split_at(edges[0] as usize);
        for (stimulus, out) in inputs.iter().zip(output) {
            *out = SILENT;
            let mut best = 0;
            let clamp = *stimulus != SILENT;
            if !clamp {
                for d in &self.delays {
                    let mut active = past[d.offset] & d.primary;
                    while active != 0 {
                        let lane = active.trailing_zeros() as usize;
                        active &= active - 1;
                        let key = 2 * (d.offset * WIDTH + lane);
                        let start = ranges[key] as usize;
                        let n = ranges[key + 1] as usize;
                        work.visits += n as u64;
                        for (j, pair) in pairs[start..start + n].iter().enumerate() {
                            let tap = (pair >> 16) as usize;
                            if past[tap / WIDTH] & (1 << (tap % WIDTH)) == 0 {
                                continue;
                            }
                            let first = 7 * (start + j);
                            let weight = motor[first];
                            if weight < best {
                                continue;
                            }
                            if weight > best {
                                *out = SILENT;
                                best = weight;
                            }
                            for (bits, &add) in out.iter_mut().zip(&motor[first + 1..first + 7]) {
                                *bits |= add;
                            }
                        }
                    }
                }
            }
            let matched = self.matched(if clamp { stimulus } else { out });
            work.candidates += self.sources;
            past.copy_within(..DELAYS - 1, 1);
            past[0] = matched;
            future.copy_within(1.., 0);
            future[DELAYS - 1] = 0;
            for d in &self.delays {
                let sent = (matched & d.senders).count_ones();
                work.packets += u64::from(sent);
                future[d.offset] += sent;
                if future[d.offset] > CAP as u32 {
                    return Err("Arrival queue full");
                }
            }
        }
        Ok(work)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontier::{Graph, CHANNELS};

    fn bit(i: usize) -> Signal {
        let mut s = SILENT;
        s[i / 32] = 1 << (i % 32);
        s
    }

    fn contact(i: usize, delay: u32) -> Cell {
        Cell {
            source: Input {
                signal: bit(i),
                delay,
            },
            partner: None,
            strength: 1,
            output: bit((i + 1) % CHANNELS),
        }
    }

    fn compare(cells: &[Cell], x: &[Signal]) -> std::result::Result<Vec<Signal>, &'static str> {
        let packet = Graph::compile(cells, &[0; CHANNELS]).unwrap();
        let history = History::new(Image::compile(cells).unwrap());
        let mut reference = vec![SILENT; x.len()];
        let mut actual = vec![SILENT; x.len()];
        let a = packet.run(x, &mut reference);
        let b = history.run(x, &mut actual);
        assert_eq!(a.as_ref().err(), b.as_ref().err());
        let (a, b) = (a?, b?);
        assert_eq!(actual, reference);
        assert_eq!((a.packets, a.visits), (b.packets, b.visits));
        Ok(actual)
    }

    #[test]
    fn every_byte_of_a_mask_is_required() {
        let mut cell = contact(0, 1);
        cell.source.signal = [0x81_42_24_18; 6];
        let mut x = vec![];
        for i in 0..CHANNELS {
            let mut stimulus = [u32::MAX; 6];
            stimulus[i / 32] &= !(1 << (i % 32));
            x.extend([stimulus, SILENT]);
        }
        let y = compare(&[cell], &x).unwrap();
        assert_eq!(y.iter().filter(|&&s| s != SILENT).count(), 144);
        assert_eq!(compare(&[], &x).unwrap(), vec![SILENT; x.len()]);
    }

    #[test]
    fn late_partner_competition_feedback_and_clamping() {
        let mut pair = contact(0, 24);
        pair.partner = Some(contact(31, 1).source);
        pair.strength = 2;
        let mut tie = pair;
        tie.output = bit(2);
        let mut weaker = contact(0, 24);
        weaker.output = bit(99);
        let cells = [pair, tie, weaker, contact(2, 1), contact(3, 24)];
        let mut x = [SILENT; 76];
        x[0] = bit(0);
        x[23] = bit(31);
        x[26] = bit(0);
        let y = compare(&cells, &x).unwrap();
        assert_eq!(y[24][0], 6);
        assert_eq!(y[25], bit(3));
        assert_eq!(y[49], bit(4));
        assert_eq!(y[50], bit(99));
        x[24] = bit(31);
        assert_eq!(compare(&cells, &x).unwrap()[25], SILENT);
    }

    #[test]
    fn exact_capacity_overload_and_mask_limit() {
        let mut cells: Vec<_> = (0..32)
            .flat_map(|i| [contact(i, 1), contact(i, 2)])
            .collect();
        let x = [[u32::MAX; 6]; 3];
        compare(&cells, &x).unwrap();
        cells.push(contact(0, 3));
        assert_eq!(compare(&cells, &x), Err("Arrival queue full"));
        cells.push(contact(32, 1));
        assert!(Image::compile(&cells).is_err());
    }
}
