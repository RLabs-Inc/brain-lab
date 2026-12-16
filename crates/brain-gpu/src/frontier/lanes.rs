//! Frozen, small-graph control. Each lane owns the match history of a
//! distinct sensory assembly. A source has no semantic role in this packing.
use super::{Engine, Resident};
use crate::GpuDevice;
use brain_core::{
    frontier::{Cell, Input, Signal, CAP, DELAYS, SILENT},
    BrainError, Result,
};
use std::{collections::BTreeMap, rc::Rc};

const WIDTH: usize = 32;
const _: () = assert!(DELAYS <= WIDTH);

#[derive(Clone, Copy, Debug)]
pub enum Traversal {
    Sparse,
    Full,
    Adaptive,
    /// Evaluate one edge per source in parallel.
    Striped,
    /// Pack all active lists of a round into consecutive lane groups.
    Packed,
}

impl Traversal {
    pub const ALL: [Self; 5] = [
        Self::Sparse,
        Self::Full,
        Self::Adaptive,
        Self::Striped,
        Self::Packed,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Sparse => "sparse",
            Self::Full => "full",
            Self::Adaptive => "adaptive",
            Self::Striped => "striped",
            Self::Packed => "packed",
        }
    }
}

pub struct Lanes(Engine);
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

impl Lanes {
    pub fn new(traversal: Traversal) -> Result<Self> {
        let mut gpu = GpuDevice::new_quiet()?;
        let src = format!(
            "#define {} 1\n#define DELAYS {DELAYS}u\n#define CAP {CAP}u\n{}",
            traversal.name().to_ascii_uppercase(),
            include_str!("../../shaders/lanes.metal")
        );
        gpu.load_shaders(&src)?;
        let pipeline = gpu.get_pipeline("lanes")?;
        if pipeline.thread_execution_width() != WIDTH as u64 {
            return Err(invalid("SIMD history requires 32 lanes"));
        }
        Ok(Self(Engine {
            gpu: Rc::new(gpu),
            pipeline: Rc::new(pipeline),
            spill: 0,
        }))
    }

    pub fn upload(&self, image: &Image) -> Result<Resident> {
        self.0.upload_words(&image.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::frontier::Graph;
    fn mask(i: u32) -> Signal {
        let mut s = SILENT;
        s[i as usize / 32] = 1 << (i % 32);
        s
    }
    fn row(source: u32, d: u32, partner: Option<(u32, u32)>, out: u32) -> Cell {
        let tap = |s, delay| Input {
            signal: mask(s),
            delay,
        };
        Cell {
            source: tap(source, d),
            partner: partner.map(|(s, d)| tap(s, d)),
            strength: 1,
            output: mask(out),
        }
    }
    #[test]
    fn singles_pairs_collisions_and_delay_wrap_agree() {
        let mut cells = vec![
            row(0, 1, None, 1),
            row(0, 1, None, 2),
            row(1, 2, Some((2, 2)), 3),
            row(3, 24, None, 4),
            row(4, 1, None, 0),
        ];
        // Require an absent partner and cross a partial block even in
        // sparse mode. Incorrect shuffles would add an extra channel.
        cells.extend((0..45).map(|i| row(0, 1, Some((5, 1 + i % 24)), 30 + i)));
        let graph = Graph::compile(&cells, &[0; 192]).unwrap();
        let mut x = [SILENT; 70];
        x[0] = mask(0);
        x[1 + 2 + 24 + 1 + 1] = mask(4);
        let mut y = [SILENT; 70];
        let work = graph.run(&x, &mut y).unwrap();
        assert_eq!(y[1][0], 6);
        assert_eq!(y[3], mask(3));
        assert_eq!(y[27], mask(4));
        for method in Traversal::ALL {
            let device = Lanes::new(method).unwrap();
            let g = device.upload(&Image::compile(&cells).unwrap()).unwrap();
            let (actual, counts) = g.batch(1, x.len()).unwrap().run(&x).unwrap();
            assert_eq!(actual, y);
            assert_eq!(counts[0].packets, work.packets);
            match method {
                Traversal::Full => assert_eq!(counts[0].visits, cells.len() as u64 * 68),
                Traversal::Sparse | Traversal::Striped | Traversal::Packed => {
                    assert_eq!(counts[0].visits, work.visits)
                }
                Traversal::Adaptive => assert!(
                    counts[0].visits > work.visits && counts[0].visits < cells.len() as u64 * 68
                ),
            }
            let empty = device.upload(&Image::compile(&[]).unwrap()).unwrap();
            assert_eq!(
                empty.batch(1, x.len()).unwrap().run(&x).unwrap().0,
                vec![SILENT; x.len()]
            );
        }
    }

    #[test]
    fn simultaneous_delays_and_uneven_lists_preserve_every_winner() {
        // Place a distinct motor bit on every edge. A missed winner
        // cannot hide behind a different projection with the same bit.
        let mut cells: Vec<_> = (0..32).map(|i| row(i, 1, None, 32 + i)).collect();
        for (source, delay, extra) in [(31, 1, 32), (7, 1, 30), (0, 1, 31), (31, 2, 5), (0, 2, 1)] {
            for _ in 0..extra {
                cells.push(row(source, delay, None, 32 + cells.len() as u32));
            }
        }
        let cpu = Graph::compile(&cells, &[0; 192]).unwrap();
        let image = Image::compile(&cells).unwrap();
        let mut input = Vec::new();
        let mut reference = Vec::new();
        let mut totals = Vec::new();
        // Different active subsets of lanes 0, 7, 15 and 31 on each
        // preceding tick include empty lanes before, after and between lists.
        let subset = |bits: u32| {
            let mut x = SILENT;
            for (i, id) in [0, 7, 15, 31].into_iter().enumerate() {
                if bits & (1 << i) != 0 {
                    x[0] |= 1 << id;
                }
            }
            x
        };
        for bits in 0..256 {
            let x = [subset(bits), subset(bits >> 4), SILENT, SILENT];
            let mut y = [SILENT; 4];
            totals.push(cpu.run(&x, &mut y).unwrap());
            input.extend(x);
            reference.extend(y);
        }
        for method in [Traversal::Striped, Traversal::Packed] {
            let device = Lanes::new(method).unwrap().upload(&image).unwrap();
            let (trace, counts) = device.batch(256, 4).unwrap().run(&input).unwrap();
            assert_eq!(trace, reference);
            for (gpu, cpu) in counts.iter().zip(&totals) {
                assert_eq!((gpu.packets, gpu.visits), (cpu.packets, cpu.visits));
            }
        }
    }

    #[test]
    fn reject_oversized_graphs_and_overflow_beyond_query_end() {
        let mut cells: Vec<_> = (0..32)
            .flat_map(|i| [row(i, 1, None, i), row(i, 2, None, i)])
            .collect();
        cells.push(row(0, 3, None, 0));
        let x = [[u32::MAX; 6]; 3];
        let graph = Graph::compile(&cells, &[0; 192]).unwrap();
        assert_eq!(graph.run(&x, &mut [SILENT; 3]), Err("Arrival queue full"));
        let image = Image::compile(&cells).unwrap();
        for method in Traversal::ALL {
            let g = Lanes::new(method).unwrap().upload(&image).unwrap();
            assert!(g.batch(1, 2).unwrap().run(&x[..2]).is_ok());
            assert!(
                matches!(g.batch(1,3).unwrap().run(&x),Err(BrainError::Gpu(ref msg)) if msg=="Arrival queue full")
            );
        }
        cells.push(row(32, 1, None, 1));
        assert!(Image::compile(&cells).is_err());
    }
}
