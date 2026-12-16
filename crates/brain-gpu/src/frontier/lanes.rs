//! Frozen, small-graph control. Each lane owns the match history of a
//! distinct sensory assembly. A source has no semantic role in this packing.
use super::{Engine, Resident};
use crate::GpuDevice;
pub use brain_core::frontier::history::Image;
use brain_core::{
    frontier::{history::WIDTH, CAP, DELAYS},
    BrainError, Result,
};
use std::rc::Rc;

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
            return Err(BrainError::InvalidConfig(
                "SIMD history requires 32 lanes".into(),
            ));
        }
        Ok(Self(Engine {
            gpu: Rc::new(gpu),
            pipeline: Rc::new(pipeline),
            spill: 0,
        }))
    }

    pub fn upload(&self, image: &Image) -> Result<Resident> {
        self.0.upload_words(image.words())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::frontier::{Cell, Graph, Input, Signal, SILENT};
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
