//! Synthetic workload and scoring data. Models only receive flat stimulus
//! bytes and, on an ordered teaching pass, one feedback byte per row.
use brain_core::columns::Batch;
use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};
use std::collections::BTreeSet;

pub const LEN: usize = 12;
#[derive(Clone)]
pub struct Lesson {
    pub x: [u8; LEN],
    novel: u8,
    noise: u8,
    pub y: [u8; 2],
}

pub fn lessons(seed: u32, pairs: usize) -> Vec<Lesson> {
    let mut rng = StdRng::seed_from_u64(u64::from(seed) ^ 0x63be_60f9);
    let mut seen = BTreeSet::new();
    let suffix: [u8; 4] = rng.gen();
    let mut out = Vec::with_capacity(2 * pairs);
    while out.len() < 2 * pairs {
        let mut x: [u8; LEN] = rng.gen();
        if !seen.insert(<[u8; 7]>::try_from(&x[1..8]).unwrap()) {
            continue;
        }
        x[8..].copy_from_slice(&suffix);
        let symbols = rand::seq::index::sample(&mut rng, 256, 4).into_vec();
        let labels = rand::seq::index::sample(&mut rng, 256, 4).into_vec();
        for i in 0..2 {
            x[0] = symbols[i] as u8;
            out.push(Lesson {
                x,
                novel: symbols[2 + i] as u8,
                noise: rng.gen(),
                y: [labels[i] as u8, labels[2 + i] as u8],
            });
        }
    }
    out
}

#[derive(Clone, Copy)]
pub enum Mode {
    Teach,
    Replay,
    Novel,
    Insert,
}

pub struct Rows {
    pub bytes: Vec<u8>,
    pub len: usize,
    pub answers: Vec<u8>,
    pub teach: bool,
}

impl Rows {
    pub fn new<'a>(items: impl Iterator<Item = &'a Lesson>, teacher: usize, mode: Mode) -> Self {
        let mut bytes = vec![];
        let mut answers = vec![];
        for item in items {
            let mut x = item.x;
            if matches!(mode, Mode::Novel) {
                x[0] = item.novel;
            }
            bytes.extend_from_slice(&x[..8]);
            if matches!(mode, Mode::Insert) {
                bytes.push(item.noise);
            }
            bytes.extend_from_slice(&x[8..]);
            answers.push(item.y[teacher]);
        }
        Self {
            bytes,
            answers,
            len: LEN + usize::from(matches!(mode, Mode::Insert)),
            teach: matches!(mode, Mode::Teach),
        }
    }

    pub fn batch(&self) -> Batch<'_> {
        Batch::new(&self.bytes, self.len, self.teach.then_some(&self.answers)).unwrap()
    }
}

pub fn shuffled(items: &[Lesson], seed: u32) -> Vec<&Lesson> {
    let mut order: Vec<_> = items.iter().collect();
    order.shuffle(&mut StdRng::seed_from_u64(u64::from(seed) ^ 0x659e_f6cb));
    order
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn controls_have_shared_suffix_differing_teachers_and_unseen_substitutions() {
        let rows = lessons(42, 1025);
        let keys: BTreeSet<_> = rows.iter().map(|q| q.x).collect();
        assert_eq!(keys.len(), rows.len());
        for pair in rows.as_chunks::<2>().0 {
            assert_eq!(&pair[0].x[1..], &pair[1].x[1..]);
            for row in pair {
                assert_ne!(row.y[0], row.y[1]);
                let mut unseen = row.x;
                unseen[0] = row.novel;
                assert!(!keys.contains(&unseen));
            }
        }
        let probe = Rows::new(rows.iter().take(2), 1, Mode::Insert);
        assert!(probe.batch().labels().is_none());
        assert_eq!(probe.batch().row_len(), 13);
    }
}
