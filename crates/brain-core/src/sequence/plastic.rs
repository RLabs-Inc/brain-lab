//! A bounded alternative allocator for explicit sequence teaching.
//! Context IDs stay stable until a leaf cell is deliberately reassigned.
use super::{decode, Axon, Cell, Frame, Population, CHANNELS, NONE, THRESHOLD};
use crate::{BrainError, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Recycling {
    Never,
    OldestLeaf,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Node {
    cell: Cell,
    column: u8,
    // Count downstream context cells. Motor contacts are intentionally
    // excluded, so reusing a leaf can erase a learned output.
    dependents: u16,
    last_lesson: u64,
}

#[derive(Clone, PartialEq, Eq)]
pub struct GrowingMemory {
    nodes: Vec<Node>,
    columns: Vec<Vec<u16>>,
    limit: usize,
    recycling: Recycling,
    lesson: u64,
    recycled: u64,
}

impl GrowingMemory {
    pub fn new(limit: usize, recycling: Recycling) -> Result<Self> {
        if limit == 0 || limit > NONE as usize - CHANNELS {
            return Err(BrainError::InvalidConfig(format!(
                "Context pool must hold 1 to {} cells",
                NONE as usize - CHANNELS
            )));
        }
        let nodes = (0..CHANNELS)
            .map(|i| Node {
                cell: Cell {
                    incoming: Population::EMPTY,
                    outgoing: Axon::default(),
                },
                column: i as u8,
                dependents: 0,
                last_lesson: 0,
            })
            .collect();
        Ok(Self {
            nodes,
            columns: vec![Vec::new(); CHANNELS],
            limit,
            recycling,
            lesson: 0,
            recycled: 0,
        })
    }

    pub fn recruited(&self) -> usize {
        self.nodes.len() - CHANNELS
    }
    pub fn recycled(&self) -> u64 {
        self.recycled
    }
    pub fn allocated_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.nodes.capacity() * std::mem::size_of::<Node>()
            + self.columns.capacity() * std::mem::size_of::<Vec<u16>>()
            + self
                .columns
                .iter()
                .map(|ids| ids.capacity() * std::mem::size_of::<u16>())
                .sum::<usize>()
    }

    pub fn predict(&self, events: &[Frame]) -> Option<Frame> {
        let (first, rest) = events.split_first()?;
        let mut current = Self::onset(*first);
        for &event in rest {
            let mut next = Population::EMPTY;
            let mut count = 0;
            for ch in event.0 {
                if let Match::Hit(id) = self.winner(ch, current) {
                    next.0[count] = id;
                    count += 1;
                }
            }
            if count < THRESHOLD {
                return None;
            }
            // The population coincidence kernel expects increasing IDs.
            next.0[..count].sort_unstable();
            current = next;
        }
        decode(current.fired().map(|id| self.nodes[id].cell.outgoing))
    }

    /// Stage one lesson so failure at any depth rolls back births, motor
    /// writes, age changes, dependent counts and possible evictions together.
    pub fn teach(&mut self, events: &[Frame], output: Frame) -> Result<()> {
        let (first, rest) = events
            .split_first()
            .ok_or_else(|| BrainError::InvalidConfig("Empty lesson".into()))?;
        let mut staged = self.clone();
        staged.lesson += 1;
        let mut current = Self::onset(*first);
        for &event in rest {
            current = staged.advance(event, current)?;
        }
        let axon = Axon::connect(output);
        for id in current.fired() {
            staged.nodes[id].cell.outgoing = axon;
        }
        *self = staged;
        Ok(())
    }

    fn onset(first: Frame) -> Population {
        Population(first.0.map(u16::from))
    }

    fn winner(&self, column: u8, recent: Population) -> Match {
        let mut best = THRESHOLD - 1;
        let mut choice = Match::Missing;
        for &id in &self.columns[column as usize] {
            let drive = self.nodes[id as usize].cell.incoming.drive(&recent);
            if drive > best {
                choice = Match::Hit(id);
                best = drive;
            } else if drive == best && drive >= THRESHOLD {
                choice = Match::Ambiguous;
            }
        }
        choice
    }

    fn advance(&mut self, event: Frame, previous: Population) -> Result<Population> {
        let mut next = Population::EMPTY;
        let mut count = 0;
        let mut grow = Vec::new();
        // Protect every winner before selecting any victims. Otherwise a new
        // early column might recycle a later winner on the same event.
        for ch in event.0 {
            match self.winner(ch, previous) {
                Match::Hit(id) => {
                    self.nodes[id as usize].last_lesson = self.lesson;
                    next.0[count] = id;
                    count += 1;
                }
                Match::Missing => grow.push(ch),
                Match::Ambiguous => {}
            }
        }
        for ch in grow {
            let Some(id) = self.recruit(ch, previous) else {
                break;
            };
            next.0[count] = id;
            count += 1;
        }
        if count < THRESHOLD {
            return Err(BrainError::Task(
                "Pool could not support this turn. Lesson rolled back.".into(),
            ));
        }
        next.0[..count].sort_unstable();
        Ok(next)
    }

    fn recruit(&mut self, column: u8, incoming: Population) -> Option<u16> {
        let node = Node {
            cell: Cell {
                incoming,
                outgoing: Axon::default(),
            },
            column,
            dependents: 0,
            last_lesson: self.lesson,
        };
        let id = if self.recruited() < self.limit {
            self.nodes.push(node);
            self.nodes.len() - 1
        } else {
            if self.recycling == Recycling::Never {
                return None;
            }
            let (id, &old) = self
                .nodes
                .iter()
                .enumerate()
                .skip(CHANNELS)
                .filter(|(_, n)| n.dependents == 0 && n.last_lesson < self.lesson)
                .min_by_key(|(i, n)| (n.last_lesson, *i))?;
            self.columns[old.column as usize].retain(|&i| i as usize != id);
            for pre in old.cell.incoming.fired() {
                self.nodes[pre].dependents -= 1;
            }
            self.nodes[id] = node;
            self.recycled += 1;
            id
        };
        for pre in incoming.fired() {
            self.nodes[pre].dependents += 1;
        }
        self.columns[column as usize].push(id as u16);
        Some(id as u16)
    }
}

enum Match {
    Hit(u16),
    Missing,
    Ambiguous,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sequence::ACTIVE;

    fn frame(offset: u8) -> Frame {
        Frame::new(std::array::from_fn(|i| offset + i as u8)).unwrap()
    }

    fn check_graph(n: &GrowingMemory) {
        assert!(n.recruited() <= n.limit);
        let mut incoming_count = vec![0; n.nodes.len()];
        let mut indexed = vec![false; n.nodes.len()];
        for (column, ids) in n.columns.iter().enumerate() {
            for &id in ids {
                let id = id as usize;
                assert!(id >= CHANNELS && !indexed[id]);
                indexed[id] = true;
                let neuron = n.nodes[id];
                assert_eq!(neuron.column as usize, column);
                for pre in neuron.cell.incoming.fired() {
                    assert_ne!(pre, id);
                    incoming_count[pre] += 1;
                }
            }
        }
        assert!(indexed[CHANNELS..].iter().all(|x| *x));
        for (node, expected) in n.nodes.iter().zip(incoming_count) {
            assert_eq!(node.dependents, expected);
        }
    }

    #[test]
    fn growing_and_recycling_are_different_interventions() -> Result<()> {
        let [a, b, c, x, y] = [0, 30, 60, 90, 120].map(frame);
        for policy in [Recycling::Never, Recycling::OldestLeaf] {
            let mut n = GrowingMemory::new(ACTIVE, policy)?;
            n.teach(&[a, c], x)?;
            let snapshot = n.clone();
            assert_eq!(n.predict(&[a, c]), Some(x));
            assert!(n == snapshot);
            let update = n.teach(&[b, c], y);
            if policy == Recycling::Never {
                assert!(update.is_err() && n == snapshot);
            } else {
                update?;
                assert_eq!(n.predict(&[a, c]), None);
                assert_eq!(n.predict(&[b, c]), Some(y));
                assert_eq!(n.recycled(), ACTIVE as u64);
            }
            check_graph(&n);
        }
        Ok(())
    }

    #[test]
    fn protects_ancestors_and_rolls_back_after_partial_eviction() -> Result<()> {
        let [a, b, c, d, x, y] = [0, 30, 60, 90, 120, 150].map(frame);
        let mut n = GrowingMemory::new(2 * ACTIVE, Recycling::OldestLeaf)?;
        n.teach(&[a, b], x)?;
        n.teach(&[a, b, c], y)?;
        assert_eq!(n.predict(&[a, b, c]), Some(y));
        n.teach(&[c, d], y)?;
        assert_eq!(n.predict(&[a, b]), Some(x));
        assert_eq!(n.predict(&[a, b, c]), None);
        let snapshot = n.clone();
        assert!(n.teach(&[a, c, d, b], x).is_err());
        assert!(n == snapshot);
        check_graph(&n);
        Ok(())
    }
}
