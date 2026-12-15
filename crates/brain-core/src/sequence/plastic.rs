//! A bounded alternative allocator for explicit sequence teaching.
//! Context IDs stay stable until a leaf cell is deliberately reassigned.
use super::{Frame, Population, ACTIVE, CHANNELS, NONE, THRESHOLD};
use crate::{BrainError, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Recycling {
    Never,
    OldestLeaf,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Node {
    incoming: Population,
    // Store sparse motor contacts, allowing width independent of the sensory bank.
    outgoing: Population,
    column: u16,
    // Count downstream context cells. Motor contacts are intentionally
    // excluded, so reusing a leaf can erase a learned output.
    dependents: u16,
    last_lesson: u64,
}

#[derive(Clone, PartialEq, Eq)]
pub struct GrowingMemory {
    nodes: Vec<Node>,
    columns: Vec<Vec<u16>>,
    outputs: usize,
    limit: usize,
    recycling: Recycling,
    lesson: u64,
    recycled: u64,
}

impl GrowingMemory {
    pub fn new(limit: usize, recycling: Recycling) -> Result<Self> {
        Self::with_layout(CHANNELS, CHANNELS, limit, recycling)
    }

    /// Input channels own one onset cell each. Context cells are drawn
    /// from the shared limit. Output IDs have their own independent range.
    pub fn with_layout(
        inputs: usize,
        outputs: usize,
        limit: usize,
        recycling: Recycling,
    ) -> Result<Self> {
        if !(ACTIVE..=NONE as usize).contains(&inputs)
            || !(ACTIVE..=NONE as usize).contains(&outputs)
            || limit == 0
            || limit > NONE as usize - inputs
        {
            return Err(BrainError::InvalidConfig(
                "Need at least 20 inputs and outputs and room for the pool within 16-bit IDs"
                    .into(),
            ));
        }
        let nodes = (0..inputs)
            .map(|i| Node {
                incoming: Population::EMPTY,
                outgoing: Population::EMPTY,
                column: i as u16,
                dependents: 0,
                last_lesson: 0,
            })
            .collect();
        Ok(Self {
            nodes,
            columns: vec![Vec::new(); inputs],
            outputs,
            limit,
            recycling,
            lesson: 0,
            recycled: 0,
        })
    }

    pub fn recruited(&self) -> usize {
        self.nodes.len() - self.columns.len()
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
        let code = self.forecast(events.iter().map(|f| f.0.map(u16::from)))?;
        if code[ACTIVE - 1] as usize >= CHANNELS {
            return None;
        }
        Some(Frame(code.map(|i| i as u8)))
    }

    /// Forecast from sorted, distinct channel IDs without the text decoder.
    pub fn predict_sparse(&self, events: &[[u16; ACTIVE]]) -> Option<[u16; ACTIVE]> {
        self.forecast(events.iter().copied())
    }

    fn valid(code: &[u16; ACTIVE], width: usize) -> bool {
        (code[ACTIVE - 1] as usize) < width && code.windows(2).all(|p| p[0] < p[1])
    }

    /// Diagnostic only. Return terminal cell IDs and each cell's motor
    /// contacts. Neither the teacher nor the motor decoder reads this report.
    pub fn connections(&self, events: &[[u16; ACTIVE]]) -> Vec<(usize, Vec<u16>)> {
        let Some(active) = self.terminal(events.iter().copied()) else {
            return Vec::new();
        };
        active
            .fired()
            .map(|id| {
                (
                    id,
                    self.nodes[id]
                        .outgoing
                        .fired()
                        .map(|ch| ch as u16)
                        .collect(),
                )
            })
            .collect()
    }

    fn terminal(&self, mut events: impl Iterator<Item = [u16; ACTIVE]>) -> Option<Population> {
        let first = events.next()?;
        if !Self::valid(&first, self.columns.len()) {
            return None;
        }
        let mut current = Population(first);
        for event in events {
            if !Self::valid(&event, self.columns.len()) {
                return None;
            }
            let mut next = Population::EMPTY;
            let mut count = 0;
            for ch in event {
                if let Match::Hit(id) = self.winner(ch, current) {
                    next.0[count] = id;
                    count += 1;
                }
            }
            if count < THRESHOLD {
                return None;
            }
            next.0[..count].sort_unstable();
            current = next;
        }
        Some(current)
    }

    fn forecast(&self, events: impl Iterator<Item = [u16; ACTIVE]>) -> Option<[u16; ACTIVE]> {
        let current = self.terminal(events)?;
        let mut drive = vec![0u8; self.outputs];
        for id in current.fired() {
            for ch in self.nodes[id].outgoing.fired() {
                drive[ch] += 1;
            }
        }
        let mut code = [0; ACTIVE];
        let mut count = 0;
        for (i, active) in drive.into_iter().enumerate() {
            if active as usize >= THRESHOLD {
                *code.get_mut(count)? = i as u16;
                count += 1;
            }
        }
        (count == ACTIVE).then_some(code)
    }

    pub fn teach(&mut self, events: &[Frame], output: Frame) -> Result<()> {
        self.learn(
            events.iter().map(|f| f.0.map(u16::from)),
            output.0.map(u16::from),
        )
    }

    /// Sparse events must be sorted, distinct and within their channel bank.
    pub fn teach_sparse(&mut self, events: &[[u16; ACTIVE]], output: [u16; ACTIVE]) -> Result<()> {
        self.learn(events.iter().copied(), output)
    }

    /// Stage one lesson so any failure rolls back recruitment, writes,
    /// age changes, dependent counts and possible evictions together.
    fn learn(
        &mut self,
        mut events: impl Iterator<Item = [u16; ACTIVE]>,
        output: [u16; ACTIVE],
    ) -> Result<()> {
        let first = events
            .next()
            .ok_or_else(|| BrainError::InvalidConfig("Empty lesson".into()))?;
        let invalid = || BrainError::InvalidConfig("Invalid sparse event".into());
        if !Self::valid(&first, self.columns.len()) || !Self::valid(&output, self.outputs) {
            return Err(invalid());
        }
        let mut staged = self.clone();
        staged.lesson += 1;
        let mut current = Population(first);
        for event in events {
            if !Self::valid(&event, self.columns.len()) {
                return Err(invalid());
            }
            current = staged.advance(event, current)?;
        }
        for id in current.fired() {
            staged.nodes[id].outgoing = Population(output);
        }
        *self = staged;
        Ok(())
    }

    fn winner(&self, column: u16, recent: Population) -> Match {
        let mut best = THRESHOLD - 1;
        let mut choice = Match::Missing;
        for &id in &self.columns[column as usize] {
            let drive = self.nodes[id as usize].incoming.drive(&recent);
            if drive > best {
                choice = Match::Hit(id);
                best = drive;
            } else if drive == best && drive >= THRESHOLD {
                choice = Match::Ambiguous;
            }
        }
        choice
    }

    fn advance(&mut self, event: [u16; ACTIVE], previous: Population) -> Result<Population> {
        let mut next = Population::EMPTY;
        let mut count = 0;
        let mut grow = Vec::new();
        // Protect every winner before selecting any victims. Otherwise a new
        // early column might recycle a later winner on the same event.
        for ch in event {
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

    fn recruit(&mut self, column: u16, incoming: Population) -> Option<u16> {
        let node = Node {
            incoming,
            outgoing: Population::EMPTY,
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
                .skip(self.columns.len())
                .filter(|(_, n)| n.dependents == 0 && n.last_lesson < self.lesson)
                .min_by_key(|(i, n)| (n.last_lesson, *i))?;
            self.columns[old.column as usize].retain(|&i| i as usize != id);
            for pre in old.incoming.fired() {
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
                assert!(id >= n.columns.len() && !indexed[id]);
                indexed[id] = true;
                let neuron = n.nodes[id];
                assert_eq!(neuron.column as usize, column);
                for pre in neuron.incoming.fired() {
                    assert_ne!(pre, id);
                    incoming_count[pre] += 1;
                }
            }
        }
        assert!(indexed[n.columns.len()..].iter().all(|x| *x));
        for (node, expected) in n.nodes.iter().zip(incoming_count) {
            assert_eq!(node.dependents, expected);
        }
    }

    #[test]
    fn sparse_layout_uses_independent_banks_and_rejects_invalid_events() -> Result<()> {
        let mut n = GrowingMemory::with_layout(720, 360, 100, Recycling::Never)?;
        let a = std::array::from_fn(|i| 700 + i as u16);
        let b = std::array::from_fn(|i| 300 + i as u16);
        let y = std::array::from_fn(|i| 340 + i as u16);
        n.teach_sparse(&[a, b], y)?;
        let snapshot = n.clone();
        assert_eq!(n.predict_sparse(&[a, b]), Some(y));
        let contacts = n.connections(&[a, b]);
        assert_eq!(contacts.len(), ACTIVE);
        assert!(contacts.iter().all(|(_, axons)| axons == &y));
        assert!(n.teach_sparse(&[a, b], a).is_err());
        assert!(n.teach_sparse(&[a, a, [0; ACTIVE]], y).is_err());
        assert!(n == snapshot);
        assert_eq!(n.predict_sparse(&[a, [0; ACTIVE]]), None);
        Ok(())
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
