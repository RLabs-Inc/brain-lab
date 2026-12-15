//! Controls trained on exactly the same lines. No answer is used as a fallback.
use super::{Frame, Method, Turn};
use brain_core::{
    sequence::{
        delay::{DelayCircuit, Support, WINDOW},
        SequenceMemory, State,
    },
    Result,
};
use std::collections::BTreeMap;

type Term = (usize, Frame, Option<(usize, Frame)>);
type Counts = BTreeMap<Frame, i64>;

#[derive(Clone, Default)]
pub(super) struct Conditional(BTreeMap<Term, Counts>);

fn terms(prefix: &[Frame], mut visit: impl FnMut(Term)) {
    for a in 1..=prefix.len().min(WINDOW) {
        let x = prefix[prefix.len() - a];
        visit((a, x, None));
        for b in a + 1..=prefix.len().min(WINDOW) {
            visit((a, x, Some((b, prefix[prefix.len() - b]))));
        }
    }
}

impl Conditional {
    fn predict(&self, prefix: &[Frame]) -> Option<Frame> {
        let mut best = 0;
        let mut answer = None;
        terms(prefix, |term| {
            if let Some(counts) = self.0.get(&term) {
                let total: i64 = counts.values().sum();
                for (&word, &n) in counts {
                    let margin = 2 * n - total;
                    if margin > best {
                        best = margin;
                        answer = Some(word);
                    } else if margin == best && answer != Some(word) {
                        answer = None;
                    }
                }
            }
        });
        answer
    }
}

#[derive(Clone)]
pub(super) enum Learner {
    Delay(DelayCircuit, Method),
    Conditional(Conditional),
    Prefix(BTreeMap<Turn, Frame>),
    Recurrent(SequenceMemory),
}

impl Learner {
    pub fn new(method: Method) -> Result<Self> {
        Ok(match method {
            Method::FullPrefix => Self::Prefix(BTreeMap::new()),
            Method::WholeSymbol => Self::Conditional(Conditional::default()),
            Method::Recurrent => Self::Recurrent(SequenceMemory::with_contexts(256)?),
            Method::Singles => Self::Delay(DelayCircuit::singles(), method),
            _ => Self::Delay(DelayCircuit::default(), method),
        })
    }

    pub fn predict(&self, x: &[Frame]) -> Option<Frame> {
        match self {
            Self::Delay(n, Method::Shared) => n.predict_with(x, Support::Shared),
            Self::Delay(n, Method::LastOnly) => n.predict(&x[x.len().saturating_sub(1)..]),
            Self::Delay(n, _) => n.predict(x),
            Self::Recurrent(n) => n.predict(x),
            Self::Prefix(t) => t.get(x).copied(),
            Self::Conditional(t) => t.predict(x),
        }
    }

    pub fn observe(&mut self, state: &mut State, prior: &[Frame], next: Frame) -> Result<bool> {
        match self {
            Self::Delay(_, Method::Frozen) => {}
            Self::Delay(n, _) => n.observe(prior, next),
            Self::Recurrent(n) => match n.observe(state, next) {
                Ok(()) => {}
                Err(brain_core::BrainError::Task(_)) => {
                    // The observation still arrived. Advance without a write.
                    n.step(state, next);
                    return Ok(false);
                }
                Err(e) => return Err(e),
            },
            Self::Prefix(t) => {
                if !prior.is_empty() {
                    t.insert(prior.to_vec(), next);
                }
            }
            Self::Conditional(t) => terms(prior, |term| {
                *t.0.entry(term).or_default().entry(next).or_default() += 1;
            }),
        }
        Ok(true)
    }

    pub fn size(&self) -> (usize, Option<usize>) {
        match self {
            Self::Delay(n, _) => (n.recruited(), Some(n.motor_bytes())),
            Self::Recurrent(n) => (n.recruited(), None),
            Self::Prefix(t) => (t.len(), None),
            Self::Conditional(t) => (t.0.len(), None),
        }
    }
}
