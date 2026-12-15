//! Comparison methods. A prediction has access only to the event prefix.
use super::{Frame, Kind};
use crate::eval::continuation::{Learner, Method};
use brain_core::sequence::{
    delay::{
        relay::{Credit, Cut, Relay},
        WINDOW,
    },
    State,
};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone)]
pub(super) enum Model {
    Circuit(Relay, Cut),
    Counts(Symbolic),
    Previous(Learner),
}

impl Model {
    pub fn new(kind: Kind) -> Self {
        match kind {
            Kind::Symbols | Kind::CountCredit => Self::Counts(Symbolic {
                extra: kind == Kind::CountCredit,
                ..Symbolic::default()
            }),
            Kind::Paired | Kind::PairedShifted => {
                let rule = if kind == Kind::Paired {
                    Credit::Selected
                } else {
                    Credit::Shifted
                };
                Self::Circuit(Relay::with_credit(rule).with_pairs(), Cut::None)
            }
            Kind::Previous | Kind::Table => {
                let m = if kind == Kind::Previous {
                    Method::Delay
                } else {
                    Method::WholeSymbol
                };
                Self::Previous(Learner::new(m).expect("unbounded reference"))
            }
            _ => Self::Circuit(
                Relay::with_credit(match kind {
                    Kind::Selected | Kind::ScrambledCredit => Credit::Selected,
                    Kind::Shifted => Credit::Shifted,
                    _ => Credit::Uniform,
                }),
                match kind {
                    Kind::NoGates => Cut::Gates,
                    Kind::NoLinks => Cut::Associations,
                    _ => Cut::None,
                },
            ),
        }
    }
    pub fn predict(&self, x: &[Frame]) -> Option<Frame> {
        match self {
            Self::Circuit(n, cut) => n.intervene(x, *cut),
            Self::Counts(n) => n.predict(x),
            Self::Previous(n) => n.predict(x),
        }
    }
    pub fn observe(&mut self, x: &[Frame], event: Frame) {
        match self {
            Self::Circuit(n, _) => n.observe(x, event),
            Self::Counts(n) => n.observe(x, event),
            Self::Previous(n) => assert!(n
                .observe(&mut State::default(), x, event)
                .expect("unbounded reference")),
        }
    }
}

// Independent symbolic baseline. Count complete outcomes and correct links
// at each distance rather than storing per-spike weights or signed gates.
#[derive(Clone, Default)]
struct Rule {
    visits: i64,
    words: BTreeMap<Frame, i64>,
    correct: [i64; WINDOW],
}

#[derive(Clone, Default)]
pub(super) struct Symbolic {
    extra: bool,
    totals: BTreeMap<Frame, i64>,
    together: BTreeMap<Frame, BTreeMap<Frame, i64>>,
    rules: BTreeMap<(usize, Frame), Rule>,
}

impl Symbolic {
    fn translation(&self, x: Frame) -> Option<Frame> {
        let mut best = 0.;
        let mut result = None;
        for (&target, &count) in self.together.get(&x)? {
            let strength = (count as f64).powi(2) / self.totals[&target] as f64;
            if strength > best {
                best = strength;
                result = Some(target);
            } else if strength == best {
                result = None;
            }
        }
        result
    }

    // Same hypothesis expressed in whole-word counts. Calculate the
    // strongest rule and require a single lag to beat every constant.
    fn chosen(&self, words: &[Frame]) -> Option<Frame> {
        let mut fixed = 0;
        let mut delays = [0; WINDOW];
        for (i, &word) in words.iter().enumerate() {
            if let Some(rule) = self.rules.get(&(i, word)) {
                for &n in rule.words.values() {
                    fixed = fixed.max(2 * n - rule.visits);
                }
                for (value, &n) in delays.iter_mut().zip(&rule.correct) {
                    *value = (*value).max(2 * n - rule.visits);
                }
            }
        }
        let mut rank: Vec<_> = delays.into_iter().zip(words.iter().copied()).collect();
        rank.sort_unstable();
        let (score, chosen) = rank.pop()?;
        (score > fixed && rank.last().is_none_or(|v| v.0 < score)).then_some(chosen)
    }

    fn observe(&mut self, x: &[Frame], event: Frame) {
        let words: Vec<_> = x.iter().rev().take(WINDOW).copied().collect();
        let chosen = if self.extra {
            self.chosen(&words)
        } else {
            None
        };
        let correct: Vec<_> = words
            .iter()
            .map(|&w| self.translation(w) == Some(event))
            .collect();
        for (i, &w) in words.iter().enumerate() {
            let rule = self.rules.entry((i, w)).or_default();
            rule.visits += 1;
            *rule.words.entry(event).or_default() += 1;
            for (success, &hit) in rule.correct.iter_mut().zip(&correct) {
                *success += i64::from(hit);
            }
        }
        *self.totals.entry(event).or_default() += 1;
        for word in words.into_iter().collect::<BTreeSet<_>>() {
            *self
                .together
                .entry(word)
                .or_default()
                .entry(event)
                .or_default() += 1 + i64::from(chosen == Some(word));
        }
    }

    fn predict(&self, x: &[Frame]) -> Option<Frame> {
        let mut best = 0;
        let mut candidate = None;
        let mut vote = |margin, word| {
            if margin > best {
                candidate = word;
                best = margin;
            } else if margin == best && word != candidate {
                candidate = None;
            }
        };
        for (i, &w) in x.iter().rev().take(WINDOW).enumerate() {
            let Some(r) = self.rules.get(&(i, w)) else {
                continue;
            };
            for (&word, &success) in &r.words {
                vote(2 * success - r.visits, Some(word));
            }
            for (&source, &success) in x.iter().rev().zip(&r.correct) {
                if 2 * success > r.visits {
                    vote(2 * success - r.visits, self.translation(source));
                }
            }
        }
        candidate
    }
}
