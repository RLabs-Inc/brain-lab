//! Share event associations across time. Delayed detectors learn which
//! earlier population to project, alongside ordinary direct motor contacts.
//! A population is an exact sparse code. All targets come from observation.
use super::{active, Axons, Contacts, Frame, Tap, CHANNELS, WINDOW};
use std::{cmp::Ordering, collections::BTreeMap};

/// Causal interventions at prediction time only.
#[derive(Clone, Copy, Default)]
pub enum Cut {
    #[default]
    None,
    Gates,
    Associations,
}

/// Extra eligibility for one uniquely selected source, decided before feedback.
#[derive(Clone, Copy, Default)]
pub enum Credit {
    #[default]
    Uniform,
    Selected,
    /// Negative control. Move eligibility one position further into the past.
    Shifted,
}

#[derive(Default)]
struct Drives {
    direct: i32,
    output: Option<Frame>,
    gates: [i32; WINDOW],
}

impl Drives {
    fn source(&self, prior: &[Frame], rule: Credit) -> Option<Frame> {
        let width = prior.len().min(WINDOW);
        let available = &self.gates[..width];
        let best = *available.iter().max()?;
        if best <= self.direct {
            return None;
        }
        let mut winners = available.iter().enumerate().filter(|(_, w)| **w == best);
        let (i, _) = winners.next()?;
        if winners.next().is_some() {
            return None;
        }
        let slot = match rule {
            Credit::Uniform => return None,
            Credit::Selected => i,
            Credit::Shifted => (i + 1) % width,
        };
        Some(prior[prior.len() - 1 - slot])
    }
}

#[derive(Clone, Default)]
struct Population {
    observed: u32,
    links: BTreeMap<Frame, u32>,
}

#[derive(Clone)]
struct Control {
    literal: Axons,
    gates: [i32; WINDOW],
}

/// Each population receives one ordinary update per event, even if repeated
/// in the window. The optional extra credit can mark only one population.
#[derive(Clone, Default)]
pub struct Relay {
    credit: Credit,
    populations: BTreeMap<Frame, Population>,
    pairs: bool,
    controls: BTreeMap<Contacts, Control>,
}

fn taps(prior: &[Frame]) -> impl Iterator<Item = Tap> + '_ {
    prior
        .iter()
        .rev()
        .take(WINDOW)
        .enumerate()
        .map(|(i, &pattern)| Tap {
            delay: i as u8 + 1,
            pattern,
        })
}

impl Relay {
    pub fn with_credit(credit: Credit) -> Self {
        Self {
            credit,
            ..Self::default()
        }
    }

    /// Also recruit control cells excited by two delays jointly.
    pub fn with_pairs(mut self) -> Self {
        self.pairs = true;
        self
    }

    fn drives(&self, prior: &[Frame]) -> Drives {
        let mut d = Drives::default();
        active(prior, self.pairs, |input| {
            let Some(control) = self.controls.get(&input) else {
                return;
            };
            if let Some((strength, pattern)) = control.literal.response() {
                if strength > d.direct {
                    d.direct = strength;
                    d.output = Some(pattern);
                } else if strength == d.direct && d.output != Some(pattern) {
                    d.output = None;
                }
            }
            for (drive, &gate) in d.gates.iter_mut().zip(&control.gates) {
                *drive = (*drive).max(gate);
            }
        });
        d
    }

    pub fn recruited(&self) -> usize {
        self.populations.len() + self.controls.len()
    }

    /// Compare count^2 / exposure by exact cross multiplication. Each
    /// product has at most 96 bits, and only observed targets have contacts.
    fn project(&self, source: Frame) -> Option<Frame> {
        let mut best = (0u128, 1u128);
        let mut winner = None;
        for (&target, &count) in &self.populations.get(&source)?.links {
            let numerator = u128::from(count).pow(2);
            let denominator = u128::from(self.populations[&target].observed);
            match (numerator * best.1).cmp(&(best.0 * denominator)) {
                Ordering::Greater => {
                    best = (numerator, denominator);
                    winner = Some(target);
                }
                Ordering::Equal => winner = None,
                Ordering::Less => {}
            }
        }
        winner
    }

    pub fn predict(&self, prior: &[Frame]) -> Option<Frame> {
        self.intervene(prior, Cut::None)
    }

    /// A winning gate with a missing or ambiguous projection produces
    /// silence. No runner-up can fill in a missing association.
    pub fn intervene(&self, prior: &[Frame], cut: Cut) -> Option<Frame> {
        let Drives {
            direct: mut best,
            output: mut response,
            gates,
        } = self.drives(prior);
        if matches!(cut, Cut::Gates) {
            return response;
        }
        for (tap, strength) in taps(prior).zip(gates) {
            if strength <= 0 || strength < best {
                continue;
            }
            let projection = if matches!(cut, Cut::Associations) {
                None
            } else {
                self.project(tap.pattern)
            };
            if strength > best {
                best = strength;
                response = projection;
            } else if response != projection {
                response = None;
            }
        }
        response
    }

    /// First evaluate existing associations, then teach the timing and
    /// literal pathways, and only then let the new event alter associations.
    pub fn observe(&mut self, prior: &[Frame], next: Frame) {
        let marked = match self.credit {
            Credit::Uniform => None,
            rule => self.drives(prior).source(prior, rule),
        };
        let mut credit = [false; WINDOW];
        for (slot, tap) in credit.iter_mut().zip(taps(prior)) {
            *slot = self.project(tap.pattern) == Some(next);
        }
        active(prior, self.pairs, |input| {
            let control = self.controls.entry(input).or_insert_with(|| Control {
                literal: Axons([0; CHANNELS]),
                gates: [0; WINDOW],
            });
            control.literal.reinforce(next);
            for (weight, hit) in control.gates.iter_mut().zip(credit) {
                *weight = weight.saturating_add(if hit { 1 } else { -1 });
            }
        });

        let post = self.populations.entry(next).or_default();
        post.observed = post.observed.saturating_add(1);
        let window = &prior[prior.len().saturating_sub(WINDOW)..];
        for (i, &source) in window.iter().enumerate() {
            if window[..i].contains(&source) {
                continue;
            }
            let pre = self.populations.entry(source).or_default();
            let count = pre.links.entry(next).or_default();
            *count = count.saturating_add(1 + u32::from(marked == Some(source)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn frame(start: u8) -> Frame {
        Frame::new(std::array::from_fn(|i| start + i as u8)).unwrap()
    }

    #[test]
    fn same_observation_cannot_credit_its_own_route() {
        let mut n = Relay::default();
        let [x, y] = [0, 25].map(frame);
        n.observe(&[x], y);
        let tap = Tap {
            delay: 1,
            pattern: x,
        };
        assert_eq!(n.controls[&Contacts(tap, None)].gates[0], -1);
        assert_eq!(n.project(x), Some(y));
        n.observe(&[x], y);
        assert_eq!(n.controls[&Contacts(tap, None)].gates[0], 0);
    }

    #[test]
    fn competing_projections_tie_and_common_outputs_are_discounted() {
        let mut n = Relay::default();
        let [x, y, z] = [0, 25, 50].map(frame);
        n.observe(&[x, x], y);
        n.observe(&[x], z);
        assert_eq!(n.project(x), None);
        n.observe(&[], z);
        assert_eq!(n.project(x), Some(y));
        assert_eq!(n.populations[&x].links[&y], 1);
    }

    #[test]
    fn mark_precedes_feedback_and_requires_a_unique_winner() {
        let [x, y, z] = [0, 20, 40].map(frame);
        let prior = [x, y, z];
        let mut d = Drives::default();
        assert_eq!(d.source(&[], Credit::Selected), None);
        d.gates[2] = 2;
        assert_eq!(d.source(&prior, Credit::Selected), Some(x));
        assert_eq!(d.source(&prior, Credit::Shifted), Some(z));
        d.direct = 2;
        assert_eq!(d.source(&prior, Credit::Selected), None);
        d.gates[1] = 3;
        d.gates[2] = 3;
        assert_eq!(d.source(&prior, Credit::Selected), None);
    }

    #[test]
    fn extra_credit_changes_one_link_but_never_the_exposure_count() {
        let [x, y, z] = [0, 20, 40].map(frame);
        for (rule, weights) in [
            (Credit::Uniform, [1, 1]),
            (Credit::Selected, [2, 1]),
            (Credit::Shifted, [1, 2]),
        ] {
            let mut n = Relay::with_credit(rule);
            let mut gates = [0; WINDOW];
            gates[1] = 1;
            n.controls.insert(
                Contacts(
                    Tap {
                        delay: 1,
                        pattern: y,
                    },
                    None,
                ),
                Control {
                    literal: Axons([0; CHANNELS]),
                    gates,
                },
            );
            n.observe(&[x, y], z);
            assert_eq!([x, y].map(|e| n.populations[&e].links[&z]), weights);
            assert_eq!(n.populations[&z].observed, 1);
        }
    }

    #[test]
    fn paired_controllers_share_the_same_associations() {
        let [x, y, z] = [0, 20, 40].map(frame);
        let mut a = Relay::default();
        let mut b = Relay::default().with_pairs();
        for n in [&mut a, &mut b] {
            n.observe(&[x, y], z);
        }
        assert_eq!(a.controls.len(), 2);
        assert_eq!(b.controls.len(), 3);
        assert_eq!(a.project(x), b.project(x));
        assert_eq!(b.populations[&x].links[&z], 1);
    }

    #[test]
    fn no_activity_outside_the_window_or_from_a_query() {
        let mut n = Relay::default();
        let mut history = vec![frame(0); WINDOW + 1];
        history[0] = frame(30);
        n.observe(&history, frame(60));
        assert!(n.project(frame(30)).is_none());
        let size = n.recruited();
        assert_eq!(n.predict(&[frame(90)]), None);
        assert_eq!(n.recruited(), size);
    }
}
