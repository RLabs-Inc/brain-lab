//! A separate prequential test. The last event is special only to this scorer.
use super::{Frame, Result, Score, SequenceMemory, World};
use brain_core::sequence::State;
use std::collections::BTreeMap;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Method {
    Recurrent,
    Prefix,
    Last,
    Frozen,
}
use Method::*;

struct Stream {
    method: Method,
    memory: SequenceMemory,
    table: BTreeMap<Vec<Frame>, Frame>,
}

#[derive(Default)]
struct Pass {
    prompt: Score,
    outcome: Score,
}

impl Stream {
    fn new(method: Method) -> Self {
        Self {
            method,
            memory: SequenceMemory::default(),
            table: BTreeMap::new(),
        }
    }

    /// Every word follows the same path. Only the explicit baselines have
    /// a word history. The circuit sees one event at a time and its own state.
    fn line(
        &mut self,
        events: impl Iterator<Item = Frame>,
        learn: bool,
    ) -> Result<Vec<(Option<Frame>, Frame)>> {
        let mut previous = Vec::new();
        let mut state = State::default();
        let mut forecasts = Vec::new();
        for event in events {
            let guess = match self.method {
                Recurrent | Frozen => self.memory.response(&state),
                Prefix | Last => self.table.get(&previous).copied(),
            };
            forecasts.push((guess, event));
            match self.method {
                Recurrent if learn => self.memory.observe(&mut state, event)?,
                Recurrent | Frozen => self.memory.step(&mut state, event),
                Prefix | Last => {
                    if learn && !previous.is_empty() {
                        self.table.insert(previous.clone(), event);
                    }
                    if self.method == Last {
                        previous.clear();
                    }
                    previous.push(event);
                }
            }
        }
        Ok(forecasts)
    }

    fn pass(&mut self, w: &World, learn: bool, stats: &mut Pass) -> Result<()> {
        for &i in &w.order {
            let c = &w.cases[i];
            let mut guesses = self.line(c.turn.iter().copied().chain([c.target]), learn)?;
            assert_eq!(guesses[0].0, None);
            let (guess, observed) = guesses.pop().unwrap();
            stats.outcome.add(guess, observed);
            for (guess, observed) in guesses {
                stats.prompt.add(guess, observed);
            }
        }
        Ok(())
    }

    fn query(&self, events: &[Frame]) -> Option<Frame> {
        match self.method {
            Recurrent | Frozen => self.memory.predict(events),
            Prefix => self.table.get(events).copied(),
            Last => self.table.get(&events[events.len() - 1..]).copied(),
        }
    }
}

#[test]
fn next_event_forecasts_on_fresh_worlds() -> Result<()> {
    for method in [Recurrent, Prefix, Last, Frozen] {
        let mut first = Pass::default();
        let mut second = Pass::default();
        let mut alternating = Score::default();
        let mut unsupported = 0;
        for seed in 92001..=92032 {
            let w = World::new(seed);
            let mut stream = Stream::new(method);
            stream.pass(&w, true, &mut first)?;
            let snapshot = stream.memory.clone();
            stream.pass(&w, false, &mut second)?;
            unsupported += w
                .recombined
                .iter()
                .filter(|x| stream.query(x).is_some())
                .count();
            assert!(snapshot == stream.memory);
            let c = &w.cases[0];
            for y in [w.correction.unwrap(), c.target]
                .into_iter()
                .cycle()
                .take(4)
            {
                let (guess, observed) = stream
                    .line(c.turn.iter().copied().chain([y]), true)?
                    .pop()
                    .unwrap();
                alternating.add(guess, observed);
            }
        }
        println!("{method:?} first prompt {:?}, outcome {:?}; replay prompt {:?}, outcome {:?}; unfamiliar {unsupported}; alternating {:?}",first.prompt,first.outcome,second.prompt,second.outcome,alternating);
        if method == Frozen {
            assert_eq!(second.outcome.abstained, 32 * 22);
        }
        if method == Recurrent {
            assert_eq!(
                first.outcome.correct, 0,
                "a novel outcome should not have been available"
            );
            assert!(second.outcome.correct > first.outcome.correct);
        }
    }
    Ok(())
}
