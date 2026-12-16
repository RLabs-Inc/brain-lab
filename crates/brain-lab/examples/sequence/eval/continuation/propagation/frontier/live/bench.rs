//! Measure a complete interactive cycle. Rotate the execution order for
//! each lesson. Check traces outside the clock and retain every miss.
use super::{Result, World};
use crate::propagation::{Backend, Session};
use brain_core::sequence::delay::wave::Path;
use serde::Serialize;
use std::time::Instant;

#[derive(Default, Serialize)]
struct Transfers {
    shared_capacity: usize,
    written: usize,
    relocated: usize,
    growth_events: usize,
    local: usize,
}

#[derive(Default)]
struct Sample {
    times: Vec<u128>,
    transfers: Option<Transfers>,
}

#[derive(Serialize)]
struct Cost {
    median_ns: u128,
    p95_ns: u128,
    mean_ns: u128,
    #[serde(skip_serializing_if = "Option::is_none")]
    transfers: Option<Transfers>,
}

impl Sample {
    fn summarize(mut self) -> Cost {
        self.times.sort_unstable();
        let n = self.times.len();
        Cost {
            median_ns: self.times[n / 2],
            p95_ns: self.times[(95 * n).div_ceil(100) - 1],
            mean_ns: self.times.iter().sum::<u128>() / n as u128,
            transfers: self.transfers,
        }
    }
    fn account(&mut self, _session: &Session) {
        #[cfg(all(target_os = "macos", feature = "metal"))]
        if let Some(cost) = _session.device_cost() {
            let t = self.transfers.get_or_insert_with(Default::default);
            t.written += cost.written;
            t.relocated += cost.relocated;
            t.growth_events += usize::from(cost.relocated > 0);
            t.shared_capacity = t.shared_capacity.max(cost.allocated);
            t.local += usize::from(cost.relocated == 0 && cost.update.topology_words == 0);
        }
    }
}

pub(super) fn measure(w: &World, json: bool) -> Result<()> {
    let methods = [
        Backend::Reference,
        Backend::Packet,
        Backend::Live,
        #[cfg(all(target_os = "macos", feature = "metal"))]
        Backend::Metal,
        #[cfg(all(target_os = "macos", feature = "metal"))]
        Backend::MetalLive,
    ];
    let mut sessions = vec![];
    let mut setup = vec![];
    for m in methods {
        let begin = Instant::now();
        sessions.push(Session::new(m, Path::Intact, true)?);
        setup.push(begin.elapsed().as_nanos());
    }
    for (phase, teacher) in [0, 1, 1].into_iter().enumerate() {
        let mut samples: Vec<_> = methods.iter().map(|_| Sample::default()).collect();
        for (i, l) in w.lessons.iter().enumerate() {
            let mut events = l.prompt.to_vec();
            events.extend(&l.replies[teacher]);
            events.push(w.stop);
            let mut expected = None;
            for j in 0..methods.len() {
                let k = (i + j) % methods.len();
                let session = &mut sessions[k];
                let start = Instant::now();
                session.learn(&events)?;
                let trace = session.answer(&l.prompt)?;
                samples[k].times.push(start.elapsed().as_nanos());
                samples[k].account(session);
                let actual = (trace.premature, trace.output);
                if *expected.get_or_insert(actual) != actual {
                    return Err(
                        format!("Cycle {i} of phase {phase} differed across backends").into(),
                    );
                }
            }
        }
        for (i, sample) in samples.into_iter().enumerate() {
            let method = format!("{:?}", methods[i]);
            let score = sample.summarize();
            if json {
                println!(
                    "{}",
                    serde_json::json!({"method":method,"phase":phase,"startup_ns":setup[i],"cost":score})
                );
            } else {
                println!("Phase {phase} · {method:10} · teach and query median {:.1} µs · p95 {:.1} µs · mean {:.1} µs",
                    score.median_ns as f64/1000.,score.p95_ns as f64/1000.,score.mean_ns as f64/1000.);
            }
        }
    }
    Ok(())
}
