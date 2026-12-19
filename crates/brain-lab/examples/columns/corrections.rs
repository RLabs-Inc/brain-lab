//! Post-hoc control for a delay observed during the hardware experiment.
//! Neither the direct table nor the endpoint records feed the circuit.
use super::{
    inputs::{lessons, shuffled, Lesson, Mode, Rows, LEN},
    wiring_name, Result,
};
use brain_core::columns::{Network, Output, Spec, Spikes, COLUMNS, MAX_ROWS, SILENCE};
#[cfg(all(target_os = "macos", feature = "metal"))]
use brain_gpu::columns::{Kernels, Resident, Schedule};
use serde_json::{json, Value};
use std::collections::BTreeMap;

const PAIRS: usize = 1025;

struct Trial<'a> {
    cpu: Network,
    table: BTreeMap<[u8; LEN], u32>,
    #[cfg(all(target_os = "macos", feature = "metal"))]
    gpu: Resident<'a>,
    data: &'a [Lesson],
}

#[derive(Default)]
struct Readout {
    values: Vec<u32>,
    direct: Vec<u32>,
    endpoints: Vec<Spikes>,
}

impl Trial<'_> {
    fn pass(&mut self, order: &[&Lesson], teacher: usize, mode: Mode) -> Result<Readout> {
        let mut out = Readout::default();
        for chunk in order.chunks(MAX_ROWS) {
            let rows = Rows::new(chunk.iter().copied(), teacher, mode);
            let batch = rows.batch();
            let Output { predictions, trace } = self.cpu.run(batch, true);
            #[cfg(all(target_os = "macos", feature = "metal"))]
            {
                let (device, _) = self.gpu.run(Schedule::Eight, batch, true)?;
                if device.predictions != predictions || device.trace != trace {
                    return Err("Metal correction predictions or spike IDs differ".into());
                }
            }
            out.values.extend(predictions);
            out.endpoints
                .extend(trace.as_chunks::<LEN>().0.iter().map(|x| x[LEN - 1]));
            for (i, &key) in batch.bytes().as_chunks::<LEN>().0.iter().enumerate() {
                out.direct.push(*self.table.get(&key).unwrap_or(&SILENCE));
                if let Some(targets) = batch.labels() {
                    self.table.insert(key, targets[i].into());
                }
            }
        }
        Ok(out)
    }

    fn teach(&mut self, round: usize, seed: u32, changed: &[Lesson]) -> Result<Value> {
        let teacher = usize::from(round >= 2);
        let items = if teacher == 0 { self.data } else { changed };
        let order = shuffled(items, seed.wrapping_add(round as u32));
        let out = self.pass(&order, teacher, Mode::Teach)?;
        Ok(json!({"teacher": teacher, "rows": order.len(),
            "hits": hits(&out.values, &order, teacher), "silent": silent(&out.values),
            "table_hits": hits(&out.direct, &order, teacher)}))
    }
}

fn hits(predictions: &[u32], items: &[&Lesson], teacher: usize) -> usize {
    predictions
        .iter()
        .zip(items)
        .filter(|(p, x)| **p == u32::from(x.y[teacher]))
        .count()
}

fn silent(values: &[u32]) -> usize {
    values.iter().filter(|&&p| p == SILENCE).count()
}

// Read only the motor byte and strength. Empty contacts have zeroed bytes.
fn expected_motor([a, b]: [u8; 2], round: usize) -> u32 {
    match round {
        0 | 1 => ((2 - round as u32) << 8) | u32::from(a),
        2 => 0,
        3 | 4 => ((round as u32 - 2) << 8) | u32::from(b),
        _ => unreachable!(),
    }
}

#[derive(Default)]
struct Endpoints {
    original: Vec<Spikes>,
    eligible: Vec<u32>,
    moved: usize,
    deviated: usize,
}

impl Endpoints {
    fn check(
        &mut self,
        round: usize,
        cpu: &Network,
        current: &[Spikes],
        changed: &[Lesson],
    ) -> Value {
        let width = cpu.cells().len() / COLUMNS;
        if round == 0 {
            self.original = current.to_vec();
            self.eligible = vec![0; current.len()];
        }
        let mut same = 0;
        for (i, row) in current.iter().enumerate() {
            let expected = expected_motor(changed[i].y, round);
            for (column, &local) in row.iter().enumerate() {
                let bit = 1u32 << column;
                let present = (local as usize) < width;
                let retained = present && self.original[i][column] == local;
                same += usize::from(retained);
                if round > 0 && self.eligible[i] & bit == 0 {
                    continue;
                }
                if !retained {
                    if round > 0 {
                        self.moved += 1;
                    }
                } else if cpu.cells()[column * width + local as usize][1] & 1023 == expected {
                    self.eligible[i] |= bit;
                    continue;
                } else if round > 0 {
                    self.deviated += 1;
                }
                self.eligible[i] &= !bit;
            }
        }
        let following: u32 = self.eligible.iter().map(|mask| mask.count_ones()).sum();
        json!({"same_active":same, "following":following,
            "lost_endpoint":self.moved, "other_motor":self.deviated})
    }
}

pub(super) fn verify(
    spec: Spec,
    #[cfg(all(target_os = "macos", feature = "metal"))] kernels: &Kernels,
) -> Result<Value> {
    let data = lessons(spec.seed, PAIRS);
    let changed: Vec<_> = data.iter().step_by(2).cloned().collect();
    let selected: Vec<_> = changed.iter().collect();
    let untouched: Vec<_> = data.iter().skip(1).step_by(2).collect();
    let all: Vec<_> = data.iter().collect();
    let mut trial = Trial {
        cpu: Network::new(spec),
        table: BTreeMap::new(),
        #[cfg(all(target_os = "macos", feature = "metal"))]
        gpu: kernels.allocate(spec)?,
        data: &data,
    };
    let mut stream = vec![];
    let mut probes = vec![];
    let mut contacts = Endpoints::default();
    let mut initially_correct = vec![false; PAIRS];
    for pass in 0..6 {
        stream.push(trial.teach(pass, spec.seed, &changed)?);
        if pass == 0 {
            continue;
        }
        let round = pass - 1;
        let a = trial.pass(&selected, 1, Mode::Replay)?;
        let b = trial.pass(&untouched, 0, Mode::Replay)?;
        let unknown = trial.pass(&all, 0, Mode::Novel)?;
        #[cfg(all(target_os = "macos", feature = "metal"))]
        if trial.gpu.cells() != trial.cpu.cells() {
            return Err(format!("Metal population mismatch after {round} corrections").into());
        }
        let mut retained = 0;
        let mut both = 0;
        for (i, &answer) in b.values.iter().enumerate() {
            let hit = answer == u32::from(untouched[i].y[0]);
            if round == 0 {
                initially_correct[i] = hit;
            }
            retained += usize::from(initially_correct[i] && hit);
            both += usize::from(hit && a.values[i] == u32::from(changed[i].y[1]));
        }
        probes.push(json!({
            "untouched_retained":retained, "new_and_untouched":both,
            "round":round,
            "old":hits(&a.values,&selected,0), "new":hits(&a.values,&selected,1),
            "silent":silent(&a.values), "untouched":hits(&b.values,&untouched,0),
            "unfamiliar_silent":silent(&unknown.values),
            "table_new":hits(&a.direct,&selected,1), "table_old":hits(&a.direct,&selected,0),
            "table_untouched":hits(&b.direct,&untouched,0),
            "table_unfamiliar_silent":silent(&unknown.direct),
            "endpoints":contacts.check(round,&trial.cpu,&a.endpoints,&changed)
        }));
    }
    Ok(
        json!({"cells":spec.cells(),"seed":spec.seed,"wiring":wiring_name(spec),
        "pairs":PAIRS,"before_feedback":stream,"frozen":probes}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contact_history_counts_only_the_first_departure() {
        let mut test = Endpoints {
            original: vec![[0; COLUMNS]],
            eligible: vec![3],
            ..Default::default()
        };
        let net = Network::new(Spec::new(4096, 42, brain_core::columns::Wiring::Fixed).unwrap());
        let mut row = [0; COLUMNS];
        row[0] = 1;
        let items = lessons(42, 1);
        for round in 1..=4 {
            test.check(round, &net, &[row], &items);
            assert_eq!((test.moved, test.deviated, test.eligible[0]), (1, 1, 0));
        }
    }
}
