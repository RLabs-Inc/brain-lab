//! Counterfactual for the loss of untouched neighbors. Changing a motor
//! target must leave all upstream spike decisions identical in this circuit.
#[path = "../examples/columns/inputs.rs"]
mod inputs;

use brain_core::columns::{Network, Spec, Wiring, MAX_ROWS};
use inputs::{lessons, shuffled, Lesson, Mode, Rows};

fn paired_pass(
    nets: &mut [Network; 2],
    rows: &[&Lesson],
    mode: Mode,
    switch: bool,
) -> Vec<[u32; 2]> {
    let mut readings = Vec::with_capacity(rows.len());
    for chunk in rows.chunks(MAX_ROWS) {
        let same = Rows::new(chunk.iter().copied(), 0, mode);
        let other = Rows::new(chunk.iter().copied(), usize::from(switch), mode);
        assert_eq!(same.bytes, other.bytes);
        let a = nets[0].run(same.batch(), true);
        let b = nets[1].run(other.batch(), true);
        assert!(a.trace == b.trace, "A motor label changed a hidden spike");
        if !switch && matches!(mode, Mode::Teach) {
            assert_eq!(a.predictions, b.predictions);
        }
        readings.extend(
            a.predictions
                .into_iter()
                .zip(b.predictions)
                .map(|(a, b)| [a, b]),
        );
    }
    readings
}

#[test]
fn motor_labels_preserve_hidden_paths_during_repeated_practice() {
    for seed in 118001..=118003 {
        let data = lessons(seed, 1025);
        let selected: Vec<_> = data.iter().step_by(2).cloned().collect();
        let untouched: Vec<_> = data.iter().skip(1).step_by(2).collect();
        let all: Vec<_> = data.iter().collect();
        for wiring in [Wiring::Plastic, Wiring::Fixed] {
            let spec = Spec::new(1 << 20, seed, wiring).unwrap();
            let mut nets = [Network::new(spec), Network::new(spec)];
            let mut acquired = vec![false; untouched.len()];
            let mut retained = [[0usize; 4]; 5];
            for pass in 0..6 {
                let switch = pass >= 2;
                let items = if switch { &selected } else { &data };
                let order = shuffled(items, seed + pass as u32);
                paired_pass(&mut nets, &order, Mode::Teach, switch);
                if pass == 0 {
                    continue;
                }
                let probes = paired_pass(&mut nets, &all, Mode::Replay, false);
                paired_pass(&mut nets, &all, Mode::Novel, false);
                for (i, pair) in probes.as_chunks::<2>().0.iter().enumerate() {
                    let expected = u32::from(untouched[i].y[0]);
                    let [same, changed] = pair[1].map(|byte| byte == expected);
                    if pass == 1 {
                        assert_eq!(pair[1][0], pair[1][1]);
                        acquired[i] = same;
                    }
                    if acquired[i] {
                        retained[pass - 1][2 * usize::from(same) + usize::from(changed)] += 1;
                    }
                }
                for (a, b) in nets[0].cells().iter().zip(nets[1].cells()) {
                    assert_eq!(a[0], b[0]);
                    assert_eq!(a[1] & !1023, b[1] & !1023);
                }
            }
            // Columns in each checkpoint: neither, change only, repeat only, both.
            println!("{seed} {wiring:?} {retained:?}");
        }
    }
}
