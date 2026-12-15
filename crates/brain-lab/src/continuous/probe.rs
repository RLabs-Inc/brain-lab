//! Matched controls for the continuous micro experiment. See docs/continuous-probe.md.
use super::*;

const TICKS: u64 = 2_000;
const INPUT_WEIGHT: f32 = 0.9;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Condition {
    Full,
    NoReward,
    NoDirect,
    StrongRelay,
    SensoryOnly,
    Frozen,
    RewardOnly,
    DefaultWeight,
    ZeroInput,
}

struct Probe {
    condition: Condition,
    initial: Vec<f32>,
    choices: Vec<Option<char>>,
    after_a: (usize, usize),
    changed: usize,
    input_to_input: usize,
    into_output: usize,
}

impl RunProbe for Probe {
    fn prepare(&mut self, brain: &mut ContinuousBrain) {
        use Condition::*;
        let active = brain.active.as_mut_slice();
        let weights = brain.weights.as_mut_slice();
        for i in 0..brain.synapse_count {
            let pre = brain.pre_indices.get(i) as usize;
            let post = brain.post_indices.get(i) as usize;
            let from_input = brain.input_zone.contains(&pre);
            let to_output = brain.output_zone.contains(&post);
            match self.condition {
                NoDirect | StrongRelay if from_input && to_output => active[i] = 0,
                StrongRelay if brain.network_zone.contains(&pre) && to_output => {
                    weights[i] = INPUT_WEIGHT;
                }
                SensoryOnly if !from_input || brain.input_zone.contains(&post) => active[i] = 0,
                _ => {}
            }
        }
        self.initial = weights[..brain.synapse_count].to_vec();
        brain.invalidate_sparse();
    }

    fn direct_stdp(&self) -> bool {
        !matches!(self.condition, Condition::Frozen | Condition::RewardOnly)
    }

    fn prediction(&mut self, input: char, expected: char, choice: Option<char>) {
        self.choices.push(choice);
        if input == 'a' {
            self.after_a.0 += usize::from(choice == Some(expected));
            self.after_a.1 += 1;
        }
    }

    fn finish(&mut self, brain: &ContinuousBrain) {
        for (i, &weight) in self.initial.iter().enumerate() {
            if brain.weights.get(i) == weight {
                continue;
            }
            assert_ne!(brain.active.get(i), 0, "disconnected slot changed");
            let pre = brain.pre_indices.get(i) as usize;
            let post = brain.post_indices.get(i) as usize;
            self.changed += 1;
            self.input_to_input +=
                usize::from(brain.input_zone.contains(&pre) && brain.input_zone.contains(&post));
            self.into_output += usize::from(brain.output_zone.contains(&post));
        }
    }
}

#[test]
#[ignore = "Metal diagnostic, run explicitly with --ignored --nocapture"]
fn continuous_micro_probe() -> Result<(), Box<dyn std::error::Error>> {
    use Condition::*;
    let mut device = GpuDevice::new()?;
    let kernels = KernelRegistry::new(&mut device)?;
    println!("seed condition input middle output correct abstain after_a disagree changed input_to_input into_output");
    // Space the raw seeds apart. Adjacent seeds shift the connectivity hash by one slot.
    for seed in [42, 760_231_251, 2_307_080_240] {
        let mut baseline = Vec::new();
        let mut conditions = vec![Full, NoReward, NoDirect, StrongRelay];
        if seed == 42 {
            conditions.extend([SensoryOnly, Frozen, RewardOnly, DefaultWeight, ZeroInput]);
        }
        for condition in conditions {
            let reward = !matches!(condition, NoReward | Frozen);
            let config = ContinuousConfig {
                text: brain_tasks::TextPreset::Micro.expanded_text(),
                input_size: 120,
                network_size: 600,
                output_size: 120,
                cpn: 600,
                injection_interval: 20,
                observe_interval: 400,
                reward_interval: if reward { 100 } else { TICKS + 1 },
                max_ticks: Some(TICKS),
                input_weight: (condition != DefaultWeight).then_some(INPUT_WEIGHT),
                injection_current: if condition == ZeroInput { 0.0 } else { 250.0 },
                seed,
                ..Default::default()
            };
            let mut probe = Probe {
                condition,
                initial: Vec::new(),
                choices: Vec::new(),
                after_a: (0, 0),
                changed: 0,
                input_to_input: 0,
                into_output: 0,
            };
            let run = objc::rc::autoreleasepool(|| {
                run_with_probe(&device, &kernels, &config, &mut probe)
            })?;
            assert_eq!(run.total_predictions, 100);
            assert_eq!(run.reward_applications, if reward { 20 } else { 0 });
            assert_eq!(probe.choices.len(), 100);
            assert_eq!(probe.after_a.1, 25);
            if condition == Full {
                baseline.clone_from(&probe.choices);
            }
            if condition == Frozen {
                assert_eq!(probe.changed, 0);
            }
            if condition == ZeroInput {
                assert_eq!(run.total_zone_spikes, [0; 3]);
                assert_eq!(run.total_abstentions, 100);
            }
            let disagree = baseline
                .iter()
                .zip(&probe.choices)
                .filter(|(a, b)| a != b)
                .count();
            let [input, middle, output] = run.total_zone_spikes;
            println!(
                "{seed} {condition:?} {input} {middle} {output} {} {} {} {disagree} {} {} {}",
                run.total_correct,
                run.total_abstentions,
                probe.after_a.0,
                probe.changed,
                probe.input_to_input,
                probe.into_output
            );
        }
    }
    Ok(())
}
