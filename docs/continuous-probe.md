# What drives the continuous network's output?

On this small repeated sequence, the output depended on direct input → output connections. Removing them silenced the output in **all 300 character windows** across three wirings. The middle neurons kept firing. Increasing only the middle → output weights restored spikes, but accuracy stayed below a constant guess.

## Reproduce on macOS with Metal

```sh
cargo test --offline --locked -p brain-lab --bin brain-lab continuous_micro_probe -- --ignored --nocapture
```

The [diagnostic](../crates/brain-lab/src/continuous/probe.rs) runs the [continuous simulator](../crates/brain-lab/src/continuous.rs) 17 times. It took about 50 seconds on an Apple M1 Max. The test checks controls and sample counts. Scores are observations and can vary with hardware or code changes.

Each run starts from a fresh network with 120 input, 600 middle and 120 output neurons. There are 504,000 initial synapses, or 600 per neuron on average. All conditions for a seed use the same initial wiring. Seeds are spaced widely because the [connectivity kernel](../crates/brain-gpu/shaders/init/init.metal) hashes the sum of slot index and seed. Adjacent seeds shift the same edge list by one slot.

The `micro` stream repeats `xab yac ` including the trailing space. Each character activates its own block of 20 input neurons with current 250 for one tick. The next character is scored after 20 ticks and before its injection. The run lasts 2,000 ticks with sparse dispatch, no structural changes and no resets between characters. Each output block represents a fixed character. Silence and ties count as abstentions and remain in the denominator.

## Measurements

**Full** starts input → middle and input → output weights at 0.9 and all others at 0.05. It applies direct spike-timing-dependent plasticity (STDP) and updates eligibility every tick. Every fifth prediction earns a scalar reward of +1 for correct or −0.5 otherwise, applied to accumulated eligibility with learning rate 0.01.

- **NoReward** moves the first reward deadline past the end of the run.
- **NoDirect** removes input → output connections only.
- **StrongRelay** uses the same cut and raises initial middle → output weights to 0.9.

Every row below has 2,000 input spikes. **After a** counts correct choices on the 25 windows where the same input `a` should predict `b` after `x` or `c` after `y`. Always guessing `b` on those windows scores 13/25. The overall majority baseline is 25/100. **Different** counts choices, including abstentions, that differ from Full at the same position and seed.

| Seed | Condition | Middle spikes | Output spikes | Correct /100 | Abstentions | After a /25 | Different |
|---:|---|---:|---:|---:|---:|---:|---:|
| 42 | Full | 3,288 | 599 | 15 | 1 | 4 | 0 |
| 42 | NoReward | 3,287 | 599 | 15 | 1 | 4 | 0 |
| 42 | NoDirect | 3,286 | 0 | 0 | 100 | 0 | 99 |
| 42 | StrongRelay | 3,291 | 1,791 | 22 | 16 | 3 | 88 |
| 760231251 | Full | 3,281 | 614 | 17 | 1 | 0 | 0 |
| 760231251 | NoReward | 3,283 | 619 | 18 | 1 | 0 | 12 |
| 760231251 | NoDirect | 3,289 | 0 | 0 | 100 | 0 | 99 |
| 760231251 | StrongRelay | 3,274 | 2,053 | 10 | 23 | 1 | 86 |
| 2307080240 | Full | 3,331 | 668 | 25 | 0 | 0 | 0 |
| 2307080240 | NoReward | 3,334 | 668 | 25 | 0 | 0 | 0 |
| 2307080240 | NoDirect | 3,325 | 0 | 0 | 100 | 0 | 100 |
| 2307080240 | StrongRelay | 3,336 | 1,795 | 14 | 24 | 1 | 91 |

### Additional controls at seed 42

| Condition | Change from Full | Input / middle / output spikes | Correct /100 | Abstentions | After a /25 | Different |
|---|---|---:|---:|---:|---:|---:|
| SensoryOnly | Keep only input → middle and input → output | 2000 / 3292 / 598 | 13 | 1 | 2 | 9 |
| Frozen | Disable direct STDP and reward | 2000 / 2981 / 539 | 14 | 12 | 1 | 26 |
| RewardOnly | Disable direct STDP, retain eligibility and reward | 2000 / 2975 / 539 | 14 | 11 | 1 | 25 |
| DefaultWeight | Start every edge at 0.05 | 2000 / 0 / 0 | 0 | 100 | 0 | 99 |
| ZeroInput | Set injected current to zero | 0 / 0 / 0 | 0 | 100 | 0 | 99 |

The diagnostic also counts weights whose final value differs from initialization, including the subsets within the input zone and ending in the output zone. All 10,133 changes under DefaultWeight were within the input zone. NoDirect changed over 100,000 weights per seed and **none ending in the output zone**. RewardOnly changed 127,974 weights and tied Frozen on total correct responses.

Across the three seeds, Full scored 57/300 and NoReward scored 58/300. Reward affected some choices, with no observed accuracy gain here. These are online scores on one repeating stream. They leave open whether the middle activity encodes useful context for a trained readout. A follow-up could train that readout on matched sequences, freeze it, then compare intact and disconnected recurrent pathways on new sequences with identical final inputs.
