# Can a small spiking circuit learn which cue came first?

## Design recorded before running

An alternative to adding more mechanisms to the large simulator. We start with one question. Can two choices made by a circuit follow experience, when either cue alone is useless and the two orders use exactly the same spikes?

**Boundary.** The circuit receives one sensory pulse at a time. There is no word parser, sequence window, cue ID, answer vocabulary, ordered-pair address or direct sensory-to-motor connection. Reset between episodes. Within an episode only the hidden neurons' state can carry the first pulse into the response to the second. Drive the motor layer at that response time. It is the experimenter who knows when to ask.

The reference implementation runs on the CPU. Use 180 sensory channels, 20 active per symbol, random fixed excitatory and inhibitory input connections, leaky threshold neurons and two competing motor cells. Compare 540 and 4,096 hidden cells. Only the hidden-to-motor synapses learn. No recurrent connections are needed for this hypothesis. During training force a random exploratory action after each second pulse. A scalar reward of +1 or −1 arrives afterward. It can change only connections that joined active hidden cells to that action. In a binary task, knowing the action and whether it succeeded reveals the answer. This is strong supervision.

## Test

- Assign five random patterns to five positions around a ring. The evaluator alone knows which way around the ring each response means. From any starting position the next two positions get one answer and the other two the opposite. Present all 20 directed pairs once, in random order, with one quiet tick between pulses. Each pattern appears equally often with each answer in either slot.
- Transfer **only the learned motor weights** to a clean circuit with identical sensory wiring. No feedback during tests. Count an unordered pair only when both orders are correct. Count ties, weak evidence and silence as misses. Report exact answers and abstentions too.
- Repeat training from scratch with just the triangle 0 → 1 → 3 → 0 reversed, including the reverse directions. The individual-cue balance is unchanged. Count changed and retained pairs only if both orders work under both teachers.
- Test the same associations at the training delay, with zero and three quiet ticks, and with one active sensory channel replaced per symbol. Perturbations stay fixed within a test block. These probes test sensitivity to timing and noise. There are **no unseen labeled pairs** here.
- Include frozen synapses, feedback shifted by one trial, and clearing the hidden state after the first pulse. Count answers to a separate set of 20 pairs built entirely from five new symbols. The teacher provides no basis for choosing either response on these.
- An exact ordered-pair table can get 10/10 on the original input and abstain on unknown pairs. A constant or orderless rule gets 0/10. A one-cue classifier can get at most 3/10. For an additive score `f(first) + g(second) + b`, getting both directions right requires ranking the endpoints by `f − g`. In any ranking the top has two incoming edges and the bottom has two outgoing edges. At most one is shared. At least three edges must fail, leaving at most 7/10.

Use development seeds 42–44. Report **how many blocks reach 8/10** to clear the additive bound, even on disappointing runs. Treat false answers on new symbols and failures under a changed teacher as separate limitations. Preserve the first results before changing anything. A pass would show order-sensitive recall on this task. It could not establish a language skill, a need for recurrence or superiority to a lookup table.

## First run

Debug CPU, locked dependencies, Rust 1.100.1. Each cell in the last five columns counts complete reversal pairs out of ten. The short, long and noise columns use the first teacher's weights.

| Seed | Hidden cells | Original | Other teacher | Short | Long | Noise |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 540 | 6 | 8 | 1 | 2 | 0 |
| 43 | 540 | 4 | 8 | 0 | 0 | 0 |
| 44 | 540 | 3 | 4 | 0 | 1 | 1 |
| 42 | 4,096 | 10 | 9 | 0 | 1 | 0 |
| 43 | 4,096 | 8 | 6 | 0 | 1 | 0 |
| 44 | 4,096 | 7 | 7 | 0 | 0 | 0 |

For the first teacher, 2/3 large circuits and 0/3 small circuits cleared the additive bound. At the larger size, only 6/9 changed pairs and 13/21 retained pairs passed under **both** teachers. Frozen and cleared-state circuits scored zero pairs. Shifting feedback gave 7/30 at each size. The small circuits answered 1/60 unfamiliar prompts, the large ones 0/60. Neither size handled timing changes or noise well.

**Next diagnostic, specified after seeing those failures.** Keep training and the original response rule fixed. Also score the same motor currents with no minimum margin, keeping silence and ties as abstentions. Repeat both conditions on seeds 2001–2020. Count false responses to unfamiliar symbols as well as recovered pairs. Weak signals may still carry information, but a lower threshold may also force guesses.

## Did the circuit lose the information?

For seeds **2001–2020**, the 4,096-cell circuit made the correct choice on 352/400 familiar prompts, with 48 abstentions. Under the original margin it cleared 8/10 pairs on 13/20 runs. At the lower margin it cleared that bound in all 20 runs. A strict threshold masked substantial information.

| 4,096 hidden cells | Original rule | Direction alone |
| --- | ---: | ---: |
| Original pairs / 200 | 156 | 200 |
| Other teacher / 200 | 140 | 200 |
| Shift feedback / 200 | 33 | 41 |
| Frozen / 200 | 0 | 0 |
| Clear voltage between cues / 200 | 0 | 49 |
| Short gap / 200 | 2 | 189 |
| Long gap / 200 | 12 | 191 |
| One changed input cell / 200 | 1 | 187 |
| **Answers to unfamiliar inputs / 400** ↓ | **0** | **381** |

The smaller circuit recovered 182/200 original pairs from 91/200, with unfamiliar answers rising from 43 to 362. Knowing which motor has the stronger signal is a poor way to decide **whether** to answer. These are repeated measurements on the same circuits, with interdependent pairs.

## Next control, set before testing on seeds 3001–3020

Separate evidence that the activity is familiar from evidence for a direction. Give each hidden neuron a single bit recording whether it previously took part in a reinforced action. Let p be the fraction of all hidden neurons with that bit. Require more than halfway from p to complete coverage among the currently firing neurons, then use the motor direction. This is a hand-designed gate. It has no access to the input, target, number of words, cue history or teacher's table. It will fail as exposure saturates.

Repeat all comparisons on the new seeds with no threshold search. Also challenge it with one unfamiliar cue in either slot and two copies of a familiar cue. None has a taught answer. Report responses separately. Require improved timing and perturbation tolerance **without increasing unfamiliar answers** before recommending a change to the default rule.

## A familiar last cue fooled the gate

The new diagnostic retained all 200 reversal pairs at 4,096 cells over seeds 3001–3020. Replacing **both** cues with unfamiliar ones gave zero answers. Replacing **only the first** was a very different story. It produced an unsupported answer 392 times out of 400. Even a repeated familiar cue, a combination the teacher never showed, was usually accepted.

| 4,096 cells, same learned weights | Original margin | Direction alone | Familiarity gate |
| --- | ---: | ---: | ---: |
| Original pairs / 200 | 151 | 200 | 200 |
| Original blocks with ≥8 pairs / 20 | 11 | 20 | 20 |
| Other teacher / 200 | 160 | 200 | 200 |
| Shifted feedback / 200 | 28 | 34 | 34 |
| Frozen / 200 | 0 | 0 | 0 |
| Reset after first pulse / 200 | 0 | 52 | 52 |
| Short gap / 200 | 2 | 189 | 189 |
| Long gap / 200 | 19 | 191 | 191 |
| One changed input cell / 200 | 2 | 183 | 183 |
| **Unsupported replies** ↓ | | | |
| Both new / 400 | 0 | 380 | 0 |
| First new / 400 | 2 | 392 | 392 |
| Second new / 400 | 0 | 385 | 5 |
| Same cue twice / 100 | 0 | 99 | 99 |

At 540 cells the gate delivered 181/200 familiar pairs and 375/400 unsupported replies when only the first cue was new. **Keep the gate experimental.** Detecting familiar cells at response time fails to establish that the whole sequence is familiar. The evidence suggests testing recognition throughout a turn and comparing it with a model that explicitly retains order. The smaller network and the old continuous simulator solve different tasks. Their percentages cannot be ranked against each other.

### Implementation and reproduction

```sh
cargo build --locked -p brain-lab
target/debug/brain-lab circuit-eval --seeds 1
target/debug/brain-lab circuit-eval --seed 2001 --seeds 20 --json
target/debug/brain-lab circuit-eval --seed 3001 --seeds 20 --json
```

The [circuit](../crates/brain-core/src/circuit.rs) integrates signed unit currents with a leak factor of 0.8, fires at 8 and resets to zero. Coincident hidden and motor spikes mark eligible connections. Credit decays by a factor of 0.9 per tick. The [teacher](../crates/brain-lab/src/circuit_eval.rs) pays immediately after the exploration spike. Each tagged connection adds the signed reward times its credit and clips at ±16. Feedback consumes credit. This test does **not** demonstrate learning from delayed feedback.

At response time the two motor currents compete by subtraction. The original rule requires an absolute difference greater than 0.2 times the number of firing cells. The direction diagnostic only rejects ties. Only the familiarity diagnostic reads the separately copied exposure bits. A negative weight can inhibit a motor, so winning does not imply direct excitation of that motor. With two actions, positive feedback for one and negative feedback for the other can have the same effect on the difference. The binary task cannot distinguish these explanations.

Each JSON line gives one seed and size. Each condition contains exact counts out of 20, paired counts out of ten and abstentions. Unprefixed counts use the original margin, `direction_` removes the margin, and `familiar_` adds the gate. `changed` and `retained` use the original margin. See the [per-seed results](results/circuit.jsonl). The diagnostic added after the first repeat is exploratory for seeds 2001–2020. Running the final implementation again preserved every originally recorded count on those seeds.
