# Can a readout learn which word plays which role?

## Protocol set before measuring

**Claim under test.** Can a readout taught with labeled examples select two word positions in a new four-word utterance, even when the words identifying those roles have never appeared together during teaching?

This isolates part of the job that the chat parser currently does by hand. It runs separately from chat. There is no access to the English grammar, relational traversal, chat vocabulary or a fact checkpoint.

### What the teacher knows

Each utterance has two entities and two markers. One marker indicates the source and the other indicates the destination. Each marker always appears immediately before or after its entity. There are four markers per role, two on each side. The generator assigns opaque symbols to all eight functions afresh per seed. Every entity and marker is drawn from the same pool. Only the teacher knows this assignment.

For illustration, suppose `ka` marks the following source and `tu` marks the preceding destination. Then the two probes below use the same words in different orders.

| Utterance | Source | Destination |
| --- | --- | --- |
| ka Mira Sol tu | Mira | Sol |
| Mira tu ka Sol | Sol | Mira |

The teacher supplies the two correct token positions during training. The model receives just the ordered token signals during testing. The names above are explanatory examples. The actual tokens have no spelling or semantic hints.

### Split and scoring

- Number the four markers of each role in alternating prefix and suffix order. Train with source marker i and destination markers i and i+1 modulo four. Test with i+2 and i+3. Each marker is familiar. All eight test combinations are new.
- The two orders of each pair keep the entities in the same relative order and exchange their roles. Use fresh entity pairs in training and testing. Also test the same combinations with the two entity tokens exchanged.
- Each seed uses four training entity pairs per combination and four test entity pairs per held-out combination. This gives 64 training utterances and 128 test utterances, including the entity exchanges.
- **Primary score** counts a pair only if both positions are correct in both orders. A learner that gives a fixed answer for a bag of words cannot pass a pair. Count abstentions as misses. Also report exact utterances, complete groups of four, and the effect of reversing all teaching labels while holding the test inputs fixed.
- Use development seeds 42–44. If we change the model after looking at those results, preserve that history and use fresh seeds for the next comparison.

### What the learner gets for free

The model receives word boundaries, the existence of two distinct roles, supervised token positions and access to the previous, current and next observation around each candidate. A local linear readout adds features at the taught source and subtracts features at the destination. At test time it chooses the strongest positive and strongest negative position. Missing evidence or ties cause abstention. It has no rules for specific tokens, marker placement, or which positions are eligible.

A host-side buffer provides the three-observation window. The experiment cannot establish that the network itself remembers the entire sequence. Predicting a role is a narrower task than learning a grammar or understanding a sentence.

### Controls and decision rule

Use the same readout on exact token identities and on the input and middle spike traces. Match the raw input stream across spiking runs. Compare against removing all connections except the sensory projection, removing teaching, permuting the teaching signal, and removing order. All variants use the same test groups. Record behavior when the learned readout receives no spikes.

A positive result for role assignment needs paired transfer above the corrupted and untrained controls and correct behavior under reversed supervision. A claim that the spiking network adds value additionally requires an advantage over direct tokens and input traces. A claim about feedback additionally requires improvement over the sensory-only network. Report failures and variation across seeds. This small experiment is exploratory.

## Development runs and replication plan

In the debug build on an Apple M1 Max, seeds 42–44 scored 192/192 pairs with direct words, 191 with input traces, 186 with middle traces and 186 with the sensory projection alone. The unordered control got zero. Recording both input and middle activity during a single presentation reproduced all counts from separate presentations.

For a repeat with the same scorer, generator, network, thresholds and split at [99da252](https://github.com/RLabs-Inc/brain-lab/commit/99da252), use seeds **1501 through 1510**. Keep the results separate. Compare each seed's paired count against the controls above. A tie with the simpler method gives no evidence of an advantage. This checks variation across new symbol assignments and networks within one artificial task. It cannot measure transfer to other languages.

```sh
cargo build --locked -p brain-lab
target/debug/brain-lab role-eval --spiking --seed 1501 --seeds 10 --json
```

Omit `--spiking` to run the word and unordered comparisons on Linux or macOS.

## What transferred?

Here are the [individual runs](results/roles.jsonl) and totals for the ten fresh seeds. Results use the debug build on an Apple M1 Max, Rust 1.100.1. The spiking comparisons use 20 sensory spikes at the start of each 20-tick word and unit-length activity vectors at word boundaries.

| Observation | Correct / 1,280 | Reversal pairs / 640 | Groups / 320 | Abstentions | Shuffled pairs / 640 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact word identity | 1,280 | 640 | 320 | 0 | 8 |
| Unordered words | 320 | 0 | 0 | 640 | 0 |
| Input traces | 1,278 | 638 | 318 | 0 | 10 |
| Middle traces | 1,218 | 579 | 274 | 32 | 9 |
| Sensory connections only | 1,220 | 581 | 275 | 29 | 9 |

Untrained and silent readouts never selected roles. The unordered control can exploit the boundaries of the host window, but it never passed both orders. Reversing all teaching labels flips every signed weight, so the count correct under both teachers equals the original exact count. This checks the signs in the implementation. It adds no independent evidence for a learned rule.

**The supervised readout transfers to new entities and marker combinations.** Direct identity won. The intact network never beat its sensory-only comparison on paired score in these ten runs. The task provides no reason to credit recurrence for this result.

## Teach your own words

```sh
target/debug/brain-lab roles
# Or replay a short lesson, then try the same on Metal
target/debug/brain-lab roles < examples/roles.txt
target/debug/brain-lab roles --spiking < examples/roles.txt
```

Type a phrase by itself for a prediction. Add `=>` and two different words from the phrase to teach. Each label must occur exactly once. Tokens are whitespace-separated, case-sensitive and include punctuation. Brackets give one-based positions. Nothing is saved. The [session](../crates/brain-lab/src/roles/session.rs) measures the response **before** applying that lesson. It uses the [same local rule](../crates/brain-lab/src/roles.rs) as the benchmark.

```text
> ka Ivo Lia tu
?
> ka Mira Sol tu => Mira Sol
before lesson  ?
> ka Ivo Lia tu
Ivo [2] → Lia [3]
> Ivo tu ka Lia
Lia [4] → Ivo [1]
```

These are demonstration words. Try other symbols. The [full example](../examples/roles.txt) gives the opposite lesson twice. Once cancels the old evidence and twice reverses it. Shared features can affect other answers. This additive behavior differs from replacing a fact in chat.

### Does it know when it has no evidence?

```sh
for seed in 42 43 44
do
  sh examples/unfamiliar.sh --seed "$seed"
  sh examples/unfamiliar.sh --spiking --seed "$seed"
done
```

After one lesson, the [probe](../examples/unfamiliar.sh) asks one positive question and presents 32 phrases made entirely of new tokens. Both paths passed all three positive probes. Direct identities yielded 0/96 answers on the unfamiliar phrases. Middle traces yielded **79/96** (24, 26 and 29). Different words can activate shared neurons. The scorer checks the sign and uniqueness of the extremes but has no calibrated familiarity test. A plausible answer on its own is weak evidence. This experiment stays separate from chat.
