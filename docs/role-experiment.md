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
