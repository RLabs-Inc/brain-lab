# Where should extra neurons go?

## Test set before measuring

Use the growing circuit with **8,192 available context cells**, recycling off, the same 20 spikes per event and 14-spike threshold. Vary the number of available sensory and motor channels independently across 90, 180, 360 and 720. For each larger sensory bank there are more onset cells and more possible sensory columns competing for the same middle pool. Include an intervention where only the last input can use the wider codes, and one where only the first two inputs can. This isolates possible overlap where final transitions drive the readout.

For each of eight fresh seeds 95001–95008, shuffle the same 16 × 8 × 16 grid for all layouts. Teach the same 256 triples in the same order with independent opaque outcomes. Measure all 256 taught and the next 256 untaught combinations. Replace one spike per input on an additional pass. Generate separate codebooks for each width. Keep a codebook fixed whenever that side's width is unchanged. A shift of sensory width changes the representation, not the number of examples. No re-tuning thresholds or synaptic rules.

Track writes, recruited cells, correct, wrong, abstentions, unsupported replies and storage. Require higher recall without more unsupported replies for a useful improvement. Measure whether it matters where the extra channels are made available. These tests cover one narrow problem. No optimality claim about general language or biology follows.

## First observations and planned diagnostic

At 180 channels for early events, final events and outputs we saw 1,937/2,048 clean hits. Increasing output width to 720 left this count unchanged. Increasing only the final sensory width to 720 gave 2,047/2,048. Increasing only the first two sensory widths to 720 gave 1,937/2,048. All layouts declined the 2,048 untaught triples.

To check the interference hypothesis after seeing these results, repeat the same runs while tracking terminal cell IDs and outgoing contacts immediately after a lesson and after all other lessons. Count missed items that were initially correct, kept the same firing population, but no longer have 14 full copies of the original outgoing contacts. Compare with successful items. This is retrospective diagnosis on the same examples. The model will never receive the comparison data during inference.

## What changed

Each row covers 2,048 lessons, 2,048 perturbed cues and 2,048 withheld combinations across the eight seeds. The middle column of results is the mean number of recruited context cells per seed, rounded to whole cells. “Early” is the width used to encode events one and two. “Last” applies to event three. The same circuit processes all three events.

| Early | Last | Output | Context cells used | Clean hits | Noisy hits | Clean losses after teaching |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 180 | 180 | 180 | 6,305 | 1,937 | 1,890 | 111 |
| 90 | 90 | 180 | 5,439 | 1,574 | 1,480 | 474 |
| 360 | 360 | 180 | 6,777 | 2,038 | 2,026 | 10 |
| 720 | 720 | 180 | 7,094 | 2,047 | 2,045 | 1 |
| 180 | 180 | 90 | 6,305 | 1,937 | 1,890 | 111 |
| 180 | 180 | 360 | 6,305 | 1,937 | 1,890 | 111 |
| 180 | 180 | 720 | 6,305 | 1,937 | 1,890 | 111 |
| 180 | 720 | 180 | 6,650 | 2,047 | 2,046 | 1 |
| 720 | 180 | 180 | 6,748 | 1,937 | 1,887 | 111 |
| 720 | 720 | 720 | 7,094 | 2,047 | 2,045 | 1 |

Every layout got every immediate probe right. All later misses were abstentions, even with noise. None of the withheld combinations elicited a reply. No run exhausted its context budget. Wider sensory codes allowed more cells to be recruited, with a peak of 7,163 in any one run. This is a fixed upper limit experiment. Actual memory and work vary.

## Following an answer through the circuit

A lesson activates up to 20 cells on the last event. Each receives the complete set of outgoing contacts for the observed answer. Another lesson that shares some of those cells replaces their outgoing contacts. The previous cue can still activate exactly the same cells while too few of them agree to fire the answer.

We compared the IDs and contacts before and after subsequent teaching. The set of firing cells stayed identical on **every clean probe**. In **all 111 baseline losses**, fewer than 14 of those cells still carried a complete copy of the old answer. The same relationship held for every clean loss in every row. No clean hit fell below this count. The actual decoder counts votes per output channel, so intact copies are a diagnostic, not an extra inference rule. Only the evaluator stores these snapshots.

**Where to spend the next cells.** For these short associations, spread sensory patterns across more channels and let a shared pool grow where it is needed. More motor channels alone did nothing measurable. Varying input width by position is a diagnostic that uses knowledge of the last event. It would be a poor assumption in an open stream. The uniform 720-input condition came within one clean hit of perfect recall without that signal. Width also changes the random patterns themselves. The test says nothing about an optimal physical arrangement, meaningful language or retention over long conversations.

## Reproduce

```sh
cargo run --locked --no-default-features -p brain-lab --example sequence -- layout --seed 95001 --seeds 8 --json
```

See the [measurements](results/sequence-layout.jsonl), [evaluator](../crates/brain-lab/examples/sequence/eval/layout.rs) and [circuit](../crates/brain-core/src/sequence/plastic.rs). The [size sweep](sequence-scaling.md) and [growth experiment](structural-memory.md) use different workloads. Compare rows within each experiment.
