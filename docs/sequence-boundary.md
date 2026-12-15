# Can one more step protect an answer?

## Plan before measurement

The [layout diagnostic](sequence-layout.md) found that later teaching overwrote the motor contacts of shared cells. Try one intervention using the unmodified circuit. After every prompt, present the **same** random sensory pattern once. This makes another population compete based on the entire preceding activity. Only that population is taught the answer. A fixed pulse can carry the timing of a request but cannot identify the correct answer. The host supplies this timing. The learner has no way to infer where an utterance ends in this test.

Compare direct and extra-step readout at 180 and 720 sensory channels with 180 motor channels. Include the onset population in two budgets of 8,192 and 12,288 cells, with the remainder in a shared context pool. Use 20 active spikes and the 14-spike threshold throughout. No pruning. Measure extra recruitment, rejected writes, wrong answers, silence and unsupported replies. The hypothesis is that the extra step can protect outputs when capacity is ample and cost recall when it is scarce. Prefer whichever arrangement retains more at the same budget with no extra unsupported answers. Keep both outcomes if there is a tradeoff.

Use eight new seeds 96001–96008. Make 64 distinct stems per seed. Each begins with its own random symbol and has zero, one or two further events, cycling through those lengths. Combine each stem with four randomly selected endings from a shared alphabet of eight. Hold out the remaining four. This gives 256 taught prompts of length two to four and 256 unsupported combinations. Shuffle teaching order. Draw independent output patterns and keep the same assignments and order across all arms. Regenerate sensory codes for each width. Use the same code for any given symbol within a width.

Measure four probes after training. Replay the taught cues, replace one spike per event, withhold combinations and substitute an unfamiliar final symbol sharing exactly 14 spikes with the taught one. The extra pulse, when present, stays intact. Check a second teacher with all answers rotated by one in teaching order, probe the untrained circuit, and omit the pulse after learning with it. Include an exact ordered table. Compare raw output patterns with the evaluator's labels. Count even rejected lessons in every denominator. Report these as associative memory results. There is no meaningful answer to infer for a withheld combination.

## Better recall came with more false replies

Each scored column covers 2,048 probes across eight independent worlds. Context cells are the mean number recruited in one world, rounded to whole cells. Add the input width for the onset cells. The 180 motor channels are fixed throughout and excluded from the cell budget.

| Cell budget | Input | Extra pulse | Context cells | Accepted | Clean hits | Noisy hits | Near-collision replies ↓ |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 180 | No | 5,554 | 2,048 | 1,773 | 1,650 | 625 |
| 8,192 | 180 | Yes | 8,005 | 1,431 | 1,431 | 1,431 | 1,431 |
| 8,192 | 720 | No | 6,155 | 2,048 | 2,048 | 2,048 | 1,174 |
| 8,192 | 720 | Yes | 7,458 | 1,262 | 1,262 | 1,262 | 1,262 |
| 12,288 | 180 | No | 5,554 | 2,048 | 1,773 | 1,650 | 625 |
| 12,288 | 180 | Yes | 10,674 | 2,048 | 2,048 | 2,048 | 2,048 |
| 12,288 | 720 | No | 6,155 | 2,048 | 2,048 | 2,048 | 1,174 |
| 12,288 | 720 | Yes | 11,275 | 2,048 | 2,048 | 2,048 | 2,048 |
| Exact table | 180 | No | — | 2,048 | 2,048 | 0 | 0 |

All clean and noisy failures were abstentions. Every clean hit was correct under **both** assignments of answers in separately trained models. There were zero replies from empty models, zero on withheld combinations, and zero when omitting the pulse from a circuit taught with it. This last result shows that these outputs depend on the programmed timing signal.

At the larger budget the added event cost 5,120 more context cells per world, or 20 per lesson. At the smaller budget the circuit had to turn lessons away. Direct readout at 720 inputs achieved the same clean and noisy recall at both budgets. It also gave 549 more replies than direct 180 on the near-collision probes. **No tested circuit improved recall over direct 180 without increasing those replies.** The exact table rejected every changed pattern, including every one-spike perturbation intended as noise.

The evaluator calls one changed spike noise and six changed spikes in the final event a new symbol. This distinction is supplied by us. The circuit only sees spike patterns. The latter probes deliberately sit at the 14-spike threshold. Their error rate is a stress test, not a frequency estimate for everyday words. A useful next test would measure the full overlap curve across unrelated worlds, including when writing a correction, before choosing any new decision rule.

## Reproduce

```sh
cargo run --locked --no-default-features -p brain-lab --example sequence -- boundary --seed 96001 --seeds 8 --json
```

The [evaluator](../crates/brain-lab/examples/sequence/eval/boundary.rs) supplies the pulse, teachers and explicit table. The [circuit](../crates/brain-core/src/sequence/plastic.rs) is unchanged. [Per-seed counts](results/sequence-boundary.jsonl) retain all failures. No pulse was added to the interactive listener or chat.
