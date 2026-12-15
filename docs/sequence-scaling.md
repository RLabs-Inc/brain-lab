# Is the circuit too small?

## Plan recorded before measurement

Ask two different questions about size. Does a larger population make the same signal easier to read? Does extra space let a circuit remember more experiences? Keep thresholds, number of trials, teaching order and inputs fixed within a seed. Do not tune the cutoff for each width. Use a locked CPU build and fresh seeds 93001–93016. Each seed is one independent world, shared across all sizes. Report losses and plateaus along with gains.

1. [Order circuit](circuit.md). Increase randomly wired hidden cells from 540 to 4,096, 16,384 and 65,536. The smaller wiring is a sample from the same distribution. Each size uses the same random seed, but rows have different lengths, so individual neurons need not match. Report both directions correct at trained timing and with one input spike replaced. Keep separate the original decision margin, direction alone and the familiarity diagnostic. Count unsupported replies when the first word is new. Compare resetting voltage and shifting feedback. More cells may reduce random variability while leaving a systematic shortcut intact.
2. [Recurrent sequence memory](sequence-memory.md). Keep 180 channels, 20 spikes per event, and the 14-spike cutoff. Allocate 4, 16, 32, 64, 128 and 256 context cells per channel plus one onset cell. This changes available capacity without increasing activity per event. Use a new model per test.
   - Teach 256 different starts followed by one shared ending. Record acceptance and recall after all attempts. No credit for rejecting a lesson.
   - Draw 256 different triples from a shuffled grid of 16 starts, eight middle cues and 16 endings. Assign arbitrary independent output patterns. Test final recall of all 256, wrong replies, abstentions, recall among accepted writes, responses on the next 256 untaught triples and behavior with one sensory spike displaced per frame. Compare with exact ordered storage. Make 16 corrections to the earliest lessons, then check every untouched response.
   - With another empty model alternate two possible endings for an unchanged prefix. Count the first 16 forecast opportunities after a single initial lesson. Also check a distinct start sharing exactly 14 of the 20 original spikes. Extra storage alone should have no effect on these tests.

Count refusals as misses on taught items and report answers separately on untaught items. The criterion for useful capacity is more correct answers after the same workload without more false replies. A gain on recall alone is insufficient evidence for communication, abstraction or online prediction of new continuations. Fixed connection counts and storage exclude vocabulary, evaluator and scratch buffers.

## Results

Locked CPU development build on an Apple M1 Max, seeds 93001–93016. Counts across seeds are descriptive. Prompts within one world share sensory codes and histories.

### More randomly wired hidden cells improved clean recall

| Hidden cells | Original pairs /160 | Shifted feedback /160 | Reset /160 | Noisy pairs /160 | Noisy direction alone /160 | Replies with new first word, familiarity rule /320 ↓ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 540 | 68 | 23 | 0 | 9 | 70 | 293 |
| 4,096 | 120 | 25 | 0 | 1 | 142 | 312 |
| 16,384 | 136 | 21 | 0 | 0 | 158 | 320 |
| 65,536 | 148 | 22 | 0 | 1 | 160 | 320 |

The original margin, direction and familiarity rules score the same trained circuit differently. At 65,536 cells the direction alone was correct in every noisy pair, yet the original threshold let through just one complete pair. The original margin answered zero unfamiliar starts at that size. The separate familiarity rule let through all 320. A population can carry a strong signal while a poor decision rule still produces bad behavior.

### More room helped until another limitation took over

Each size saw 4,096 mixed lessons. The denominator includes every rejected write. “After edits” covers the 3,840 untouched prompts. “Lost” counts those correct before and incorrect after editing other lessons.

| Total cells | Bytes | Shared ending /4,096 | Mixed accepted | Mixed correct | Noisy correct | After edits | Lost |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 900 | 57,616 | 64 | 269 | 249 | 196 | 44 | 40 |
| 3,060 | 195,856 | 256 | 1,150 | 1,062 | 913 | 741 | 80 |
| 5,940 | 380,176 | 512 | 2,573 | 2,363 | 2,099 | 2,012 | 125 |
| 11,700 | 748,816 | 1,024 | 4,095 | 3,846 | 3,708 | 3,574 | 60 |
| 23,220 | 1,486,096 | 2,048 | 4,096 | 3,851 | 3,719 | 3,582 | 57 |
| 46,260 | 2,960,656 | 4,096 | 4,096 | 3,851 | 3,719 | 3,582 | 57 |
| Exact storage | 27,672 | 4,096 | 4,096 | 4,096 | 0 | 3,840 | 0 |

The 11,700-cell circuit recalled 93.9% of mixed lessons. Quadrupling its size gained just five correct responses out of 4,096. All sizes declined the 4,096 untaught triples. The largest network got 255/256 edits right. Fixed storage per channel made the shared ending a different problem. Each added context slot there supported another independent beginning.

All six neural sizes missed all 256 alternating forecasts and accepted all 16 near-collisions. The exact storage baseline also missed the alternating forecasts and rejected the near-collisions. These failures distinguish capacity from the latest-value learning rule and the tolerance setting. The cause of the residual mixed misses needs a separate intervention. We have not established that a larger brain learns language.

### Reproduction

```sh
cargo run --locked --no-default-features -p brain-lab -- circuit-eval --cells 540,4096,16384,65536 --seed 93001 --seeds 16 --json
cargo run --locked --no-default-features -p brain-lab --example sequence -- scale --seed 93001 --seeds 16 --json
```

See the [order results](results/pulse-scale.jsonl), [sequence results](results/sequence-scale.jsonl) and [capacity evaluator](../crates/brain-lab/examples/sequence/eval/scale.rs). The two experiments have different cell models and objectives. Compare sizes within each table.
