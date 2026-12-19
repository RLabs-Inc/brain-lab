# Conversational memory measurements

For independent experiments, see the [chat interventions](../chat-audit.md), [role transfer](../role-experiment.md), [continuous Metal diagnostic](../continuous-probe.md) and [order circuit](../circuit.md). Their scores measure different tasks.

This branch also includes [sequence recognition and streaming](../sequence-memory.md), [population sizes](../sequence-scaling.md), [growth and recycling](../structural-memory.md), [sensory and motor widths](../sequence-layout.md) and [delayed readout](../sequence-boundary.md). The [continuation experiment](../continuation.md) and [follow-up](../continuation-support.md) cover free generation, refusal and new words. The [relay studies](../relay.md) cover cross-position transfer, timing credit, variable-length prompts and forgetting. [Autonomous propagation](../propagation.md) and [returning spikes](../return-path.md) test when a prompt can schedule a whole reply, whether the first burst controls later names and how the network learns to go quiet. The [execution study](../frontier.md) reports [per-world trace checks](frontier.jsonl) and [CPU and Metal costs](frontier-cost.csv). The [live study](../live.md) adds [per-world updates](live.jsonl) and [interactive costs](live-cost.csv). The [device study](../dispatch.md) reports [submission and lane comparisons](dispatch-cost.csv) and [queue sizing](dispatch-wide.csv).

The [hardware study](../metal-hardware.md) adds [stage times](metal-stages.csv), [reserved trace checks](metal-lanes.jsonl), [activity and fan-out measurements](metal-lanes.csv) and [native Metal API costs](metal-submission.csv). The [grouping study](../metal-grouping.md) adds [fresh trace checks](metal-grouping.jsonl), [recurrent layouts](metal-grouping.csv), [stream counts](metal-concurrency.csv) and [shared CPU and GPU connectivity](metal-matched.csv). Run `python3 scripts/check-sequence.py` at the repository root to compare all twenty sets of counts, including the order circuit size sweep and the new frozen worlds. Timing comparisons require actual hardware.

The [recurrent column study](../metal-columns.md) includes [spike digests and counts](metal-columns.jsonl) and [timings by execution width](metal-columns.csv). The [correction follow-up](../column-corrections.md) records [pre-feedback, frozen and contact counts](column-corrections.jsonl). Run `scripts/check-columns.sh` for the small CPU checks or `scripts/check-columns.sh --full --metal` on a Mac with over 10 GiB free for the complete comparison. The CPU and device checks use the same deterministic reports. Timing uses a separate release build and seed.

## Original dialogue runs

These runs used the locked debug build on an Apple M1 Max, with the development profile's optimization level 2 and Rust 1.100.1. Seeds 42, 43 and 44 each drove a fresh backend and a shuffled, synthetic dialogue. The question generator and scoring rules are in the [evaluation guide](../chat-evaluation.md).

Each line in the [CPU report](cpu.jsonl) or [Metal report](metal.jsonl) contains aggregate counts and timings for one run. Neither report contains a conversation or a checkpoint. To collect a new comparison locally, run

```sh
cargo build --locked -p brain-lab
target/debug/brain-lab chat-eval --facts 1000 --seeds 3 --json > target/cpu.jsonl
target/debug/brain-lab chat-eval --facts 1000 --seeds 3 --json --spiking > target/metal.jsonl
```

## Accuracy by seed

Each run has 1,000 initial facts, including 166 links. After changing 151 preferences and 83 links, 766 original facts should remain untouched. Each three-link question asks about a preference reached through a son and a friend. The friend is reassigned between passes. The paired column counts success only when **both** answers were correct.

| Backend | Seed | Initial / 1,000 | Changed / 234 | Untouched / 766 | Three links before / 83 | After / 83 | Paired / 83 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 42 | 1,000 | 234 | 766 | 83 | 83 | 83 |
| CPU | 43 | 1,000 | 234 | 766 | 83 | 83 | 83 |
| CPU | 44 | 1,000 | 234 | 766 | 83 | 83 | 83 |
| Metal | 42 | 993 | 234 | 760 | 82 | 82 | 81 |
| Metal | 43 | 957 | 234 | 721 | 79 | 78 | 74 |
| Metal | 44 | 972 | 234 | 737 | 81 | 80 | 78 |

Every two-link question changed answers correctly in both passes. After updates, the Metal runs answered 240/249 follow-ups correctly. All known-answer misses in these runs were abstentions. The missing-information controls cover an unseen name and a familiar name with an unassigned relation. Both backends declined all 166 per run. That is a finite test, with no guarantee against false answers.

The initial exploration on seed 42 used 14 address bits per bank. The Metal network recalled 962/1,000 facts. Increasing the address width to 15 bits used the remaining projection bit per bank, doubled the number of possible rows and raised that result to 993/1,000. The published runs use 15 bits for both backends. Seed 42 informed this design choice. Seeds 43 and 44 show substantial variation. The difference suggests interference deserves further study.

## How quickly did it respond?

These are per-run 95th percentile latencies in milliseconds. Writes include corrections. Question timings mix short and chained queries across three passes.

| Backend | Seed | Write p95 | Question p95 | Save once | Load once |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 42 | 0.004 | 0.064 | 21.56 | 3.97 |
| CPU | 43 | 0.006 | 0.061 | 10.72 | 4.01 |
| CPU | 44 | 0.005 | 0.061 | 12.16 | 4.06 |
| Metal | 42 | 20.33 | 47.77 | 13.54 | 20.91 |
| Metal | 43 | 19.78 | 52.31 | 10.73 | 19.29 |
| Metal | 44 | 38.36 | 48.00 | 17.80 | 21.26 |

Turn timings exclude terminal I/O and persistence. The interactive `--memory` option also saves after every write. Save and load are individual observations per run. Timings depend on system load. The slowest Metal question took about 282 ms. A p95 below 200 ms does not imply a maximum below that value.

## Interpretation

The CPU representation independently hashes each subject and relation pair. The Metal path projects the activity produced by two separate sensory patterns. Similar spike patterns can activate overlapping memory rows. The CPU results show that the grammar and associative readout suffice for this workload. The comparison gives us a target for future changes to the representation.

The teaching statements supply all individual edges. Only combinations of those edges are new. The grammar, query traversal and category inference are hand-written. The script reuses facts, so the different question groups and reloads are correlated. No statistical significance or broad language ability is implied.
