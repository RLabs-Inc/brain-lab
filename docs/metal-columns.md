# How many GPU threads should share one recurrent decision?

**On the M1 Max, 256 threads halved the time Metal needed for 64 consecutive lessons. A single CPU thread still finished first.** For a different workload, 256 independent frozen requests, the 64-thread version beat eight CPU workers at the largest size. The same network, same bytes and same teaching order ran on all five implementations.

The strongest surprise was about memory. At the largest size, after two rounds of corrections the circuit almost always went silent. A [separate experiment](column-corrections.md) tracked individual motor contacts to find out why.

[Verification counts](results/metal-columns.jsonl) · [All 168 timing comparisons](results/metal-columns.csv) · [CPU](../crates/brain-core/src/columns.rs) · [Metal](../crates/brain-gpu/shaders/columns.metal) · [Runner](../crates/brain-lab/examples/columns/)

## A single stream, one changing population

For each byte, 32 columns evaluate eight candidates apiece. Only the winner in each column can fire. A column uses both its previous state and a neighbor's previous state. All columns must agree on the previous tick. Each plastic lesson can change which cells win the very next competition. Parallelizing successive lessons could silently turn this into a different experiment.

We instead split the eight candidates across lanes **inside each competition**. The table gives milliseconds for all 64 lessons at 268,435,456 cells with plastic incoming contacts, including submission and waiting. The three launches ran in separate processes. Lower is better.

| Executor | Launch 1 | Launch 2 | Launch 3 | Median | p95 | GPU interval | Lessons/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU, one thread | 2.191 | 2.280 | 2.459 | **2.280** | 2.442 | — | 28,075 |
| Metal, 32 threads | 4.962 | 5.057 | 5.225 | 5.057 | 5.472 | 4.729 | 12,656 |
| Metal, 64 | 3.431 | 3.400 | 3.441 | 3.431 | 3.818 | 3.144 | 18,655 |
| Metal, 128 | 2.716 | 2.716 | 2.754 | 2.716 | 2.828 | 2.488 | 23,564 |
| Metal, 256 | 2.485 | 2.504 | 2.497 | **2.497** | 2.612 | 2.260 | 25,626 |

All three wider schedules beat 32 in all launches. The fastest reduced wall time by 50.6% and still needed 9.6% more time than the CPU. Its GPU interval alone is close to the CPU wall time. Avoiding an extra wait could matter here, although those timings alone cannot predict the result of a different submission strategy.

### Does that result travel?

Times below are microseconds per **whole request or group**, with plastic contacts. GPU columns give the lowest median across the four widths and the thread count per group in parentheses. Choosing the lowest observed median here is descriptive. The primary comparison was fixed before the runs.

| Cells | Teach 1 CPU | Teach 1 GPU | Teach 64 CPU | Teach 64 GPU | Read 1 CPU | Read 1 GPU | Read 256 CPU, 8 workers | Read 256 GPU |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 12.0 | 247.8 (256) | 897 | 1,166 (256) | 11.3 | 222.4 (256) | 425 | 299 (256) |
| 1,048,576 | 27.7 | 235.7 (256) | 1,099 | 1,444 (256) | 26.7 | 224.9 (256) | 501 | 345 (256) |
| 16,777,216 | 30.6 | 263.6 (128) | 1,926 | 2,246 (256) | 32.3 | 247.5 (256) | 1,126 | 1,121 (64) |
| 268,435,456 | 37.5 | 261.6 (256) | 2,280 | 2,497 (256) | 38.8 | 272.2 (256) | 1,539 | 1,399 (64) |

For the largest frozen group, 64 threads per request finished in 1.340, 1.399 and 1.421 ms against 1.523, 1.597 and 1.539 ms on eight workers. Median throughput was 183,037 vs 166,310 requests/s. The corresponding p95s were 2.136 and 2.565 ms. The 5 µs gap at 16,777,216 cells is too small to rely on. A single waiting user cannot supply a batch of independent reads.

With **fixed** incoming contacts, competition skips all learned input reads. The output rule still learns. Below are microseconds with the same timing protocol.

| Cells | Teach 64 CPU | Metal 32 | Metal 64 | Metal 128 | Metal 256 | Read 256 CPU, 8 workers | Best Metal read 256 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 365 | 921 | 1,019 | 900 | 833 | 238 | 240 |
| 1,048,576 | 447 | 1,161 | 1,250 | 1,168 | 1,122 | 242 | 239 |
| 16,777,216 | 484 | 1,430 | 1,534 | 1,410 | 1,323 | 250 | 243 |
| 268,435,456 | 533 | 1,510 | 1,599 | 1,474 | 1,391 | 263 | 268 |

At the largest size, widening from 32 to 256 cuts the fixed teaching median by only 7.9%. The large benefit of sharing the plastic competition is consistent with overlapping independent memory reads. This control also changes the update and which cells fire. It cannot isolate memory stalls. We did not measure bandwidth or energy.

**Engineering decision.** Favor CPU for an interactive request on this machine. For the next on-device training comparison start at 256 threads. Also test 64 for frozen collections. No application backend was switched. Hardware, activity patterns and model all matter.

## Protocol before implementation

The [last study](metal-grouping.md) found a narrow advantage on 240 independent sustained streams. A user waiting for one answer cannot supply 239 independent conversations. Test parallelism inside a single dependent stream instead.

Use the primary recruitment circuit from the separate Brain Lab event experiment. It evaluates **32 columns × eight branches** per input byte, regardless of population size. Use the same algorithm with plastic incoming contacts and with fixed incoming wiring. Both learn their motor synapses. Neither is the later multi-output, plasticity or relation experiment. Keep all model choices fixed. Compare a portable CPU implementation and Metal threadgroups of 32, 64, 128 and 256 threads. These assign one, two, four or eight cooperating lanes per column. Each learns online on its own resident population, in presentation order. Only frozen requests may run in independent groups.

### Rejection tests

Develop on seed 42. Compare the portable reference directly against the sibling Rust circuit, including complete population state. Compare every returned column ID, every prediction made before feedback and every cell word against the reference, including errors, ties, silence and diagnostic bits. Include changing teachers on identical inputs, repeated requests, probes with a new first byte, a distracting extra byte, partial commands and learning disabled. Verify that tracing can be turned off without changing predictions or updates. No scoring or expected activity inside a kernel. Reject a path on any mismatch. Run Apple's API and shader validation separately from timing.

Reserve seed 116001 for verification of 4,096, 1,048,576, 16,777,216 and 268,435,456 cells. The largest population is 2 GiB per replica. Repeat online and read-only checks at each size. Report the amount of verification, including full-state comparisons. This tests the address space and recurrence. It cannot establish capacity from a short run.

### Timing and cost

Reserve seed 117001. Time release builds in three processes with five warmups and 31 measured repetitions, rotating execution order. Use the same four sizes and both wiring rules. Compare a single teaching request, a chain of 64 dependent lessons in one submission, one frozen request and 256 independent frozen requests. Use 12-byte synthetic inputs. Include a single CPU thread for all cases and eight persistent CPU workers on the frozen batch. No reordering of updates to manufacture parallelism. Use the same input and teacher sequence in every arm. Check each prediction and compare complete state after the changing and frozen phases. No CPU simulation, spike readback or state audit inside a GPU timing. Include ordinary host input writes, encoding, submission, waiting and returned predictions. Record GPU command intervals, end-to-end medians and p95, per-launch medians, population and auxiliary buffer sizes. Separate setup from response time. Calculate throughput for the whole request stream. Do not convert elapsed time into energy.

The primary comparison is the **64-lesson plastic chain** at the largest size. Require lower wall medians than 32 threads in all three launches to call a wider schedule a consistent improvement there. Compare the fastest GPU time against the CPU separately. Keep slower cases. Use the one-request and frozen measurements to test whether the conclusion transfers. No new learning or conversation claim follows from an execution speedup.

## Rules, assumptions and checks

### What changes from experience?

The [portable circuit](../crates/brain-core/src/columns.rs) uses integer arithmetic. Every request starts with silent columns. The population persists across requests. The programmer supplied the following.

- The input is a row of 1–32 raw bytes with a supplied boundary. A batch contains 1–512 equal-length rows. Each teaching row supplies one feedback byte. A probe supplies no feedback. This is one classification decision per row.
- A seeded mixer, the column number and the preceding local winner choose a starting cell and an odd stride through a power-of-two bank. A second mixer scores those eight addresses from 0 to 255 using the byte, local ID, column salt and the previous column's prior winner, wrapping the columns in a ring. Mismatched incoming contacts subtract 32 per strength unit in plastic mode. The earliest candidate with the largest score of at least 96 fires. The local bank width encodes silence.
- **Plastic wiring** stores one learned source and strength per winner. The source is the preceding winner in that column, including the start or quiet value. This update can affect subsequent bytes of the same teaching request. **Fixed wiring** leaves that contact empty. Both use the same deterministic candidate generation.
- Each final winner with a live motor contact votes once for its stored byte. A unique leader with at least two votes wins. A tie or insufficient support emits 256, distinct from every byte including zero. Only after that decision do final winners receive the feedback byte.
- Both contact types strengthen a match up to three. A conflict weakens the existing contact by one. Zero clears it. The next observation can create a contact. The two diagnostic flags record firing during teaching and exposure to feedback. Decisions ignore those flags. No other parameter changes. There is no learned tokenizer, cross-request activity, sentence generator, programmed answer vocabulary or lookup in either implementation.

Increasing the population enlarges the address space, with eight bytes per cell. The 32 simultaneous winners and 256 candidate tests per byte remain upper bounds at every size. A larger allocation gives no additional sequential thinking time.

### Device implementation

One Metal threadgroup runs the full training stream in order. For frozen reads each request gets a group. The [shader](../crates/brain-gpu/shaders/columns.metal) reduces an integer rank combining drive and inverted branch index. This preserves tie order. Branches of one column stay in the same SIMD group. They exchange ranks with shuffles. Between SIMD groups only one neighbor ID per boundary crosses through alternating threadgroup memory banks. A separate array brings the final votes together. The lane that owned the winning branch writes the recurrent update. Barriers protect later readers and separate prediction from feedback. No host step assigns winners, computes an update or schedules an answer.

The [host](../crates/brain-gpu/src/columns.rs) checks pipeline width, threadgroup limits and buffer length. This implementation requires 32 lanes per SIMD group. It uses explicit SIMD indices and memory barriers following Apple's [threadgroup guide](https://developer.apple.com/documentation/metal/creating-threads-and-threadgroups) and [synchronization guidance](https://developer.apple.com/documentation/apple-silicon/porting-your-metal-code-to-apple-silicon). All four variants come from the same shader source. The 32-thread implementation is a fresh schedule for the same circuit, so its time should only be compared within this study.

### Verification

First, an independent local comparison with the sibling Rust recruitment circuit on seed 42 matched **23,616,000 column decisions and 61,500 predictions**. It also compared both words of every cell after each of five passes, with fixed and plastic contacts at 4,096, 1,048,576 and 16,777,216 cells. The sibling source was being developed separately. Its CPU module had SHA-256 `59149d6dc9639751dbb75ceba08a30b51848a6a6d603a85d12301998e7a1dd0a`. The local harness used that logic without the separate plasticity submodule. This is a provenance check. The public reproduction below uses the portable Rust reference and the four new schedules. No peer GPU shader or private logs are required.

For reserved seed 116001 the [generator](../crates/brain-lab/examples/columns/inputs.rs) creates 1,025 pairs of 12-byte stimuli. Each pair differs only at the first byte. Seven following bytes distinguish pairs. All rows share a four-byte suffix. For each pair four distinct random labels serve as the two targets under each teacher. Each teacher gets two shuffled passes, then frozen replay, a never-taught first byte **in that context**, and a random inserted byte just before the suffix. Teacher B replaces A without a reset. Each pass includes a final partial command of two rows.

Each of eight size and wiring settings yielded 8,003,200 column decisions, including silence, and 20,500 predictions. All four schedules matched the CPU, including errors. Across schedules, **256,102,400** individual decisions were checked with tracing on. Repeating from scratch without GPU tracing gave **1,312,000** prediction comparisons in total across both runs. **640** full-population comparisons covered both words of every cell after every phase. A separate unit test with Metal API and shader validation exercised boundary lengths, partial groups, switching trace modes and both rules. The JSONL contains one deterministic CPU summary per setting, with a digest over spike IDs and predictions. GPU runs compare actual values before emitting each summary.

| Cells | Wiring | Before feedback, second A | Frozen A | Before feedback, second B | Frozen B | Silent after B on unfamiliar inputs | After B, insertion hits |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | plastic | 6 | 8 | 5 | 16 | 1,196 | 2 |
| 4,096 | fixed | 28 | 1 | 32 | 3 | 2,050 | 0 |
| 1,048,576 | plastic | 1,397 | 2,040 | 1,442 | 2,047 | 1,937 | 1 |
| 1,048,576 | fixed | 2,050 | 2,050 | 0 | 2 | 2,050 | 0 |
| 16,777,216 | plastic | 2,050 | 2,050 | 7 | 1,140 | 2,050 | 0 |
| 16,777,216 | fixed | 2,050 | 2,050 | 0 | 0 | 2,050 | 0 |
| 268,435,456 | plastic | 2,050 | 2,050 | 0 | 97 | 2,050 | 0 |
| 268,435,456 | fixed | 2,050 | 2,050 | 0 | 0 | 2,050 | 0 |

Every column of counts has denominator 2,050. Unfamiliar probes have no correct target. Insertions retain the original label as a test of tolerance. At both largest sizes, either wiring failed every insertion probe for either teacher. Successful replay measures an association with an exact sequence. It gives no evidence for understanding language. The [correction study](column-corrections.md) tests retention and includes a simpler exact table.

### Timing details and limits

Apple M1 Max, 32 GPU cores, eight performance and two efficiency CPU cores, 64 GiB unified memory, macOS 26.4.1, Xcode 26.3, SDK 26.2, Rust 1.100.1. Release with the locked dependencies. [Timing code](../crates/brain-lab/examples/columns/timing.rs) and [aggregation](../scripts/metal-report.py).

- Each process used fresh populations per configuration. Every arm trained on the same 2,340 shuffled new rows. First 36 individual requests, then 36 commands of 64. Frozen reads cycled through these rows, first 36 individual requests and then 36 groups of 256. Five warmups remain part of the experience in each condition. The next 31 trials supplied the times. Method order rotated. Every prediction was checked, including warmups. Complete state was compared after each condition.
- Wall time includes host input writes, encoding, one synchronous command, the wait, reading the device interval and collecting and validating outputs. The CPU returns predictions in memory. Eight persistent CPU workers receive equal 32-row slices, with dispatch and collection charged. Generation, worker creation, shader compilation, population setup, cross-checks and diagnostic spike traces are outside timing.
- The CSV lists nanoseconds, the three process medians in launch order, and minimum, middle and maximum across the processes for each statistic. p95 uses the 30th of 31 ordered wall times in each process. The reported p95 is the middle of those three p95s. GPU intervals are command timestamps. Throughput divides request count by median wall time. The short trials share a machine, memory system and thermal history. These figures describe this workload on this device.
- In development, reserving zeroed CPU memory lazily could charge first writes to the teaching measurements. A single teaching request at the largest plastic size took about 1.58 ms in that exploratory run. The reserved runs explicitly wrote the entire population on both CPU and GPU before measuring requests. Median allocation and initialization for a 2 GiB plastic population took 154 ms on CPU and 155–156 ms per Metal replica. Setup values repeat across the conditions that used the same allocation.
- GPU buffers beyond each population occupy 19,072 logical bytes with tracing off on a fresh device model. That includes a one-tick placeholder. Trace storage grows only on demand and stays at its high water mark. A full 512 × 32 trace needs 2 MiB. These counts exclude allocation padding, driver resources and host-side copies. The largest comparison needs **over 10 GiB free** for one CPU and four concurrent GPU populations plus scratch. The recommended GPU working set check does not guarantee free memory.
- System power sampling required privileges unavailable for this run. There is no measured energy comparison, bandwidth measurement or comparison with an LLM.

## Reproduce

From the repository root, start small. The first command also runs in Linux CI. The second needs a Mac with a compatible Metal GPU.

```sh
scripts/check-columns.sh
scripts/check-columns.sh --metal
```

For all reserved sizes, including the separate correction study, and the three timed processes on a sufficiently large Mac, run

```sh
scripts/check-columns.sh --full --metal
python3 scripts/metal-report.py columns > target/metal-columns.csv
```

To try a single size without allocating all four GPU replicas on a small machine, use the CPU. On a Mac omit `--no-default-features` to compare all four schedules. Append `--bench` on that Mac for a single timing launch.

```sh
cargo run --locked --release -p brain-lab --no-default-features --example columns -- --cells 1048576 --seed 42
```
