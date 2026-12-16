# How much of a teach-and-reply cycle runs on the GPU?

**The fastest GPU schedule took 523 µs for one update and one reply. The CPU finished both in 114 µs.** With 240 independent prompts after the same update, Metal finished the batch in 695 µs against 1,008 µs on one CPU thread. We have an execution strategy for concurrent work and a reason to keep studying single replies.

The [hardware follow-up](metal-hardware.md) isolates the two GPU passes. It also compares eight persistent CPU workers on a separate frozen query workload and checks both the original and Metal 4 command APIs.

## Run the hardware checks

On a Mac with Metal, from the repository root on `research/sequence-memory`, run

```sh
scripts/check-metal.sh
```

The [script](../scripts/check-metal.sh) enables Metal API and GPU shader validation for the device tests. Check the test output for both validation banners. It then builds a release binary, compares six console backends on the same lesson, checks the [live experiment](live.md) against the recorded CPU results and runs both scheduling comparisons. The last two commands can be repeated independently on an otherwise idle machine.

```sh
target/release/examples/sequence dispatch --seed 110001
target/release/examples/sequence dispatch --wide --seed 110002
```

Use `--json` to get per-configuration summaries. Validation runs and performance measurements are separate. Linux CI checks the CPU reference and published prediction digests. It cannot exercise Metal.

## Where a cycle spends its time

Each method handles one update followed immediately by the indicated number of prompts. Each prompt is seven input ticks followed by 36 free ticks. The clock ends after the host receives all motor spikes and work counters. The [measurement code](../crates/brain-lab/examples/sequence/eval/continuation/propagation/frontier/dispatch.rs) checks **3,182,688 ticks per method per launch** against CPU, plus candidate, packet and edge counts and the final model state. No mismatch, queue overflow or missing command timestamp occurred in the main timing study. This is an execution check. [Pre-feedback accuracy, negative controls and lost replies](live.md#reserved-results) are scored separately.

Release build on an Apple M1 Max with 32 GPU cores, world 110001. Each cell is the median of the three launch medians in microseconds. The number in parentheses is the median of the three launch p95 values. Lower is faster. [Full ranges and development builds](results/dispatch-cost.csv) are in nanoseconds.

| Method | One prompt | 16 prompts | 240 prompts | GPU span for one prompt |
|---|---:|---:|---:|---:|
| Single-thread CPU | **114 (135)** | **177 (204)** | 1,008 (1,111) | — |
| Fresh buffers and two waits | 741 (1,202) | 800 (1,208) | 1,047 (1,469) | 228 |
| Reused buffers and two waits | 729 (1,103) | 729 (1,232) | 935 (1,289) | 224 |
| One wait with two encoders | 534 (803) | 527 (782) | 708 (938) | 224 |
| One wait and split input bits | 523 (831) | 502 (704) | **695 (979)** | 201 |

**The largest one-prompt improvement came from removing the intermediate wait.** With buffers already reused, the median fell from 729 to 534 µs. The measured GPU span stayed around 224 µs. The new lane assignment cut that span to 201 µs. That alone exceeds the full CPU cycle here. Its single-prompt and 240-prompt p95 were slightly worse than the other combined schedule. Selecting a schedule by median alone can hide this.

The [host](../crates/brain-gpu/src/frontier/live/cycle.rs) prepares contact keys, assigns addresses and writes teaching commands. With split input bits the host took a median 72 µs for that stage alone on one prompt. It enqueues two serial encoders. Each affected detector row receives its own SIMD group in the [teaching kernel](../crates/brain-gpu/shaders/teach.metal). Each query then receives **one** group in the [inference kernel](../crates/brain-gpu/shaders/frontier.metal). All 32 lanes cooperate on that query. Each lane checks its own bit of each input word, scans the corresponding directory if active and schedules matching packets. The group still processes ticks in order. More independent prompts create more groups. The GPU command span covers both kernels and any intervening device work. It does not measure individual lane utilization. Stage and GPU medians were computed independently and cannot be subtracted to obtain an exact wait time.

The combined schedule requires the prompt to be available at submission. It never looks ahead across a lesson boundary. It is exposed by `Cycle::run` and the profiler. The line-oriented console retains separate updates and queries. It cannot assume two independently typed lines arrive together. No firmware tuning, external model or reply lookup is involved.

The development build showed the same median ordering. Its 240-prompt split-bit p95 was 1,770 µs against 1,166 µs on CPU. On release it was 979 µs against 1,111 µs. We cannot count on a latency-tail advantage. The CPU comparison uses one thread. We have not measured multicore CPU throughput, energy, hardware utilization or a language model doing comparable work.

## Protocol before changing scheduling

The [live study](live.md) matched every tested tick and still lost to CPU. Run the Metal tests with both API and shader validation. Then separate GPU command time from elapsed time and test three possible bottlenecks on the same device.

* **Two round trips.** Compare two command buffers with separate waits to one command buffer with ordered teaching and inference encoders. The second must use the new weights. Keep the same CPU topology work and sensor input.
* **Allocation.** Compare fresh query buffers to reuse with both round trips still present. Keep reuse for the combined case.
* **Too little parallel work.** The current kernel checks active channels one after another and spreads each channel's candidate masks over 32 lanes. Most lists are short. Try splitting the 32 bits of each active word across the lanes instead. Keep the same delayed packet delivery, partner test and competition. Compare the combined case with both lane assignments.

Use development world 42 and reserve 110001 for timing. Use one fresh model per method and batch size. Run all 288 initial lessons in order, asking 1, 16 or 240 distinct rotating held-out prompts immediately after each update. Use the live CPU on the same observations for a single-threaded baseline. Compare every motor tick and work counter after every cycle, and the final weights and projections outside the clock. Give no credit for new learning. Earlier controls apply. Use the same [synthetic generator](return-path.md#what-was-supplied) without modifying it.

Time from pre-encoded lesson ticks and prompt masks to returned raw traces and work counts. Include CPU recruitment and command preparation, transfers, synchronization and allocation. Rotate method order by lesson. Report three process launches, all cycles including first use, per-launch medians and p95. Exclude pipeline creation, validation, scoring, audit and input generation from timings. Use Metal command start and end timestamps after completion. Sum durations for split submissions. Count missing timestamps explicitly. The difference between wall and GPU time includes host computation, allocation, scheduling, queue delays, timing probes and synchronization. It cannot isolate wait overhead. A speedup per stream in a batch cannot reduce the delay for one user. Do not infer power, utilization percentage or performance of large networks from these data.

### Development check

On world 42 the two waits, reuse, combined encoders and split-bit version respectively took 769, 745, 542 and 520 µs for one stream, with 118 µs on CPU. With 240 streams the split-bit median was 685 µs against 1,010 µs on CPU but the p95 was 1,711 µs against 1,145 µs. No timestamp was missing. We also time preparation of the lesson on the host, including topology changes and writes to shared teaching buffers. CPU preparation includes applying the signed weights. These stage times have different meanings. Keep this comparison and the full distribution summaries. Use the development profile at optimization level 2 as before. Run the release build separately as a compiler sensitivity check.

## First measurements and an overload check

The [reserved summary](results/dispatch-cost.csv) covers three process launches per build. On release the one-query median moved from 741 to 729 to 534 to 523 µs. With 240 queries it moved from 1,047 to 935 to 708 to 695 µs. These use four scheduling variants in order. They are after a lesson, with each held query restarting its clock.

A new stress test uses overlapping codes, a forced collision, variable gaps, noisy lessons, repeated events, intermittent suppression and 55-tick queries. The initial assumption that all streams would fit was wrong. Seed 31 produced **8 queue overflows out of 286 queries** on incremental CPU and both Metal mappings. All other traces matched the original CPU simulator. Keep these errors in the test. Compare individually so that a rejected batch cannot conceal failures. A separate boundary test fills a slot at the maximum 24-tick delay with 64 simultaneous arrivals and requires an explicit error at 65. A failed combined update cannot serve a stale answer.

### Follow-up protocol

Keep the original 64-entry limit. Test an opt-in 256-entry limit on Metal to see if the failures are recoverable with more threadgroup memory. Require agreement with the original CPU simulator on every completed stream. The constructed stress vocabulary has ten source masks, so even if all ten matched at every delay there would be at most 240 packets in one slot. Verify the implementation still rejects overflow at its new bound. Keep this option explicit and never retry a failed prediction in a different engine. Compare standard and wide on a fresh world 110002 with the same split-bit mapping, combined submission and 1, 16 and 240 stream protocol in release. Include the CPU and measure three launches.

## More room for simultaneous arrivals

The initial all-local 256-entry version passed the boundary test with API validation alone. Its compiled kernel required 24,672 bytes per threadgroup. Shader validation increased the reported requirement to 49,344 bytes on this device, above the 32,768-byte limit. The host refused to dispatch it. We replaced that layout before timing the wider queue.

The optional **wide** kernel keeps 64 references per delay in threadgroup memory. It reserves 192 more per delay per stream in a separate Metal buffer. Atomic increments give each arrival a distinct location. Barriers cover both memory spaces before delivery and before refilling the slot. The first 64 use the original wheel. Additional packets share neither addresses nor counters with other queries. This costs 18,432 extra bytes per stream, even if nothing spills. Attempting a 257th arrival aborts the query. There is no automatic retry or CPU substitution. Use `wave --quiet --backend metal-wide` to opt in.

Under Metal API and shader validation the wide kernel matched the original Wave simulator on **286/286** irregular queries, including the eight that overflowed at 64. The [tests](../crates/brain-gpu/src/frontier/live/cycle.rs) also exercised 256 versus 257 simultaneous arrivals and rotated three streams with 100, 100 and 56 packets through the same buffers. An initial test mistakenly kept the expected counts in their original order during rotation. The corrected assertion rotates each expected count with its source.

[World 110002](results/dispatch-wide.csv) compared the same one-wait, split-bit execution with and without spill capacity. Release medians in microseconds, aggregated as above.

| Maximum arrivals per tick | One prompt | 16 prompts | 240 prompts |
|---|---:|---:|---:|
| 64 | 504.5 | 490.2 | 666.0 |
| 256 | 531.2 | 515.0 | 709.7 |

The extra headroom cost 5–7% on this workload. A larger bound still needs explicit overload handling. These results support retaining the smaller queue for known bounded workloads and checking bursty workloads against the independent reference before choosing a limit.

## What to measure before changing the model

Keep the vote rule, teacher and held prompts fixed. Separate increasingly expensive queries from merely increasing the number of independent queries. Vary the number of simultaneous active sources and their fan-out, measure the busiest slot, and verify that a sparse burst still costs less than a full scan. Keep teaching and inference spans separate, count host preparation, and compare against a multicore CPU. A latency or energy claim needs a workload with the same correct answers, error handling and deadlines. A faster batch cannot establish a cheaper conversation.
