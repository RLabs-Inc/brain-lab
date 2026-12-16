# How much of a teach-and-reply cycle runs on the GPU?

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
