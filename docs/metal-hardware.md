# What does a single stream cost on Apple silicon?

**Changing how we represent delayed spikes helped more than changing command APIs.** On the M1 Max a frozen reply took 509 µs on our original GPU packet engine and 346 µs using a short history per SIMD lane. One CPU thread took 3 µs. With 240 independent queries the fastest GPU median was 403 µs. Eight CPU workers took 118 µs.

The [live experiment](live.md) and this frozen comparison answer different questions. Profiling a live update showed a 9 µs GPU weight pass and a 208 µs inference pass for one query. The new history kernels accelerate **frozen inference only**. They accept at most 32 distinct source masks. No GPU speedup over the best CPU baseline, new learning ability or energy advantage has been demonstrated here.

The [follow-up](metal-grouping.md) tests whether short lists can share a SIMD group and uses the same graph representation on CPU. It separately measures sustained activity and ordinary learned prompts.

## Try the experiments

On `research/sequence-memory` with a Metal-capable Mac, from the repository root, run

```sh
cargo build --locked --release -p brain-lab --example sequence
target/release/examples/sequence dispatch --stages --seed 111001
target/release/examples/sequence frontier --seed 111001 --seeds 4
target/release/examples/sequence hardware --seed 111001
```

The first command after the build compares an ordinary teach-and-query cycle with an instrumented copy. The second checks raw activity across teachers, missing inputs and altered timing. The third times the frozen circuit and artificial bursts. Run [the device checks](../scripts/check-metal.sh) for the full suite including API and shader validation. For the separate command API comparison on Apple silicon with macOS 26 and its SDK, run [`scripts/check-metal4.sh`](../scripts/check-metal4.sh). An older SDK can run the other comparisons if the required counters and SIMD width are available.

For reproducible tables the [report script](../scripts/metal-report.py) runs three processes, verifies matching configurations and work counts, and emits CSV. Run the studies sequentially. Use an otherwise idle machine. The published numbers use the release build, an Apple M1 Max with 32 GPU cores, macOS 26.4.1, Xcode 26.3, macOS SDK 26.2 and Rust 1.100.1. The eight CPU workers have no affinity assignment. The device advertised shared memory, Metal 4 and a 32,768-byte threadgroup memory limit.

```sh
python3 scripts/metal-report.py stages > target/local-stages.csv
python3 scripts/metal-report.py lanes > target/local-lanes.csv
python3 scripts/metal-report.py submission > target/local-submission.csv
```

Every time below is in microseconds for a **whole submission**, rounded from nanoseconds. Each central value is the median of three per-process medians, with upper middle for even counts. A p95 is the median of the three nearest-rank p95 values. Files include ranges of these launch summaries. No timing threshold is part of the automated correctness checks.

## What the GPU actually spends time on

We checked the hardware's supported sample boundaries and counter sets following Apple's [counter discovery](https://developer.apple.com/documentation/metal/confirming-which-counters-and-counter-sets-a-gpu-supports) and [sampling guidance](https://developer.apple.com/documentation/metal/sampling-gpu-data-into-counter-sample-buffers). This device exposed the timestamp set at stage boundaries. It reported no dispatch-boundary sampling. We therefore use a separate compute pass for each of the two kernels within one command buffer. Each encoder has two dedicated counter slots. The weights are written before inference reads them.

The [sampler](../crates/brain-gpu/src/frontier/live/stages.rs) reads the four values after completion. It uses [paired CPU and GPU timestamps](https://developer.apple.com/documentation/metal/mtldevice/sampletimestamps%28%29) surrounding the command to scale differences to host nanoseconds. It rejects stale, missing, reversed or out-of-range values. The ordinary comparison uses [command start and end times](https://developer.apple.com/documentation/metal/mtlcommandbuffer/gpustarttime) without the extra counters. Only the diagnostic arm samples both stages. We saw zero missing timestamps across all 2,592 instrumented cycles.

[World 111001, live updates](results/metal-stages.csv). Every cycle teaches one line before asking the indicated number of queries. The CPU plans contacts in both GPU arms. The CPU control also applies the weight update itself.

| Queries | CPU cycle | Plain Metal cycle | Sampled cycle | Sampled host preparation | GPU teaching | GPU inference |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 100 | 513 | 522 | 62.9 | 9.0 | 208 |
| 16 | 147 | 491 | 494 | 61.2 | 8.8 | 181 |
| 240 | 931 | 663 | 664 | 65.3 | 8.9 | 335 |

Teaching on the GPU is cheap relative to preparing the lesson and generating the reply. For one prompt the sampled GPU command span was 235 µs compared with 216 µs without pass instrumentation. The additional time includes sampling effects. Timing regions can overlap, and medians are computed separately. Subtracting them does not give a precise cost of waiting. The first of three launches was slow on CPU and GPU alike. Its single-query inference pass took 608 µs versus 208 µs in each subsequent launch. We retained it and cannot attribute that variation to a specific cause.

## The physical layout

A SIMD group executes a common instruction stream. Apple's [guide to compute threads](https://developer.apple.com/documentation/metal/creating-threads-and-threadgroups) explains why some lanes can spend time waiting when branches differ. We checked the compiled pipeline's execution width. The [new kernel](../crates/brain-gpu/shaders/lanes.metal) requires exactly 32 lanes.

```mermaid
flowchart LR
    A[Host packs frozen contacts] --> B[One required mask per lane]
    B --> C[Read other lanes' recent match bits]
    C --> D[Evaluate due lists or scan all projections]
    D --> E[Merge strongest tied spikes]
    E --> F[Record a fresh match from input or feedback]
    F --> C
    E --> G[Trace for host after the last tick]
```

Each lane retains recent matches in one 32-bit value. Only the newest 24 bits select paths. Bit zero means its complete source mask fired one tick ago. A SIMD shuffle reads the history of the lane named by a contact. Pairs require both delayed matches. A single contact tests the same tap twice. The input clamps a tick. Otherwise all strongest tied projections contribute spikes and the resulting burst can excite the next tick. The kernel also tracks logical arrival counts per future delay, including arrivals beyond the last observed tick, so a 65th simultaneous packet still fails. It has no array of per-packet addresses or atomic queue writes. This describes the shader's data representation. Physical register allocation was not measured.

The [packer](../crates/brain-core/src/frontier/history.rs) assigns lanes by first occurrence in the exported connectivity. It stores masks, occupied delays, sender sets, contact ranges and the same learned projections. The test model has 31 source masks and 1,187 emitting detectors. Packing a history image took 134 µs and a sparse upload took 12 µs, excluding model export and pipeline creation. The image used 45,156 bytes against 42,060 for packets. History traversal checks every source every tick, including silence. It checked 1,333 masks during the first prompt versus 12 indexed candidates in the packet implementation. Both scheduled 29 packets and visited the same 343 outgoing contacts.

The [comparison](../crates/brain-lab/examples/sequence/eval/continuation/propagation/frontier/hardware.rs) includes three lane schedules. Sparse enumerates due primary lists and processes each in groups of 32. Full examines every emitting detector on every free tick, including ticks with no activity. Adaptive uses the number of due lists and total detector count to choose at each free tick. The heuristic is fixed in code. No answer, correctness score or language cue is involved. The evaluator independently reconstructs the expected work from the original CPU trace and contact keys. That accounting and the per-stream checks happen outside the clock. No expected output enters any GPU buffer.

## Protocol before implementation

Freeze the learning rule. The earlier [dispatch study](dispatch.md) timed a command containing teaching and inference together. Find out which pass consumes the time. Then compare two ways of computing the same delayed coincidences within a single SIMD group, with the existing packet executor as a control. This is a hardware experiment. A faster result cannot change the evidence for learning.

### Measure both passes

Probe the device for counter support. On this M1 Max the Metal counter sets expose a GPU timestamp at stage boundaries. Record the boundaries of the two sequential compute passes in one submission. Use paired CPU and GPU clock samples to convert intervals. Report missing samples. Time an otherwise identical run without counter attachments to reveal the cost of instrumentation. Do not treat pass times as isolated instruction counts or compare instrumented wall times to uninstrumented wall times as a speedup.

Run the [combined split-bit schedule](dispatch.md) with all 288 lessons, followed individually by 1, 16 or 240 rotating held-out prompts. Rotate the order of measured and plain execution with a single-thread CPU control after each lesson. Require identical raw outputs and event counts at each step and identical final weights and projections. Use development seed 42 and reserve 111001. Use three fresh release processes. Report medians and p95 for elapsed time, median command and pass intervals and CPU preparation time. Keep any failures.

### Move short histories into SIMD lanes

The packet implementation uses atomics and a threadgroup timing wheel. Test a different physical layout for a **frozen** small graph. Give each of 32 lanes one distinct sensory assembly. Each lane retains the last 24 matches as bits. A delayed contact can then read the relevant bit from another lane. Every source checks all required spikes, including when several words collide. Preserve all ties and feedback. Never decode a word during a query. Reject an oversized graph explicitly. A lane is storage for a bit pattern. It has no assigned linguistic role.

Compare a full scan of emitting detectors to a sparse traversal of only due source lists using the same match histories. Keep identical clamps, 24 delays, 64 simultaneous arrivals, inhibition and full output traces. Test synchronized bursts, maximum delay, missing partners, simultaneous winners, reactions to collisions, capacity failures and directed recurrent activity. Compare against the CPU packet engine, the original CPU Wave where applicable and the existing Metal packet executor. One differing spike rejects equivalence. Compare logical scheduled packets and sparse edge visits. Count work for the full scan independently.

On reserved worlds 111001–111004 repeat the [frozen protocol](frontier.md) with two opposite teachers, empty and shuffled lessons, unfamiliar inputs, normal prompts and timing changes. No teaching during these measurements. On 111001 measure warm queries on the first teacher at one and 240 streams with fixed input traces. Separate one-time preparation from inference. Also vary actual simultaneous firing within one stream, independently of fan-out. Use a fixed graph size, short and long outgoing lists, a silent control, and a sustained workload. All backends must return the same bursts, including periods of no activity. Use three process launches with rotating execution order, five warmups and 31 samples each. Include dispatch, synchronization and fetching the raw traces. Report launch medians and tails. A sparse advantage needs lower wall time on the same hardware and input. Count logical work separately from bandwidth. No energy comparison without an actual energy measurement.

### Development observations and additional controls

World 42 matched on 249,120 ticks. On the first timing pass a single held prompt visited 343 edges using sparse SIMD traversal and 46,293 scanning full lists. The sparse method finished sooner. On the artificial graph, 16 simultaneous short lists produced just 1,024 visits over the whole query, but took **longer** than a full scan of 17,408. Both the two-edge and 32-edge lists require one 32-lane block. Few visited edges can still leave most lanes empty.

Before reserved inference measurements, keep both controls and add a third strategy. Count the number of due primary lists per free tick inside the kernel. At least one SIMD block is needed per nonempty list and enumeration itself costs work. Estimate two blocks per list, one for enumeration and one for evaluation. Switch to scanning all edges when this estimate reaches the cost of a full scan rounded up to a whole block. The factor of two is a programmed engineering heuristic chosen after development. It ignores long lists. Check the choice against independent host-side accounting using the CPU trace. Measure the overhead, even when the strategy never switches. Add irregular mixed bursts with 1–32 simultaneous sources, on a separate deterministic shuffle seeded by the timing world. The fixed fixtures use 16 sources with two outgoing contacts each and 16 with 32 each. Stimuli occupy one 32-bit word every second tick, projections occupy other words so they cannot increase the controlled stimulus.

Also include an eight-worker CPU packet comparison for 240 simultaneous queries. Keep the workers alive and count request handoff, result collection and output assembly in the measured time. Stay with the single-thread CPU for one query. Exclude model construction and worker startup from warm timings. These tests concern a frozen network. The live pass profiling remains a separate experiment.

### Command API experiment before porting the engine

Apple's [Metal 4 core API](https://developer.apple.com/documentation/metal/understanding-the-metal-4-core-api) exposes reusable command memory and argument tables. The M1 Max reports Metal 4 support. Is submission overhead actually smaller for this workload? Use the same Swift host, one compiled sparse pipeline, buffers and dispatch dimensions for both command APIs. Compare the original Metal queue with a Metal 4 queue using a reusable command buffer, allocator, argument table and residency set. Use the same blocking completion handoff on both. Reuse command memory only after completion. Time host encoding through commit, the GPU interval and end-to-end latency including input and output copies. Timing regions can overlap. Keep CPU reference answers out of GPU buffers and check every trace and event count after each cycle. Handle driver errors explicitly.

Use development world 42 and reserve 112001. Compare one rotating held prompt and all 240 prompts from a freshly trained frozen model. Use five warmups followed by 101 measurements per method, alternate order and repeat in three release processes. Require identical motor ticks. Keep the CPU, existing Metal and new Metal 4 experiments separate. A shorter encoding interval only warrants migrating this workload if elapsed latency improves too. Record variation even if it undermines the headline.

## Reserved results

### Agreement and frozen query costs

[Worlds 111001–111004](results/metal-lanes.jsonl) reproduced all 996,480 ticks per engine. Both teachers, untrained models, shuffled feedback, unfamiliar prompts and timing changes were included. The CPU-only build reproduced the published counts and digests byte for byte. The tests check missing partners, clamping, co-firing outputs, a reaction to their union, the 24-tick delay and overload even when the excess arrivals lie beyond the last output tick. The detector projections came from the existing [quiet-supervised circuit](return-path.md). The comparison includes no new learning rule, language parser or desired-answer exception.

[World 111001, warm inference](results/metal-lanes.csv). Five warmups, 31 timed submissions per launch, three launches. CPU packet workers used eight equal slices of 30 inputs, a channel pair per worker, and returned the traces and counters to the caller in stream order. No model updates were in progress. Results include dispatch, waiting and reading all returned data. Graph compilation, GPU pipeline creation, buffer allocation on the device, loading the graph and preparing inputs were outside the clock. Host result vectors and CPU result assembly were inside it.

| Engine | One prompt | p95 | Batch of 240 | p95 |
|---|---:|---:|---:|---:|
| CPU packets, one thread | **3.0** | 4.6 | 575 | 621 |
| CPU packets, eight workers | — | — | **118** | 197 |
| Metal packets | 509 | 1,350 | 966 | 3,178 |
| Sparse SIMD history | 346 | 661 | 413 | 1,032 |
| Full SIMD scan | 921 | 1,573 | 1,418 | 2,618 |
| Adaptive SIMD history | 365 | 768 | 403 | 898 |

For one prompt the GPU command interval fell from 279 to 129 µs with sparse histories, and the wall median fell by 32%. The original CPU packets still won by a wide margin. The two best GPU batch times overlap across launches. In fact the adaptive version chose **zero** full ticks on these learned prompts. It visited exactly the same contacts as sparse traversal. We have no evidence here that switching helped ordinary conversations. The higher throughput of eight CPU workers also changes how we interpret [the earlier single-thread comparison](dispatch.md). The workloads differ because the earlier study included a teaching pass.

### How simultaneous firing changes the best traversal

The second fixture holds the graph at 544 emitting detectors and the query at 64 ticks. Each active burst is followed by a free tick, for 32 bursts per run. The host deliberately controls how many one-bit sources fire. This tests hardware load. It measures no language skill. The GPU checks every required mask and produces the full spike stream. Each activated list has either two or 32 outgoing edges. The mixed case visits each burst size from 1 through 32 once in shuffled order with a freshly shuffled set of sources.

| Active sources per burst | Outgoing edges per source | Sparse visits | Full visits | Sparse µs | Full µs | Adaptive µs |
|---|---:|---:|---:|---:|---:|---:|
| 0 | — | 0 | 34,816 | 353 | 919 | 386 |
| 1 | 2 | 64 | 17,408 | 394 | 634 | 409 |
| 1 | 32 | 1,024 | 17,408 | 410 | 671 | 425 |
| 4 | 2 | 256 | 17,408 | 455 | 544 | 474 |
| 4 | 32 | 4,096 | 17,408 | 463 | 557 | 472 |
| 16 | 2 | 1,024 | 17,408 | 558 | 405 | 415 |
| 16 | 32 | 16,384 | 17,408 | 609 | 512 | 521 |
| 32 | Both | 17,408 | 17,408 | 923 | 538 | 546 |
| Mixed | Both | 8,736 | 17,408 | 603 | 472 | 478 |

With silence there is no clamp, so full traversal runs on all 64 ticks. On ordinary bursts it runs on 32 free ticks. In the mixed condition the adaptive estimate chose a full scan for 24 of 32 free ticks, with 13,608 visits. The fastest fixed method beat adaptive on every uniform burst size here. The winner changed between four and 16 active sources in both degree classes. A threshold chosen for this graph should not become a universal scheduling rule.

A useful pair of cases has exactly 1,024 sparse visits. One long list took 410 µs and 16 short lists took 558 µs. Both had the same total edge work, but the latter needed far more separate list operations and had fewer active lanes in each block. These are software counts. They cannot tell us how many bytes moved through the memory system or what fraction of the hardware was busy.

### Metal 4 submission

Apple's [command queue](https://developer.apple.com/documentation/metal/mtl4commandqueue) supports explicit residency. The [native test](../scripts/MetalSubmission.swift) installs one residency set containing the graph, input, trace, counts and tick limit. It binds their GPU addresses to a reusable argument table. The existing API binds the same buffers directly. Both use one compiled kernel and one command per cycle. The host waits on a semaphore signaled by the corresponding completion callback, checks errors and reads the elapsed GPU time from the command or [Metal 4 feedback](https://developer.apple.com/documentation/metal/mtl4commitfeedback/gpustarttime). A fresh sentinel overwrites the trace and counters before each timing interval so a skipped dispatch cannot reuse a passing answer.

A pipe supplies only a synthetic test case from Rust to Swift. The original Wave traces and CPU work counts remain on the host. Nothing is read from a user session or saved as a checkpoint. For one query the prompt rotates on every trial. For the batch all 240 prompts are used. Each size has its own warmups and is measured in a separate block, so compare APIs **within each size**. Host encoding starts after the input copy and ends at commit return. Wall time includes the copy, command, wait and output copies. Command and host intervals may overlap. Pipeline and table creation are excluded.

[World 112001](results/metal-submission.csv), release medians over three launches of 101 timed trials after five warmups. Both paths also passed the Apple validation layers on world 42.

| Queries | Command API | Encode and submit | GPU interval | Wall median | Range of wall medians | Wall p95 |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Original | 8.38 | 196.08 | 410.17 | 326–413 | 752 |
| 1 | Metal 4 | 8.46 | 195.75 | 406.00 | 325–410 | 547 |
| 240 | Original | 8.83 | 106.12 | 343.67 | 328–358 | 474 |
| 240 | Metal 4 | 7.96 | 105.67 | 341.21 | 332–363 | 541 |

The wall medians differed by about 1% or less. The ranges overlap and p95 moved in opposite directions across batch sizes. These results give little reason to migrate a single synchronous command for latency alone. They say little about a long queue of independent commands or systems managing thousands of resources. The Swift and Rust studies use different fixtures and host paths.

## What we should carry forward

* Keep the CPU reference and the eight-worker control. Test any wider GPU representation against both. A batch improvement over one CPU thread is insufficient evidence of a hardware advantage.
* Organize work around the number and size of active lists. Compare grouping short lists together with assigning one lane group per list. Test larger vocabularies, signed updates and sustained activity before choosing an architecture. The 32-source restriction prevents using this prototype unchanged for a larger language.
* Measure bandwidth and energy independently. Apple's [memory bandwidth guide](https://developer.apple.com/documentation/xcode/measuring-the-gpus-use-of-memory-bandwidth) describes hardware counters in Instruments and the Metal debugger. Only timestamps were exposed through the programmatic counter-set query on this device. The local power sampler required elevated privileges and we did not collect energy. Apple's [current Metal guide](https://developer.apple.com/wwdc26/guides/metal/) also discusses newer accelerators. None of the results above rely on M5-specific hardware.
