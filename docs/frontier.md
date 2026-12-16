# What should a silent neuron cost?

**A much bigger network can send exactly the same number of signals and still take longer.** On an Apple M1 Max we increased a frozen graph from 1,187 to 303,872 emitting detectors. With the same prompts, exactly 6,960 packets were scheduled and 82,320 outgoing connections visited per 240 replies in both graphs. Finding which input assemblies had fired was the part that grew. Choosing where to start a search using activity measured during teaching helped.

For a single warm query, the new CPU engine took **1.83 µs** against **9.12 µs** for the reference and **344 µs** for Metal. At 240 independent queries per submission the new CPU and GPU times were close. These are short synthetic prompts with fixed word boundaries. This study tests execution of a learned circuit. It cannot establish conversational ability, energy savings or a cost advantage over an LLM.

The [hardware follow-up](metal-hardware.md) compares the packet engine to 32-lane spike histories, dense traversal and a multicore CPU. On Metal the current `frontier` command verifies all three lane schedules in addition to the original backends. The graph expansion benchmark still uses the original packet layouts.

## Try the same lesson on three engines

Use the `research/sequence-memory` branch. On a Mac with Metal, in the root of the repository, run

```sh
cargo build --locked -p brain-lab --example sequence
target/debug/examples/sequence wave --quiet --backend reference < examples/wave.txt
target/debug/examples/sequence wave --quiet --backend packet < examples/wave.txt
target/debug/examples/sequence wave --quiet --backend metal < examples/wave.txt
```

For CPU only, build with `--no-default-features` and use the first two backends. The [lesson](../examples/wave.txt) teaches two orders. The first two queries pair names never shown together. The last query shows a failure on an unfamiliar name. The three backends produced byte-identical output here.

To keep teaching after the demo, use `cat examples/wave.txt - | target/debug/examples/sequence wave --quiet --backend metal`. Each plain line teaches and each line beginning with `>` starts a read-only query. The host supplies case-sensitive whitespace boundaries, a seeded code per word, one line marker, a two-tick cadence and an observation window of 36 ticks after the prompt. The optional quiet lessons include 24 blank ticks after a line. See [what the network actually learns](return-path.md#what-was-supplied). Nothing is saved when the process ends.

The original CPU backend remains the default and supports the pathway interventions. The new backends support the intact circuit. **Teaching for these three backends runs on CPU.** See [resident Metal updates](live.md) and [GPU scheduling](dispatch.md) for the later live backends. A lesson invalidates the previous snapshot. The next query compiles the learned projections and the Metal backend uploads them once. Another query reuses the snapshot. The console still allocates input and trace buffers per query. A failed upload, dispatch or queue overflow is an error. There is no silent fallback.

## How activity chooses the next work

```mermaid
flowchart TD
    S[External spikes] --> F[Channels firing now]
    F --> A[Check only assemblies indexed under those channels]
    A -->|All required contacts present| Q[Queue one reference per occupied delay]
    Q --> D[Due packet references]
    D --> P[Visit outgoing detectors and check any required partner]
    P --> M[Strongest projections fire together]
    M -->|Internal spikes| F
    M --> T[Record every tick for later inspection]
```

A detector might require one burst from five ticks ago and another from two ticks ago. The first burst puts a packet on the wheel for tick five. A matching burst three ticks later puts its two-tick packet in the same slot. The detector can now fire. If either packet is absent it cannot. Other detectors sharing the same source and delay reuse the same packet.

1. The [exporter](../crates/brain-core/src/sequence/delay/wave.rs) takes a frozen snapshot of all detectors with a complete positive motor projection. A row whose current weights cannot emit anything can be omitted until learning resumes. No query, answer list or evaluation metadata enters compilation.
2. The [compiler and CPU executor](../crates/brain-core/src/frontier.rs) store flat arrays of 32-bit words. An assembly sits under one of its mandatory input channels. The baseline uses the lowest numbered contact. The alternative counts channel occurrences on **observed training events only**, including the ending, and picks the least frequent required contact with ties going to the lowest number. The chosen index changes which rows are examined. Every contact must still be present.
3. When an assembly fires, one address per distinct outgoing delay enters a wheel with 24 slots. At delivery, each edge is visited from exactly one source packet. A paired edge tests whether its partner packet is present in that same slot. This replaces individual destination counters for this binary rule. There is no threshold approximation. A slot can hold at most 64 packets. Silent ticks still cost clock steps. A clamped tick consumes its pending slot without generating a motor output.
4. The [Metal kernel](../crates/brain-gpu/shaders/frontier.metal) uses one SIMD group per stream. Threads share the wheel and reserve slots with atomic increments. Barriers separate delivery, clearing and scheduling. Within a stream, lanes test outgoing detectors and candidate input masks in parallel. The maximum strength and bitwise union of tied winners are independent of insertion order. A collision propagates without decoding. No thread on the CPU reads words between ticks.
5. The [Metal host](../crates/brain-gpu/src/frontier.rs) uploads a graph and submits an entire batch with one dispatch. The [console](../crates/brain-lab/examples/sequence/propagation.rs) displays a vocabulary match only after the run. The benchmark keeps its allocated trace buffers between submissions.

The motor projections, timing and coincidences come from earlier teaching. The index, inhibition rule, queues, saturation bounds, packing algorithm and scheduling are engineered. This version has no background spikes, continuous voltage, signed current integration, online GPU plasticity or live page migration. It reorganizes a **read-only snapshot** according to observed channel activity. It does not measure communication between arbitrary pairs of neurons.

## Design before implementation

Start with the behavior we want. A conversation should change a small part of a persistent network. A new sound should wake only its immediate contacts. Signals already in flight should keep moving while the speaker pauses. Two routes arriving together can agree, compete or cancel. An output may start the next event without a host choosing a word. The system should be able to go quiet. Memory capacity should cost storage. Firing, transmission and learning should cost work.

I would separate the brain into three kinds of state.

* **Long-lived connections.** Give a cell a stable identity and keep its frequently used outgoing contacts together. Each contact has a destination, delay and efficacy. Incoming contacts that often coincide can share a detector. A local observation changes eligible contacts. A small set of recent edits can coexist with immutable pages. Replace a page at a safe boundary and keep old pages until their pending events finish.
* **Activity.** Keep the time, pending transmissions, short-lived currents and inhibition separate from the connections. Queue a reference to a group of contacts that all arrive together. Advance from due signals to new firings. Sum simultaneous evidence before making a decision. A connection with no excitation should need no per-turn clearing. Time-dependent cells will need an explicit wake-up for a predicted spontaneous crossing or a lazy update on the next input.
* **Physical placement.** A cell's meaning should survive a move. Use measured traffic to guide addressing and, later, page placement. Charge the cost of counters, migration, indirection, simultaneous readers and updates. If reorganization would not pay for itself under the actual workload, leave the pages alone.

These are design goals. Start with a fresh execution engine for the smallest useful case. Preserve the old model as a source of **learned connectivity and an independent oracle**. This separates a hardware question from inventing another learning rule. No external architecture survey in this stage. No originality claim.

### First executable slice

Use a synchronous binary circuit with input assemblies, single or paired delayed coincidence, strongest-drive competition and recurrent motor spikes. Compile the [quiet-trained two-cue network](return-path.md) after learning. Exact projections at this instant can be cached. A future teaching update requires a new snapshot. Keep the 180 live channels in six 32-bit words, leaving 12 channels for interference controls. Every input assembly nominates one required spike to find its outgoing contacts. Verify all contacts before firing. Let a firing assembly enqueue a packet reference per occupied delay. A pair of packets activates a detector only if both arrive on the same tick. Store each detector under one of its incoming packets, checking the other at delivery. This is a specialized implementation of threshold two. Project all tied strongest winners by union. At most 64 packets may arrive per tick in this prototype. Exceeding a limit must give a visible error. Do not truncate or retry on a different backend.

The CPU and Metal implementations should both run the entire query without a host-side prediction loop. On Metal, keep one cooperating group per independent stream and parallelize the destination tests inside it. Submit a batch once. This favors multiple simultaneous streams. Do not describe throughput per stream as the latency of an interactive reply.

### Tests fixed before measuring

Develop with seed 42. Reserve 108001–108004. Use both opposite teachers, the same synthetic 288 lessons and 240 unseen prompts per teacher, shuffled replies within cue, empty learning, an unfamiliar first name, an unfamiliar cue and a one-tick timing shift. Check the exact motor bits at every tick, including silence and extra firings. Independently test simultaneous winners, missing partners, a wrap at the maximum delay and explicit queue overload. A single mismatched tick rejects equivalence. This is frozen inference. Forecasts, the simpler table and the causal learning controls are covered by the [learning study](return-path.md). Repeating its answers makes no new learning claim.

On the first reserved world and first teacher, compare the old CPU circuit, new CPU execution and Metal with one and 240 queries per submission. Report warm wall time including output retrieval, model storage and setup separately. Compare 1, 16 and 256 copies worth of connectivity. Extra copies use different sensory masks with a required channel absent from ordinary lessons. Keep them reachable. Compare indexing the same graph by a shared input versus an input rare in the lesson stream. Count candidate tests, packets and outgoing detector visits. Require zero extra packet or detector visits from dormant copies. Count extra input checks separately. No claim of flat latency from flat event counts. Record any crossover, slowing, queue limits and the cost of repacking. Software counts are not hardware memory traffic or joules. Energy and a wider external comparison remain separate questions.

### Development and a harder control

In world 42, all 249,120 ticks agreed. For the 240-prompt batch, indexing by a rarely active channel held candidate checks at 2,800 while lowest-channel indexing rose from 11,240 to 1,976,520 with 256 copies. Both sent 6,960 packets and visited 82,320 projections. The large saving has a simple possible explanation. Every added mask contains an input never used in teaching. A less convenient population may share every channel with the active graph.

Keep the original comparison. Before running the reserved seeds add a second control at 256 copies with all 20 spikes drawn from the **same 180 channels**. Check that each layout gives the same output and workload beyond the candidate stage as before. A separate stimulation of one extra source must produce activity. Preserve extra checks or slowdowns. Take three launches of the benchmark. Within each launch use five warmups and the median of 31 wall-time samples. Report the median of the three medians and the range. Use pre-encoded inputs and return full traces. No speed criterion for accepting equivalence.

## Reserved results

### Agreement

The [evaluator](../crates/brain-lab/examples/sequence/eval/continuation/propagation/frontier.rs) compared 23,040 traces across worlds 108001–108004. There were **zero motor mismatches in 996,480 ticks** on each new backend. The new CPU and GPU implementations also agreed on all per-stream candidate, packet and detector counts. Each world used two opposing teachers, three teaching conditions, four probe conditions and 240 prompts per condition. Ordinary, unfamiliar-name and unfamiliar-cue traces ran for 43 ticks including input. Pause traces ran for 44.

The [per-world report](results/frontier.jsonl) contains aggregate counts and a SHA-256 digest of each complete output stream in little-endian word order. The empty models stayed quiet. Both ordinary and shuffled teaching elicited activity on all 1,920 unfamiliar-name and 1,920 unfamiliar-cue probes **per teaching condition**. Emitting the same spikes as a reference includes reproducing its errors. There was no new test of generalization or online learning here.

### Time and work

The [timing harness](../crates/brain-lab/examples/sequence/eval/continuation/propagation/frontier/timing.rs) used seed 108001, teacher A and the locked dev build with optimization level 2. The first ordinary probe measures one interactive stream. The other condition runs all 240 ordinary probes in their existing order. Times below are microseconds for **the entire submission**. The CPU uses a single calling thread. Metal runs independent streams in parallel. Each backend returns every tick. Times include the synchronous wait and readback, excluding text processing, compilation, graph upload, scoring and lesson time. The new engines also return counters. The [full summary](results/frontier-cost.csv) reports min, median and max of the three launch medians in nanoseconds.

| Connectivity | Index | Checks per 240 | CPU, 1 | Metal, 1 | CPU, 240 | Metal, 240 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original | Lowest channel | 9,280 | 1.92 | 567 | 519 | 493 |
| Original | Least active | 2,800 | 1.83 | 344 | 490 | 487 |
| 16× tagged | Lowest channel | 139,360 | 2.38 | 359 | 613 | 509 |
| 16× tagged | Least active | 2,800 | 1.92 | 349 | 489 | 481 |
| 256× tagged | Lowest channel | 2,256,960 | 9.38 | 557 | 2,302 | 830 |
| 256× tagged | Least active | 2,800 | 1.92 | 631 | 497 | 489 |
| 256× shared | Lowest channel | 2,244,360 | 9.38 | 813 | 2,220 | 839 |
| 256× shared | Least active | 215,400 | 2.46 | 569 | 670 | 577 |

The original reference took 9.12 µs for one and 2,385 µs for all 240 on the unexpanded model. Only the new executors saw the extra connectivity. A new layout can save many candidate reads without a reliable latency win on Metal. In the base case, the 240-query ranges were 490–491 µs for CPU and 480–492 µs for Metal. The single-stream results strongly favor CPU. On the largest shared-input graph, Metal's median for 240 was lower, but its 497–782 µs range overlapped CPU's 640–674 µs. These are three runs on one laptop with a fixed order of conditions. No universal crossover point follows.

Each extra copy preserves delays, weights and output patterns but remaps the required **sensory** masks. The tagged version draws 19 channels from the usual 180 and adds one of the 12 spare channels. The shared version draws all 20 from the usual 180. Both use fixed random seed 173. The executor sees no population tags or active-bank ID. A separate check activated a remapped source on both backends. These are artificial memory loads, not 256 independently trained skills.

Each ordinary batch scheduled 6,960 packets and visited 82,320 outgoing projections across all sizes. With tagged inputs the least-active index held the candidate checks constant too. With shared inputs even that index grew from 2,800 to 215,400. It still eliminated **90.4%** of the candidate checks relative to the lowest-channel layout at that size. The remaining input search is real work.

### What it costs to keep learning

The original 2,438 recruited detectors exported 1,187 emitting projections. The packed representation occupied 42,060 bytes at 1×, 649,920 at 16× and 10,375,680 at 256×. The wheel and counts use 6,240 bytes per active stream in the kernel. Inputs, trace buffers, counters, allocator overhead, compiler scratch space, the host vocabulary and the entire trainable CPU state are additional. In particular, the packed representation cannot replace the signed weights and quiet-only offsets for later corrections.

For the original least-active layout, export took a median 133 µs, packing 157 µs, and upload 22 µs. At 256× with shared inputs, packing alone took 73 ms and upload about 0.97 ms. The copies are constructed outside the timer. The original CPU can answer immediately after a lesson. For a session alternating teaching and a single query, rebuilding the snapshot can cost much more than executing it. The next useful experiment is to update only changed pages and check every post-correction trace against a full rebuild. Count rebuild work, newly occupied storage and any stale answers.

No direct energy or memory-bus measurements were collected. The local power sampler required administrator privileges. Work counters describe algorithmic load only. A fair energy comparison would need matched predictive quality, training and inference workloads, idle power and repeated measurements.

## Reproduce the validation

```sh
cargo test --locked -p brain-core frontier::
cargo test --locked -p brain-lab --example sequence
cargo test --locked -p brain-gpu --lib frontier::
cargo run --locked -p brain-lab --example sequence -- frontier --seed 108001 --seeds 4
target/debug/examples/sequence frontier --seed 108001 --bench
```

The third command requires Metal. For CPU validation on Linux, use `python3 scripts/check-sequence.py --group propagation`. It also checks the earlier behavioral reports. On macOS the default build of `frontier` checks both execution engines. With `--no-default-features` only the CPU path runs. The program announces the selected checks on standard error. To repeat the timing protocol use the last command three times in separate processes with `--json`. The first row contains the world check. The next 16 rows contain per-layout medians and separate setup timings. Compare work counts exactly. Wall time will vary.
