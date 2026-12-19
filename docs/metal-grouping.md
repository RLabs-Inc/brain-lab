# Can one spike train keep a SIMD group busy?

**Over 512 free ticks, the same 32 active connections took 4,922 µs or 1,306 µs on the GPU depending on which end of each pair owned the work.** After sharing those active connections across lanes they took 1,078 and 1,083 µs. We changed only scheduling and layout. The network produced the same spikes.

A stronger CPU control changed the hardware decision. At 128 independent streams of continuous activity, Metal beat our packet CPU. Giving the CPU the same compact graph put eight workers back in front. At 240 sustained streams Metal kept a small lead. For the short prompts produced by our trained circuit the CPU won at every tested size.

Read the [measured results](#results-on-apple-m1-max), the [stronger CPU comparison](#what-survives-the-stronger-cpu-comparison) or the [engineering decision](#engineering-decision). This is an execution study with synthetic workloads. Neither of the two sustained patterns was learned.

## Reproduce

On the research branch with a Metal-capable Mac and a 32-lane pipeline, run the three reports separately. Each report command builds the release example and starts three processes. Use an otherwise idle machine and compare methods within the same report.

```sh
cargo build --locked --release -p brain-lab --example sequence
target/release/examples/sequence frontier --seed 113001 --seeds 4
python3 scripts/metal-report.py grouping > target/local-grouping.csv
python3 scripts/metal-report.py concurrency > target/local-concurrency.csv
python3 scripts/metal-report.py matched > target/local-matched.csv
```

For a single pass, use `target/release/examples/sequence hardware --matched --seed 115001`. The earlier two sweeps use `--grouped --seed 113001` and `--concurrency --seed 114001`. The [device suite](../scripts/check-metal.sh) checks the shader tests with validation enabled and runs all three experiments. On Linux or without Metal, run the CPU comparisons alone.

```sh
cargo test --locked -p brain-core frontier::
cargo run --locked --no-default-features -p brain-lab --example sequence -- frontier --seed 113001 --seeds 4
```

## Protocol before implementation

The [first hardware study](metal-hardware.md) found that visiting fewer connections sometimes took longer. A burst of 16 short lists took longer than a full scan. But the comparison with a single long list also changed the input, number of packets, matches and outputs. This experiment separates the cost of splitting a fixed amount of work across sources from the effect of changing the circuit.

Freeze all teaching and neural rules. Keep 32 distinct source masks, 24 delays, the 64-packet ceiling, the exact same image format and one Metal SIMD group per stream. Keep feedback and returns to silence. All decisions below are programmed scheduling choices. There is no new trainable state.

### Change who owns the same edge

A contact requiring both A and B at the same tick can be stored under either one. Construct a synthetic circuit with 16 sources on one side and two on the other. Every cross-pair projects a spike. Their union reactivates all 18 sources. Clamp the initial burst once and let the network run for 512 more ticks without intervention. Both layouts have the same 32 pairs plus 512 dormant pairs. Keep the same input masks and lane numbering, delays, strengths and projections. The only difference is which endpoint indexes the 32 active edges and the resulting storage order.

* Sixteen lists of two edges take 16 steps if a group handles one list at a time.
* Two lists of 16 take two steps by the same method.
* A lane handling one source at a time should reverse that imbalance.
* Pooling the active edges before assigning lanes could reduce both cases to a single step per tick. Count the cost of pooling in the timing.

Require complete, identical raw traces, 18 packets per tick and 32 sparse visits per free tick across orientations. Reject a silent or clamped imitation of the recurrent activity. The recurrence is constructed to control workload. It is no evidence of learning.

### Two additional GPU schedules

1. **Striped**. Give each lane its own source list. Process one edge per active lane in parallel. Long lists will hold back short ones.
2. **Packed**. Use prefix sums of active list lengths to form a temporary contiguous numbering. Assign 32 consecutive numbers to the lanes and recover the corresponding contacts. Measure the bookkeeping cost even when few lists fire.

For both, a round takes the earliest due delay of each source with work remaining. Repeat until there are no due primary lists. Preserve ties, partner-only arrivals and overload beyond the observation window. Check simultaneous delays, partial groups, empty lanes and irregular degrees. Use independent CPU spike and work checks outside the clock. Compute the number of logical 32-lane edge evaluation steps from the reference trace. These counts exclude control flow, prefix operations and actual memory transactions.

### Controls and decision rule

Retain the CPU and Metal packet engines, original sparse, full and adaptive histories, and eight CPU workers for 240 streams. Repeat the learned single prompt and 240-prompt batch, the silent, regular and mixed bursts from the first study, and the paired recurrent layouts above. Verify both teachers, empty and shuffled lessons, unfamiliar inputs and timing perturbations on worlds 113001–113004. Develop on 42. Use 113001 for timing with five warmups and 31 measured submissions per method, rotating method order in each of three fresh release processes. Include synchronization and trace readback. Report command intervals, wall medians, ranges and p95. Keep failures and slower cases.

Any spike or count mismatch rejects the implementation. The primary test of packing is lower median **wall time than both sparse and full** on the sixteen-list recurrent layout across all three launches. Check for a reversal on the two-list layout. Compare the learned prompts separately before recommending any default. A benefit on a constructed circuit cannot establish a gain in conversation, live learning, or energy efficiency.

## Follow-up protocol for independent streams

The initial three launches on 113001 met the sixteen-list test. Packing still took 1,078 µs against 120 µs on one CPU thread. On the 240 learned prompts eight CPU workers took 157 µs against 287 µs with packing. The next question is whether a sustained, varying pattern can ever give the GPU enough simultaneous work to change that ordering.

Keep the same 544-row synthetic graph but advance each of the 16 left projections by one position on a ring. Sample ten of the 16 initial left bits and activate both right bits. Each active left bit and the first right bit produce the next left bit. Each active left bit and the second right bit regenerate one of the two right bits by parity. Ten active positions guarantee that both parities occur. Check the complete trace against the mathematical rotation outside the clock. Use 240 different orbits with period 16, excluding all phase copies, and vary their initial phases. Send only the initial stimulus. Expect 12 packets per tick and 20 edge visits per free tick for the sparse methods.

Use development seed 42, reserve 114001, and sweep 1, 8, 32, 64, 128 and 240 independent streams. Include the same sizes of actual learned prompts as a separate control. Use prefixes of the same inputs. Retain all methods, timings and three-launch rules above. Include the eight-worker packet CPU for each multiple of eight. Only count a GPU win over the CPU implementations at sizes where the packed method beats both CPU medians within **each** launch. Report disagreements and tail latencies. A synthetic throughput result applies to independent streams of sustained activity on this simulator. It does not shorten a chain of dependent ticks or prove an advantage over other CPU algorithms.

## Challenge the CPU comparison

At 128 and 240 sustained streams packed Metal beat both packet CPU measurements in all three launches. At 64 it lost once. The CPU still searches a list for the other endpoint of a pair, whereas the GPU tests one bit. Is the result specific to that CPU representation?

Add a portable CPU interpreter of the **same immutable image** used by Metal. Use one 32-bit set of matching masks per delay, sparse primary traversal and a direct bit test for the partner. Also build a CPU mask index for each of 24 input byte positions. For every possible byte store a 32-bit set of sources whose requirements at that position are satisfied. Intersect the 24 sets. These are programmed bit operations derived from connection geometry. No entry contains an output, trajectory or prompt. Charge the extra 24 KiB and construction time to the CPU representation.

On development seed 42 and fresh seed 115001 repeat the concurrency sizes and fixtures. Compare one and eight workers for **both** CPU representations and the same packed and striped GPU kernels with the same wall-time rules. Require every trace and work count to match, including partner-only arrivals and overflow checks. Keep the original CPU controls. Recheck the GPU win against every CPU median within each of three launches. No CPU or GPU code may recognize a specific circuit or waveform.

In development on seed 42, the CPU history at 240 sustained streams took 1.61 ms on eight workers against 3.62 ms for packets. With just the two new GPU kernels interleaved with the CPU controls, packed Metal took 2.99 ms versus 1.49 ms in the earlier development sweep. This change in timing has no established cause. Keep **all six GPU methods** in the matched comparison on 115001 to retain the original controls. Compare methods within a run. No adjustment for clock rates.

## Implementation and checks

A SIMD group runs a common instruction stream. Apple describes the tradeoff in [Creating threads and threadgroups](https://developer.apple.com/documentation/metal/creating-threads-and-threadgroups) and demonstrates [cross-lane operations](https://developer.apple.com/videos/play/wwdc2022/10159/?t=6m17s). The [shader](../crates/brain-gpu/shaders/lanes.metal) requires a pipeline width of 32 and uses the SIMD lane index. Each source keeps its own recent match bits. All lanes still participate in every shuffle, including lanes padding the last group.

For example, suppose the active lists have lengths 2, 0, 3 and 1. Other lanes have zero length. An exclusive prefix sum gives their starting ranks 0, 2, 2 and 5. The exclusive ends are 2, 2, 5 and 6. Rank 2 belongs to the third list because the first two end at or before that rank. Five cross-lane comparisons find the first end greater than the rank among 32 lists. A final shuffle retrieves the difference between the list's physical address and its starting rank. The shader can now read the contact without building an intermediate edge array. A large list may fill several blocks. Only a valid lane can add a vote. The striped control skips this search and waits for the longest list in each round.

A wave of 16 lists with two edges each illustrates the difference. The numbers below count iterations over contacts on **one free tick**. All three sparse methods visit 32 contacts. A full scan visits 544.

| Active lists | Original sparse | Striped | Packed | Full |
|---|---:|---:|---:|---:|
| 16 × 2 edges | 16 | 2 | 1 | 17 |
| 2 × 16 edges | 2 | 16 | 1 | 17 |

The [host evaluator](../crates/brain-lab/examples/sequence/eval/continuation/propagation/frontier/hardware.rs) reconstructs each round from the CPU reference spikes, separate from inference. The CSV field `steps` sums the logical iterations across ticks and streams. It cannot measure physical occupancy or memory bandwidth. The shader returns its own source checks, packet counts and visits alongside the trace. The evaluator compares those totals with the reconstruction. Neither the ledger nor expected answers enter the device graph.

[Four fresh worlds](results/metal-grouping.jsonl) matched all **996,480 ticks per implementation**. The checks cover both teachers, shuffled lessons, empty training, altered timing and unfamiliar inputs. The CPU-only run reproduced the same report. A separate device test puts a distinct motor bit on every edge and checks 256 combinations of active lanes at two delays. This catches errors that a redundant projection might otherwise hide. The CPU tests remove each of 192 bits in turn and check the 24th delay, ties, missing partners and the 65th arrival, including arrivals beyond readout. Matching the original learner reproduces its mistakes too.

## Results on Apple M1 Max

Release binary, macOS 26.4.1, 32 GPU cores and eight CPU workers without affinity assignment. Every timing below is **microseconds for the whole batch**. Medians and nearest-rank p95 values are each summarized by the median of three launches. The CSVs retain the individual launch medians for paired comparisons. Upload, compilation, worker startup, stimulus generation and scoring were outside the clock. Input writes on Metal, command submission, waiting, worker communication, output allocation and collection of the complete trace were inside. Inputs are pre-encoded. There is no text generation or weight update in the timing interval.

### Exactly the same sustained spikes

[World 113001](results/metal-grouping.csv). The circuit fires 18 source masks on all 513 ticks, including the initial stimulus. There are 9,234 scheduled arrivals, with 16,384 sparse visits and 278,528 full visits. Both orientations retain the same feedback and output throughout.

| Engine | 16 short lists | p95 | 2 long lists | p95 |
|---|---:|---:|---:|---:|
| Packet CPU | 120 | 134 | 126 | 132 |
| Packet Metal | 22,986 | 23,432 | 10,281 | 10,561 |
| Sparse Metal | 4,922 | 5,262 | 1,306 | 1,578 |
| Full Metal | 2,587 | 2,860 | 2,551 | 2,871 |
| Adaptive Metal | 2,718 | 3,003 | 1,377 | 1,548 |
| Striped Metal | 1,177 | 1,302 | 3,172 | 3,475 |
| Packed Metal | **1,078** | 1,352 | **1,083** | 1,233 |

Packing beat sparse and full in all three launches on both layouts. On 16 lists it cut wall time by a factor of 4.56 versus sparse and 2.40 versus full. On two lists it beat sparse by only 1.21×. The direction of the layout effect reversed for striped traversal as predicted. Packing was consistent across layouts despite the different indices. The packet CPU was still about nine times faster in the sixteen-list case.

The earlier burst fixture also reversed its result on short lists. With 16 simultaneous two-edge lists, packing took 292 µs, sparse took 532 and full took 383. With 16 simultaneous **32-edge** lists, full won at 506 versus 577 for packed. With one two-edge list sparse won at 285 versus 296 for packed. The cost of pooling can exceed its benefit.

On the learned single prompt, packing reduced 23 logical steps to 15. Wall time moved from 288 to 284 µs. In the second launch sparse won by 2 µs. On all 240 prompts the change was 291 to 287 µs. Eight CPU workers took 157 µs. The learned workload gives little reason to change the default.

### Sustained activity and concurrent prompts

[World 114001](results/metal-concurrency.csv). A deliberately wired rotating pattern supplies 512 free ticks per stream with 20 sparse visits on each. The ordinary learned prompts take 43 ticks and visit 343 contacts over the whole prompt. Stream count, duty cycle, connectivity and duration all matter. These two workloads differ along several axes. Each column is time for the entire batch.

| Streams | Ring CPU ×1 | Ring CPU ×8 | Ring packed GPU | Ring GPU p95 | Learned CPU ×8 | Learned packed GPU |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 113 | — | 1,094 | 1,368 | — | 287 |
| 8 | 878 | 232 | 1,078 | 1,198 | 44 | 283 |
| 32 | 3,505 | 759 | 1,105 | 1,325 | 56 | 284 |
| 64 | 6,929 | 1,264 | 1,133 | 1,533 | 75 | 282 |
| 128 | 13,998 | 2,412 | 1,170 | 1,411 | 97 | 286 |
| 240 | 26,357 | 4,335 | 1,560 | 1,904 | 128 | 299 |

On the ring, the packed GPU command interval was 853 µs for one stream and 837 µs for 128. The CPU time grew substantially over the same range. At 64 streams one launch favored the CPU. At 128 and 240, packed Metal beat the packet CPU controls in all three launches. Striped traversal was even faster at 240, with a 1,503 µs median despite twice the logical steps. At 240 learned prompts, the packed GPU p95 was 803 µs against 180 µs on eight CPU workers. Within the same hardware experiment, load shape changes the ranking.

### What survives the stronger CPU comparison?

[World 115001](results/metal-matched.csv) kept all six GPU methods alongside both CPU representations. The [new CPU interpreter](../crates/brain-core/src/frontier/history.rs) consumes the exact same graph words as the SIMD kernels. For each delay, it holds the past matches of all 32 sources in one word. This transposes the GPU layout, which keeps one source's history per lane. Testing the partner now takes one bit test. The byte index always intersects the compatible masks for the complete 192-channel signal. Time includes the index reads, capacity tracking, feedback and each returned motor burst. Both CPU algorithms use the same eight workers, contiguous equal slices, request channels and result assembly.

| Ring streams | Packet CPU ×8 | History CPU ×8 | History p95 | Packed GPU | Packed p95 | Striped GPU | Striped p95 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 228 | **104** | 172 | 1,053 | 1,180 | 1,147 | 1,495 |
| 32 | 576 | **271** | 342 | 1,071 | 1,277 | 1,167 | 1,491 |
| 64 | 1,037 | **463** | 628 | 1,081 | 1,280 | 1,174 | 1,243 |
| 128 | 1,960 | **864** | 1,154 | 1,124 | 1,501 | 1,226 | 1,431 |
| 240 | 3,621 | 1,582 | 2,130 | 1,448 | 1,799 | **1,411** | 1,759 |

The first tested size where packed Metal beat **every CPU control in all three launches** moved to 240. It took 1,447, 1,448 and 1,469 µs versus 1,570, 1,582 and 1,584 on eight CPU workers using histories. Striped won all three at that size too. For one sustained stream, CPU histories took 47.9 µs against 108.3 for CPU packets and 1,104.5 for packed Metal. The GPU advantage depends on simultaneous independent work.

The first launch showed timing variation, especially at eight streams where packet CPU workers needed 1,487 µs against 225 and 228 µs in the other launches. The CSV retains all three. The 240-stream result is narrow relative to the timing variation seen across different experimental configurations. Changing CPU representation also changes the input index and the set of active delays it iterates. This experiment cannot apportion savings among those individual changes.

| Learned prompts | Packet CPU ×1 | History CPU ×1 | History CPU ×8 | Packed GPU | GPU interval |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.21 | **1.46** | — | 286.54 | 76.75 |
| 8 | 17.75 | **10.42** | 35.75 | 277.71 | 64.88 |
| 32 | 66.71 | **40.00** | 55.33 | 275.79 | 63.25 |
| 64 | 129.63 | 77.54 | **58.21** | 278.25 | 62.63 |
| 128 | 254.04 | 156.04 | **73.63** | 283.58 | 64.08 |
| 240 | 475.54 | 299.29 | **99.83** | 296.88 | 70.63 |

All six learned batch sizes favored a CPU implementation. At 240 prompts, the GPU command interval alone was shorter than the wall time for eight CPU workers. The complete Metal request took nearly three times as long as those workers. The p95 was 331 µs versus 123. One learned prompt is the closest comparison to an interactive turn here. It uses a fixed, trained synthetic circuit and pre-encoded inputs.

**Storage and setup matter.** On the learned graph, the packet CPU payload was 42,060 bytes, the common image was 45,156 and CPU history used 69,860 including the index and active-delay descriptors. Their construction medians were 167, 141 and 254 µs respectively. On the ring the same figures were 20,424, 24,580 and 49,188 bytes and 48, 64 and 147 µs. Each construction time is a single sample per process, summarized over three launches. CPU history includes packing the common image. These figures exclude allocator overhead, model export, device uploads, pipeline startup and transient inputs and outputs. A frozen image must be rebuilt after teaching. Its warm response time cannot predict the cost of an online correction.

## Engineering decision

Keep the compact CPU interpreter as a strong reference for small graphs. Keep both Metal schedulers experimental. A GPU can skip dormant edges and still issue uniform groups of work, but the cheapest schedule depends on how many sources fire together, how their connections are distributed and how much independent activity is available. One stream still uses a single 32-lane group for all ticks. A plausible next test would split the work **within one tick** of a larger network across several groups, measuring the cost of combining simultaneous votes before feedback. That would address the 32-source ceiling and the single-conversation case directly.

The experiment changed no learned projections or training rule. The two recurrent fixtures are explicitly constructed loads. This study measured neither energy nor end-to-end conversational quality. It gives no evidence of a resource advantage over a language model.

The [next study](metal-columns.md) splits the eight candidates of each column across lanes in a different recurrent circuit. It measures full on-device online updates and checks every cell against CPU.
