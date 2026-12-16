# Can one spike train keep a SIMD group busy?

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
