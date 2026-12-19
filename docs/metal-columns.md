# How many GPU threads should share one recurrent decision?

## Protocol before implementation

The [last study](metal-grouping.md) found a narrow advantage on 240 independent sustained streams. A user waiting for one answer cannot supply 239 independent conversations. Test parallelism inside a single dependent stream instead.

Use the primary recruitment circuit from the separate Brain Lab event experiment. It evaluates **32 columns × eight branches** per input byte, regardless of population size. Use the same algorithm with plastic incoming contacts and with fixed incoming wiring. Both learn their motor synapses. Neither is the later multi-output, plasticity or relation experiment. Keep all model choices fixed. Compare a portable CPU implementation and Metal threadgroups of 32, 64, 128 and 256 threads. These assign one, two, four or eight cooperating lanes per column. Each learns online on its own resident population, in presentation order. Only frozen requests may run in independent groups.

### Rejection tests

Develop on seed 42. Compare the portable reference directly against the sibling Rust circuit, including complete population state. Compare every returned column ID, every prediction made before feedback and every cell word against the reference, including errors, ties, silence and diagnostic bits. Include changing teachers on identical inputs, repeated requests, probes with a new first byte, a distracting extra byte, partial commands and learning disabled. Verify that tracing can be turned off without changing predictions or updates. No scoring or expected activity inside a kernel. Reject a path on any mismatch. Run Apple's API and shader validation separately from timing.

Reserve seed 116001 for verification of 4,096, 1,048,576, 16,777,216 and 268,435,456 cells. The largest population is 2 GiB per replica. Repeat online and read-only checks at each size. Report the amount of verification, including full-state comparisons. This tests the address space and recurrence. It cannot establish capacity from a short run.

### Timing and cost

Reserve seed 117001. Time release builds in three processes with five warmups and 31 measured repetitions, rotating execution order. Use the same four sizes and both wiring rules. Compare a single teaching request, a chain of 64 dependent lessons in one submission, one frozen request and 256 independent frozen requests. Use 12-byte synthetic inputs. Include a single CPU thread for all cases and eight persistent CPU workers on the frozen batch. No reordering of updates to manufacture parallelism. Use the same input and teacher sequence in every arm. Check each prediction and compare complete state after the changing and frozen phases. No CPU simulation, spike readback or state audit inside a GPU timing. Include ordinary host input writes, encoding, submission, waiting and returned predictions. Record GPU command intervals, end-to-end medians and p95, per-launch medians, population and auxiliary buffer sizes. Separate setup from response time. Calculate throughput for the whole request stream. Do not convert elapsed time into energy.

The primary comparison is the **64-lesson plastic chain** at the largest size. Require lower wall medians than 32 threads in all three launches to call a wider schedule a consistent improvement there. Compare the fastest GPU time against the CPU separately. Keep slower cases. Use the one-request and frozen measurements to test whether the conclusion transfers. No new learning or conversation claim follows from an execution speedup.
