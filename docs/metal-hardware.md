# What does a single stream cost on Apple silicon?

## Protocol before implementation

Freeze the learning rule. The earlier [dispatch study](dispatch.md) timed a command containing teaching and inference together. Find out which pass consumes the time. Then compare two ways of computing the same delayed coincidences within a single SIMD group, with the existing packet executor as a control. This is a hardware experiment. A faster result cannot change the evidence for learning.

### Measure both passes

Probe the device for counter support. On this M1 Max the Metal counter sets expose a GPU timestamp at stage boundaries. Record the boundaries of the two sequential compute passes in one submission. Use paired CPU and GPU clock samples to convert intervals. Report missing samples. Time an otherwise identical run without counter attachments to reveal the cost of instrumentation. Do not treat pass times as isolated instruction counts or compare instrumented wall times to uninstrumented wall times as a speedup.

Run the [combined split-bit schedule](dispatch.md) with all 288 lessons, followed individually by 1, 16 or 240 rotating held-out prompts. Rotate the order of measured and plain execution with a single-thread CPU control after each lesson. Require identical raw outputs and event counts at each step and identical final weights and projections. Use development seed 42 and reserve 111001. Use three fresh release processes. Report medians and p95 for elapsed time, median command and pass intervals and CPU preparation time. Keep any failures.

### Move short histories into SIMD lanes

The packet implementation uses atomics and a threadgroup timing wheel. Test a different physical layout for a **frozen** small graph. Give each of 32 lanes one distinct sensory assembly. Each lane retains the last 24 matches as bits. A delayed contact can then read the relevant bit from another lane. Every source checks all required spikes, including when several words collide. Preserve all ties and feedback. Never decode a word during a query. Reject an oversized graph explicitly. A lane is storage for a bit pattern. It has no assigned linguistic role.

Compare a full scan of emitting detectors to a sparse traversal of only due source lists using the same match histories. Keep identical clamps, 24 delays, 64 simultaneous arrivals, inhibition and full output traces. Test synchronized bursts, maximum delay, missing partners, simultaneous winners, reactions to collisions, capacity failures and directed recurrent activity. Compare against the CPU packet engine, the original CPU Wave where applicable and the existing Metal packet executor. One differing spike rejects equivalence. Compare logical scheduled packets and sparse edge visits. Count work for the full scan independently.

On reserved worlds 111001–111004 repeat the [frozen protocol](frontier.md) with two opposite teachers, empty and shuffled lessons, unfamiliar inputs, normal prompts and timing changes. No teaching during these measurements. On 111001 measure warm queries on the first teacher at one and 240 streams with fixed input traces. Separate one-time preparation from inference. Also vary actual simultaneous firing within one stream, independently of fan-out. Use a fixed graph size, short and long outgoing lists, a silent control, and a sustained workload. All backends must return the same bursts, including periods of no activity. Use three process launches with rotating execution order, five warmups and 31 samples each. Include dispatch, synchronization and fetching the raw traces. Report launch medians and tails. A sparse advantage needs lower wall time on the same hardware and input. Count logical work separately from bandwidth. No energy comparison without an actual energy measurement.
