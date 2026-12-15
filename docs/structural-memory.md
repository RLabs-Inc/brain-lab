# Can the circuit put new cells where they are needed?

## Design before measurement

The [size sweep](sequence-scaling.md) found a capacity bottleneck under a common ending. Test a pool shared by the 180 sensory channels in place of uniform reservation. Allow each channel to recruit context cells as it learns. Keep the activity code, activation threshold, feedback, output synapses and turn boundaries identical. This is programmed structural plasticity in an event-driven model. It does not model biological cell division.

Compare a fixed network with eight context slots per channel, a growing pool of 1,440 context cells with no eviction, the same pool with pressure-triggered pruning, and a growing pool twice as large without eviction. Each includes 180 additional onset cells. These are equal **cell** limits for the first three arms. Track bytes separately because bookkeeping costs differ.

**Pruning policy.** Allow reuse only when the pool is full. Retire a context cell that has no other context cells depending on it, starting with the least recently taught. Never recycle cells in the current lesson. Prediction alone does not count as reinforcement. Drop the old output synapses on reuse. If the turn cannot form a population, reject it without changing any previously accepted state. The policy can erase a correct, rarely taught fact. It has no access to the probes or answer key.

**Paired workload.** Use seeds 94001–94016. Teach 64 associations with distinct starts and one shared ending. Check recall. Teach the first 16 associations once more, then add 64 new associations with a second shared ending. Test the 16 reinforced, 48 unrepeated and 64 new associations separately. Probe 128 unsupported swaps of endings with familiar starts. Record all accepted writes, wrong replies, abstentions, growth and reuse. Count failures on rejected lessons. Include an exact table for comparison.

A useful allocation improvement needs better recall at the same cell budget without an increase in unsupported answers. Pruning may shift capacity to recent encounters. Count that as a retention tradeoff unless it also improves total recall. At an ample budget, the model should have no reason to evict anything. Do not change defaults or the existing chat checkpoints in this experiment.
