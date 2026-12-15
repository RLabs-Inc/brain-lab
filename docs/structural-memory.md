# Can the circuit put new cells where they are needed?

## Watch the network forget

In this branch, run the [five-line lesson](../examples/recycle.txt) twice. Both runs use a shared pool and the same 180-channel encoder. The first has room for both memories. The second has room for just one full population and permission to recycle.

```sh
cargo run --quiet --locked --no-default-features -p brain-lab --example sequence -- grow --limit 40 < examples/recycle.txt
target/debug/examples/sequence grow --limit 20 --prune < examples/recycle.txt
```

On the last two queries, the first run answers `"old"` and `"new"`. The second returns `?` and `"new"`. Both words are still in the decoding vocabulary. Only firing cells can elicit them. The numbers after each lesson give current context cells and cumulative reassignments.

For interactive teaching, run `target/debug/examples/sequence grow`. A bare phrase only predicts. Add `=> word` to give feedback after the guess. The limit defaults to 1,440 context cells plus 180 onset cells. Recycling is off unless you supply `--prune`. A failed lesson rolls back. The interactive prompt lets you keep querying after that error. Piped input stops on the error. Exiting discards the model.

## Design before measurement

The [size sweep](sequence-scaling.md) found a capacity bottleneck under a common ending. Test a pool shared by the 180 sensory channels in place of uniform reservation. Allow each channel to recruit context cells as it learns. Keep the activity code, activation threshold, feedback, output synapses and turn boundaries identical. This is programmed structural plasticity in an event-driven model. It does not model biological cell division.

Compare a fixed network with eight context slots per channel, a growing pool of 1,440 context cells with no eviction, the same pool with pressure-triggered pruning, and a growing pool twice as large without eviction. Each includes 180 additional onset cells. These are equal **cell** limits for the first three arms. Track bytes separately because bookkeeping costs differ.

**Pruning policy.** Allow reuse only when the pool is full. Retire a context cell that has no other context cells depending on it, starting with the least recently taught. Never recycle cells in the current lesson. Prediction alone does not count as reinforcement. Drop the old output synapses on reuse. If the turn cannot form a population, reject it without changing any previously accepted state. The policy can erase a correct, rarely taught fact. It has no access to the probes or answer key.

**Paired workload.** Use seeds 94001–94016. Teach 64 associations with distinct starts and one shared ending. Check recall. Teach the first 16 associations once more, then add 64 new associations with a second shared ending. Test the 16 reinforced, 48 unrepeated and 64 new associations separately. Probe 128 unsupported swaps of endings with familiar starts. Record all accepted writes, wrong replies, abstentions, growth and reuse. Count failures on rejected lessons. Include an exact table for comparison.

A useful allocation improvement needs better recall at the same cell budget without an increase in unsupported answers. Pruning may shift capacity to recent encounters. Count that as a retention tradeoff unless it also improves total recall. At an ample budget, the model should have no reason to evict anything. Do not change defaults or the existing chat checkpoints in this experiment.

## First observation

On development hardware, 16 fresh seeds produced these aggregate counts. The same two groups of 64 lessons were used for each method within a seed. Each prompt or mistaken response stayed in the denominator.

| Method | Before switch /1,024 | Retaught /256 | Other old /768 | Recent /1,024 | All final /2,048 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed | 128 | 128 | 0 | 128 | 256 |
| Grow until full | 1,024 | 256 | 768 | 128 | 1,152 |
| Recycle oldest leaves | 1,024 | 128 | 0 | 1,024 | 1,152 |
| Double pool | 1,024 | 256 | 768 | 1,024 | 2,048 |
| Exact storage | 1,024 | 256 | 768 | 1,024 | 2,048 |

The fixed allocator could use only eight cells per ending channel even when other columns were empty. Growth increased utilization. Every pooled circuit with pruning recycled 1,120 cells. It gained 896 recent answers at the cost of exactly 896 earlier answers across the 16 runs. Repeating an early lesson refreshed its age but did not protect it permanently. All arms declined every swapped ending.

**Pruning traded old memories for new ones.** This is a reason to keep recycling optional. It is unsafe to assume that age alone tells us what can be forgotten. A larger pool and an explicit table both retained everything on this small workload. A pooled model also has indexing, age and dependency metadata. The implementation stages a copy during teaching for rollback, so peak memory can exceed the persistent storage reported in the data.

## Reproduce

```sh
cargo run --locked --no-default-features -p brain-lab --example sequence -- structure --seed 94001 --seeds 16 --json
cargo test --locked -p brain-core sequence::plastic
```

[Per-seed counts](results/structure.jsonl) include allocation sizes from the version supporting wider sensor and output banks. Switching from a fixed bitset to a sparse motor contact list reproduced all prior counts. With this representation the full growth-only arm retained around 315 KB, compared with 104 KB for uniform allocation, 165 KB for the recycling arm and 11 KB for the table. Different spare capacity in the backing vectors affects these sizes. The [allocator](../crates/brain-core/src/sequence/plastic.rs) protects active ancestors and the current lesson. Tied ages select the lowest cell ID. A failed update rolls back all growth and evictions.
