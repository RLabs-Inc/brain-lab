# Can a small spiking circuit learn which cue came first?

## Design recorded before running

An alternative to adding more mechanisms to the large simulator. We start with one question. Can two choices made by a circuit follow experience, when either cue alone is useless and the two orders use exactly the same spikes?

**Boundary.** The circuit receives one sensory pulse at a time. There is no word parser, sequence window, cue ID, answer vocabulary, ordered-pair address or direct sensory-to-motor connection. Reset between episodes. Within an episode only the hidden neurons' state can carry the first pulse into the response to the second. Drive the motor layer at that response time. It is the experimenter who knows when to ask.

The reference implementation runs on the CPU. Use 180 sensory channels, 20 active per symbol, random fixed excitatory and inhibitory input connections, leaky threshold neurons and two competing motor cells. Compare 540 and 4,096 hidden cells. Only the hidden-to-motor synapses learn. No recurrent connections are needed for this hypothesis. During training force a random exploratory action after each second pulse. A scalar reward of +1 or −1 arrives afterward. It can change only connections that joined active hidden cells to that action. In a binary task, knowing the action and whether it succeeded reveals the answer. This is strong supervision.

## Test

- Assign five random patterns to five positions around a ring. The evaluator alone knows which way around the ring each response means. From any starting position the next two positions get one answer and the other two the opposite. Present all 20 directed pairs once, in random order, with one quiet tick between pulses. Each pattern appears equally often with each answer in either slot.
- Transfer **only the learned motor weights** to a clean circuit with identical sensory wiring. No feedback during tests. Count an unordered pair only when both orders are correct. Count ties, weak evidence and silence as misses. Report exact answers and abstentions too.
- Repeat training from scratch with just the triangle 0 → 1 → 3 → 0 reversed, including the reverse directions. The individual-cue balance is unchanged. Count changed and retained pairs only if both orders work under both teachers.
- Test the same associations at the training delay, with zero and three quiet ticks, and with one active sensory channel replaced per symbol. Perturbations stay fixed within a test block. These probes test sensitivity to timing and noise. There are **no unseen labeled pairs** here.
- Include frozen synapses, feedback shifted by one trial, and clearing the hidden state after the first pulse. Count answers to a separate set of 20 pairs built entirely from five new symbols. The teacher provides no basis for choosing either response on these.
- An exact ordered-pair table can get 10/10 on the original input and abstain on unknown pairs. A constant or orderless rule gets 0/10. A one-cue classifier can get at most 3/10. For an additive score `f(first) + g(second) + b`, getting both directions right requires ranking the endpoints by `f − g`. In any ranking the top has two incoming edges and the bottom has two outgoing edges. At most one is shared. At least three edges must fail, leaving at most 7/10.

Use development seeds 42–44. Report **how many blocks reach 8/10** to clear the additive bound, even on disappointing runs. Treat false answers on new symbols and failures under a changed teacher as separate limitations. Preserve the first results before changing anything. A pass would show order-sensitive recall on this task. It could not establish a language skill, a need for recurrence or superiority to a lookup table.
