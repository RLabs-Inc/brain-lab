# How a turn becomes a memory

This describes `chat`. For the separate CPU experiment with recurrent activity, shared growth and optional pruning, see [where the cells sit](sequence-memory.md#where-the-cells-sit). The [next-event experiment](continuation.md) has its own interactive command and generates words from learned delayed associations. The [experimental relay](relay.md) separates a learned association from the timing of its use. The [learning inventory](learning-claims.md) covers the other experiments. Neither the [small spiking circuit](circuit.md) nor the [learned word roles](role-experiment.md) currently supplies chat answers.

Consider two statements and a question.

```text
Dante is Ada's son.
Dante likes jazz.
What does Ada's son like?
```

The parser turns the question into a subject, `ada`, and a path, `[son, likes]`. The interpreter asks the memory for Ada’s son. If it retrieves `dante`, it asks what Dante likes. Neither the question nor a precomputed answer for the whole path is stored. A missing intermediate answer stops the chain.

```mermaid
flowchart TD
  U[One sentence] --> P[Controlled English parser]
  F[Session focus] <--> P
  P --> I[Teach, ask, check or explain]
  I --> Q[Subject and relation]
  Q --> CPU[CPU signed codes]
  Q --> S[Separate sensory patterns]
  S --> M[Fixed Metal network]
  M --> R[Project active middle neurons]
  CPU --> X[32 signed active neurons]
  R --> X
  X --> W[Sparse bipolar weights]
  I -->|Teaching value only| V[Answer vocabulary]
  V --> W
  W --> D[Score candidates or abstain]
  D -->|Next relation| Q
  D --> A[Reply and evidence]
  W -.-> C[(Optional local checkpoint)]
  V -.-> C
```

### 1. Interpret the utterance

The [parser](../crates/brain-lab/src/chat/language.rs) uses explicit rules. A statement teaches one value for one subject and relation. A question can follow several previously learned links. A follow-up can reuse the last question with another subject. The grammar is [small and inspectable](chat-grammar.md).

The [interpreter](../crates/brain-lab/src/chat.rs) handles category checks, short-term focus and explanations. It follows up to eight additional `is` relations, stops at cycles and requires positive evidence for a category. Asking whether Dante likes animals can return yes if he likes dinosaurs and the system has learned that dinosaurs are animals. This rule treats a preference for a member of the category as evidence for the broader question. It says nothing about whether he likes every animal. A missing category link yields an unknown answer. Direct checks of a single-valued role or attribute can return no if a different value is known.

`Why?` displays the links used by the most recent query, including the step at which recall failed. This is a record of lookups. A wrong retrieval can still yield a plausible explanation. A successful write invalidates that explanation. Unclear input discards focus to prevent accidental corrections.

### 2. Generate a cue

Both backends in [memory.rs](../crates/brain-lab/src/chat/memory.rs) activate one signed input neuron in each of 32 banks. Each bank has 32,768 possible rows. The mapping uses a seed and domain-separated SHA-256 digests so saved CPU weights can be reopened across processes.

- **CPU** computes the address bits and polarities directly from the subject and relation. This is a strong exact-symbol comparison.
- **Metal** maps the subject and relation separately to ten cells each in disjoint halves of the 180 sensory neurons. The [reservoir](../crates/brain-lab/src/reservoir.rs) starts from rest, runs for 20 ticks and reports activity from the 540 middle neurons. Each active neuron votes in fixed signed projections. The signs of 15 sums select an address and the sixteenth supplies the polarity. A silent middle layer cannot write or retrieve a fact.

The Metal simulation has 900 neurons including 180 output neurons, and 540,000 synapses. The network weights stay fixed. The new chat model uses the middle layer only. The older [binding and context experiments](experiments.md) use different readouts and remain available as comparisons.

### 3. Update weights or retrieve an answer

Each answer word has a 128-bit bipolar pattern. Four groups of eight banks project into four disjoint 32-bit sections. On a write, each active neuron sets its 32 outgoing weights to the product of its own sign and the corresponding answer section. A single row contains only a signed fragment of the target. Untrained rows take no space.

A correction selects the same rows and replaces those weights. A new fact can collide with a subset of existing rows. That interference can make a previously learned value harder to recall. The readout retains a vocabulary for decoding, including older answer words. It stores no table of explicit subject–relation–value triples.

On a read, each trained row contributes a bipolar dot product against each vocabulary candidate. Missing rows contribute zero. A perfect match scores 1,024. Returning a word requires 60% of that score and a lead of at least 12.5% of the maximum over the runner-up or zero. Otherwise the system declines. These are fixed thresholds. The work to score a question grows with the vocabulary and the number of links.

### 4. Keep long-term state separate from conversational focus

With `--memory`, the [checkpoint](checkpoints.md) stores the weight rows, vocabulary, seed, model version and backend. It is replaced after each accepted teaching turn. A failed save ends the session before confirmation. There is no background training or external service. Focus, explanations and transient neuron state are discarded on exit.

## Research questions

1. What happens when subject names recur across many different relations and the inputs contain noise?
2. Can a plastic recurrent network improve on the fixed projection at the same memory and latency budget?
3. Can the system learn a new verb or question form from one demonstration and transfer it to unseen names?
4. How much does consolidation improve retention under repeated corrections, and does it preserve the ability to abstain?

The [growing-memory benchmark](chat-evaluation.md) and [per-seed results](results/README.md) are the starting points for these comparisons.
