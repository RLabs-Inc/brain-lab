# Can a circuit recognize a whole sequence?

This is an experimental CPU alternative to the [older circuit](circuit.md). It lives on the `research/sequence-memory` branch. It runs separately from chat and from the scene experiment. No checkpoint or network service is needed.

Related experiments ask [how many cells help](sequence-scaling.md), [what growth and pruning change](structural-memory.md), [where extra channels help](sequence-layout.md) and [what happens when the circuit waits one step to answer](sequence-boundary.md).

A separate [next-event circuit](continuation.md) generates multi-word continuations. See [when a single lesson transfers](continuation-support.md) for the limits of this behavior. The [relay experiment](relay.md) tests using a newly learned word in a different role.

Run `python3 scripts/check-sequence.py` from the repository root to reproduce seventeen published CPU experiments. The script uses Cargo and the Python standard library. It compares each seed and all scores, excluding timings and allocated bytes.

## Try it

Within this branch, run

```sh
cargo run --locked --no-default-features -p brain-lab --example sequence -- listen
```

Type arbitrary lines. The left column shows each prediction made before the corresponding word on the right was revealed. A bare `?` means no decoded prediction. Actual words are quoted. Each new line starts a new context. Every observed transition teaches, even during a correction. The final line of each reply is the forecast for what might come next. Nothing persists on exit.

```text
> mira plays drums
           ?  →  "mira"
           ?  →  "plays"
           ?  →  "drums"
next  ?
> mira plays
           ?  →  "mira"
     "plays"  →  "plays"
next  "drums"
```

[Replay this lesson with a second name and a correction](../examples/listen.txt), or use the explicit teaching mode when a question must leave the weights alone.

```sh
target/debug/examples/sequence listen < examples/listen.txt
target/debug/examples/sequence < examples/sequence.txt
target/debug/examples/sequence grow --limit 20 --prune < examples/recycle.txt
target/debug/examples/sequence eval --seed 91001 --seeds 32 --json
cargo test --locked --no-default-features -p brain-lab --example sequence
cargo test --locked -p brain-core sequence::
```

Without `listen`, a bare phrase makes a read-only prediction. A following `=> word` supplies the outcome. The phrase and outcome may share a line. In that case the prediction still comes first.

## Where the cells sit

These are functional connections. The CPU circuit has no physical coordinates or distances. In the interactive example a word activates 20 of 180 sensory channels. On the first word, 20 onset cells fire. For each later word the new input and the preceding firing cells jointly determine which context cells fire.

```mermaid
flowchart TD
  W[One word] --> S[20 sensory spikes]
  S -->|First event| O[Onset cells]
  S -->|Later events| C[Context cells compete within each active channel]
  O --> F[Current firing population]
  C --> F
  F -->|Remember for one event| P[Previous population]
  P -->|Learned incoming contacts| C
  F --> M[Learned motor contacts]
  M --> V[Count votes on 180 output channels]
  V --> D[Decode a complete pattern or stay silent]
  T[Observation after prediction] -.->|Recruit during teaching| C
  T -.->|Replace outgoing contacts| M
```

The fixed version reserves 32 context cells per channel, or 5,760 in total. The growing version starts with none and by default allows 1,440 across all channels. Both have 180 additional onset cells. Only the selected population votes for an answer. Neither the full pool nor the vocabulary votes.

**How a memory can disappear.** Imagine 20 cells once voted for an answer. A later lesson uses seven of the same cells and replaces their votes with a disjoint answer. On the original cue, those same 20 cells still fire. The split is now 13 votes to seven. Neither answer reaches the required 14. The [contact diagnostic](sequence-layout.md) checks this mechanism on real runs.

## What we gave the system

| Programmed by us | Learned during interaction |
| --- | --- |
| Case-sensitive whitespace tokenization and line boundaries | Which previous firing populations excite individual context cells |
| A seeded random pattern for each word, shared by sensory and motor channels | Which motor contacts are active on the cells responding to a prefix |
| The width, thresholds, one-event delay, competition, recruitment policy and correction rule | Which words the host has seen and can render from exact motor patterns |
| Latest-observation updates and refusal on incomplete output | Which particular continuation is produced after a sequence |

The [learner](../crates/brain-core/src/sequence.rs) is an event-driven threshold circuit with binary connectivity. It does not simulate physical membrane time, reward chemistry or free-running language generation. Active cells receive a fixed sparse set of incoming contacts at recruitment. Assigning the observed output as binary outgoing contacts is direct supervision. The organization resembles a tree of shared prefixes. It is a form of memory, even without explicit sequence keys.

The [host](../crates/brain-lab/examples/sequence/main.rs) reads a line, supplies frames one at a time and retains a decoding vocabulary. Only the explicit teaching mode saves the current turn for replay when an outcome arrives. The listener uses the prior population alone and updates once per word. The host vocabulary can grow. The default circuit has fixed storage. The optional `grow` mode for explicit teaching draws context cells from a bounded shared pool. Adding `--prune` allows recycling and forgetting. A session has no automatic way to tell a change of mind from a second equally valid answer.

The [evaluator](../crates/brain-lab/examples/sequence/eval.rs) receives predictions as raw channels and contains the protocol, synthetic worlds, answer keys and explicit lookup comparisons. It cannot fall back to the text vocabulary. The size and coincidence thresholds are design choices inherited from the earlier pulse width and an allowance for missing spikes. No biological calibration or optimization is claimed.

## Protocol before measurement

The [previous circuit](circuit.md) often accepted a new start followed by a familiar ending. Even recognizing every individual symbol would miss an unfamiliar ordering of familiar symbols. The aim here is to learn arbitrary associations online, correct one, and withhold a response when there is insufficient evidence for **the sequence**. An exact ordered lookup table is a strong baseline. Success here would be associative memory, a prerequisite for some dialogue tasks. It would say little about learning the meaning of words.

### Mechanism

Build an event-driven CPU circuit. A sensory frame contains 20 of 180 simultaneous spikes. Each channel excites a column with one onset cell and 32 context cells. On later events, a cell must receive the current sensory spike **and** enough excitation from cells active on the preceding event. Only the strongest matching cell in a column may fire. During learning a previously unused cell can form unit synapses to that preceding population. There is no direct sensory-to-answer connection. Only the last active population drives binary connections to the output channels.

Use a fixed threshold of 14 coincident spikes out of 20 for recognizing a context and exciting each output channel. Require a complete frame to answer. A teaching signal strengthens connections to the observed output channels and clears competing output connections on active cells. No lookup by string or replay from a log. This is a deliberately structured form of supervised memory. It gives different prefixes separate cells, leaving room for interference where assemblies overlap. The finite number of cells is a hard limit.

The host supplies the encoding, sequence boundary, response time and subsequent observation. Predictions must be measured before any change to the circuit. Training can replay the current turn once after observation. No earlier turns are retained in the learner. Checks must score raw output spikes before any text decoding. State explicitly what temporary and long-term data are stored.

### Tests and comparisons

Use seeds 42–44 for development. Record initial counts before considering changes. Reserve 91001–91032 for replication. Generate synthetic frames independently of their role. Use identical stimuli, outcomes and teaching order for all methods. Do not select a threshold on replication results.

- **Pairs.** Teach ten directed edges between neighbors on a five-symbol ring. Require both directions to be correct. Test the ten unseen diagonals, five repeats, an unfamiliar first or last cue and two unfamiliar cues.
- **Recombination.** Take every permutation of four symbols. Teach the twelve even permutations and withhold the twelve odd ones. Randomize the symbol assignment. Every prompt has the same bag of words. Every adjacent pair occurs at every possible position in teaching, including every possible ending. Assign independent opaque outcomes. The learner never sees parity. A system remembering only the last two symbols can answer all taught examples and will be wrong to answer every withheld example.
- Mix both kinds of lessons in one circuit. Test one displaced sensory spike per frame and an extra or missing event. Change one ring edge, insert unrelated lessons, then probe both the old and new association and all untouched sequences. Use a second teacher with the same vocabulary and rotated outputs. Count prompts right under both teachers.
- Compare exact and tolerant ordered episode tables, a last-two-events version of the circuit trained and tested with the same restriction, frozen learning, shuffled teaching and cutting recurrent excitation after learning. Report every unsupported reply. Count abstentions as misses for taught sequences. Keep speed and storage separate from accuracy.
- **Stress the limit.** Teach many different beginnings with a common final symbol. Track rejected updates and damage to old choices. Include a near-collision where two sensory codes overlap by the match threshold. Publish failures.

The primary criterion is answering all taught permutations while declining all withheld permutations across the replication seeds. A positive claim about the learned recurrent pathway also needs performance above the frozen, shuffled and disconnected controls. A claim of an advantage over the simpler memory needs a gain under the same conditions. Equal accuracy gives no such evidence.

## First measurements

The locked CPU build on an M1 Max, seeds 42–44, got 36/36 taught permutations and gave 0/36 replies to withheld orderings. Both teachers were right on 66/66 identical prompts. The last-two-symbol control recalled 35/36 taught permutations but answered **35/36** unsupported ones. The full circuit declined every first encounter, retained all 63 untouched outcomes after corrections and recalled 66/66 mildly perturbed prompts. The tolerant episode table did equally well with far less storage. At the 14-spike boundary, a distinct but very similar first cue triggered an unsupported answer in every development run.

Every development circuit accepted 32 different beginnings with one common ending and rejected the next 32 without damaging accepted memories. This localized capacity limit also applies when other columns still have plenty of room. No threshold or model changes were made before replication.

## Replication on the reserved seeds

Numbers are totals from the [raw counts per seed](results/sequence.jsonl). A hit requires exactly the correct 20 active output channels. All 22 first guesses on unobserved targets abstained for the recurrent circuit in each world. "Both teachers" counts a prompt only if a separately trained circuit with a rotated teaching vocabulary also returns the new answer.

| Method | Taught orders /384 | Unsupported order replies /384 ↓ | Noisy hits /704 | Both teachers /704 | Untouched after edits /672 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recurrent | 384 | 0 | 704 | 704 | 672 |
| Exact sequence table | 384 | 0 | 0 | 704 | 672 |
| Tolerant sequence table | 384 | 0 | 704 | 704 | 672 |
| Last two events only | 376 | 376 | 681 | 696 | 664 |
| Frozen | 0 | 0 | 0 | 0 | 0 |
| Shuffled observations | 13 | 0 | 24 | 24 | 22 |
| Recurrent input disconnected | 0 | 0 | 0 | 0 | 0 |

The full network passed both directions on 160/160 ring pairs and all 32 edits. No replies on the untaught diagonals (320), repetitions (160), new starts (320), new endings (320), wholly new pairs (320), insertions (384) or deletions (384). All three possible positions of an adjacent pair in the four-event test are covered in both splits. Only the full ordering is new. The twelve four-event orders within a world are correlated. The disconnected arm removes recurrent contacts after teaching and stays disconnected, so its edit score is unavailable.

**The memory passed the ordering test.** We explicitly supplied a mechanism for distinguishing prefixes. The learned part is the particular connectivity and sensory output driven by experience. No model learned a general language rule. The shuffled model kept input familiarity but rarely retrieved the right value. This separates recognizing an experience from learning what followed it.

**There is no efficiency win here.** On this small workload the circuit used 380,176 bytes versus 2,920 for either table. The median of per-seed mean response times was about 20.8 µs for the circuit, 1.9 µs for the tolerant table and 0.14 µs for the exact table. These rough measurements cover 22 clean probes per seed in the locked development build on an Apple M1 Max. Byte counts cover the persistent model and its allocated buffers, excluding allocator overhead, temporary state, text decoding and the evaluator. The explicit baselines retain every cue sequence. A tolerant table compares corresponding frames and requires at least 14 common spikes per position.

### Failures

- All 32 circuits returned a learned answer to a deliberately different first cue sharing 14 of 20 spikes. At 13 none did. The same tolerance responsible for noise recovery can merge distinct inputs. New random words almost never produce such a close collision.
- With a common ending, each circuit accepted 32 lessons and refused 32. Across 1,024 refused updates the learned state remained unchanged. No accepted answers were lost in this stress test. That is a particular load pattern, not a general capacity guarantee.
- The same prefix with two possible continuations is ambiguous. The output weights implement a latest-observation policy. A confident continuation may be wrong. There is no learned uncertainty, abstraction or inference of a speaker's intent.

## Follow-up test before implementing online listening

Can the same circuit learn while seeing one frame at a time, without replaying the turn? Use each actual next event as the teaching signal. Make a prediction before receiving that event. Give the model a fresh state at the start of each line. Leave its weights intact. Compare the first and second presentation of the same stream and count behavior after a changed continuation. Exercise an alternation where the previous continuation is systematically wrong. Keep these checks separate from the explicit-outcome benchmark above.

### Streaming comparison

Use fresh worlds 92001–92032. On each of the same 22 lesson types per world, feed the prompt events and outcome as one continuous line. The learner sees no special marker before the final observation. Reset transient activity between lines. Score the 68 prompt events (including 22 unprompted starts) separately from the 22 final observations and also report their sum. First pass is online. On a second pass, freeze learning and score every event again. Probe the 12 withheld orders without feedback. Compare with explicit latest-observation storage keyed by the entire nonempty prefix, only the last word, and a frozen circuit. Then present the same first ring edge with alternating outcomes four times in a row, starting with a change. Count each prior forecast as issued.

### What happened when every word counted?

Run the [one-event-at-a-time test](../crates/brain-lab/examples/sequence/eval/streaming.rs) with

```sh
cargo test --locked --no-default-features -p brain-lab --example sequence next_event_forecasts -- --nocapture
```

The learner has no indication that the last word is special. Each pass has 2,880 events, consisting of 2,176 prompt words including turn starts, then 704 outcomes distributed across 704 lines. Scores include all misses and abstentions.

| Model | First pass /2,880 | Frozen replay /2,880 | Prompt replay /2,176 | Final word replay /704 | Replies on withheld orders /384 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recurrent | 0 | 1,598 | 894 | 704 | 0 |
| Exact prefix table | 0 | 1,760 | 1,056 | 704 | 0 |
| Last word table | 203 | 480 | 365 | 115 | 384 |
| No learning | 0 | 0 | 0 | 0 | 0 |

The first pass gave the circuit **zero correct predictions**, 236 wrong ones and 2,644 refusals. During replay it got every final outcome right, yet only 55.5% of all words. Each exact prefix in the first pass has a different continuation whenever it repeats. The last-word comparison can score early hits by ignoring that context. The prefix table did best on replay. In the alternating continuation test the three adaptive systems all predicted the prior value on every trial, giving **0/128**. These negative results are part of the experiment.

The next problem is learning when a continuation is predictable. A useful improvement would reduce mistakes on ambiguous prefixes while preserving distinct associations and adapting to a genuine correction. Test that with outcomes that sometimes repeat, sometimes alternate and sometimes change permanently. Hold the generator outside inference. Measure predictions made before observation and compare with empirical frequencies for the same prefixes.
