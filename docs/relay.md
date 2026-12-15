# Can a word change places after one lesson?

**A word can move between two roles after a single lesson in this small language.** The result weakens when the spacing changes. A counting model with the same assumptions matched the circuit. This experiment runs separately from normal chat.

| Question | Experiment | Main result |
| --- | --- | --- |
| Can separately taught names change position? | [Cross-position test](#reserved-results) | 1,016/1,024 role reversals |
| What if both names are new in the same sentence? | [Timing credit](relay-credit.md) | 448/448 new pair orders with timing credit, 0/448 without it |
| Does this extend to four different sentence shapes? | [Moving names in time](relay-forms.md) | 452/512 when both position and delay changed, below the 90% criterion |
| Can practice on familiar words repair an unexpected insertion? | [Practice and forgetting](relay-practice.md) | Partial gains with paired control cells, accompanied by losses on the original forms |

Each headline score requires a complete reply under two teaching conventions and two assignments of the new words. Rows use separate experiments and seed ranges. The rest of this page follows the signal through the circuit and records the original test.

## Try the experiment

From the `research/sequence-memory` branch run the [demonstration](../examples/relay.txt).

```sh
cargo run --quiet --locked --no-default-features -p brain-lab --example sequence -- relay --timing-credit < examples/relay.txt
```

The first sixteen lines teach two conventions using four people. In this artificial language `calls` keeps the color order and `hears` reverses it. Those conventions appear only in the lessons. Then two new names and two new colors appear together once. Here is an excerpt with the inputs and actual outputs interleaved. A line starting with `>` requests a continuation without teaching. A plain line teaches one event at a time, including the end of the line. The question mark is an ordinary token.

```text
> nova calls zia ?
[silent]
nova calls zia ? green meets silver
before feedback · 3 right · 2 wrong · 3 silent · 94 cells
> zia calls nova ?
"silver" "meets" "green" [end]
> mira calls nova ?
"red" "meets" "green" [end]
```

The demonstration also contains a failure. For `nova calls mira ?` the model gives `"green" "meets" [silent]`. It cannot finish the answer. With only the [shorter, single-cue lesson](../examples/relay-single.txt) the reversed pair elicits silence.

### Change what the teacher says

```sh
sed 's/green meets silver/silver meets green/' examples/relay.txt | target/debug/examples/sequence relay --timing-credit
target/debug/examples/sequence relay < examples/relay.txt
target/debug/examples/sequence relay --timing-credit < examples/relay-single.txt
```

In the first run the reversed query now produces `"green" "meets" "silver" [end]`. The second run removes the extra credit. The third tests the smaller example. These hand-written examples are separate from the scored worlds.

For an interactive session, type `target/debug/examples/sequence relay --timing-credit`. To begin with the full lesson and continue it, use `cat examples/relay.txt - | target/debug/examples/sequence relay --timing-credit`. Press Ctrl-D to discard the session. The optional `--pairs` flag adds the larger timing layer studied in [practice](relay-practice.md). No model is downloaded or saved.

## What changes, and who supplies it?

```mermaid
flowchart TD
  A[Most recent 12 events] --> B[Delay detectors]
  A --> C[Association shared across positions]
  B --> D[Direct output votes]
  B --> E[Learned votes for an earlier delay]
  E --> F[Project the selected earlier event]
  C --> F
  D --> G[Motor competition]
  F --> G
  G --> H[Output pattern or silence]
  H -->|Generation only| A
  I[Actual next event] -->|After prediction| B
  I -->|After prediction| C
  E -.->|Optional extra credit| C
```

- **Host.** The [text interface](../crates/brain-lab/examples/sequence/speak.rs) supplies whitespace splitting, case sensitivity, a seeded 20-spike pattern per word, line boundaries, one reserved end pattern and the time to start generating. It buffers the current line and keeps an exact decoding vocabulary. The model can read only the latest 12 earlier patterns. Generation recirculates its own predictions for at most 12 events. The display distinguishes an end vote, a fragment followed by silence, an undecodable pattern and hitting the cap.
- **Associations.** The [relay](../crates/brain-core/src/sequence/delay/relay.rs) recruits a population per exact observed frame. It remembers exposure counts and directed connections to subsequent frames. Each distinct prior population receives one update per observed event. For a source, a target competes using squared link count divided by the target's exposure count. A tie has no winner. A complete frame acts as a symbol here. The learned connections can store a real dictionary of associations.
- **Timing.** A detector stores a pattern at a particular delay. With `--pairs`, additional detectors require two earlier patterns at two particular delays. Every active detector has 180 signed motor weights and 12 signed delay weights. Direct motor votes use the [previous positive-weight rule](continuation.md). A gate learns which earlier delay already predicted the observed event through the associations. Matching votes gain one, the others lose one. All votes are computed using the state before updating the associations.
- **Competition and feedback.** The strongest positive direct or routed vote wins. Conflicting ties and unavailable winning projections remain silent. With `--timing-credit`, a unique winning delay stronger than the direct votes marks its source for one extra count when the actual event arrives. That source can be selected before its new translation is known. This applies on every step. The circuit has no signal identifying names or answer positions.
- **What the simulation leaves out.** Exact activation is indexed by sparse sensory codes. Control cells, association counts and the host vocabulary grow with experience. There is no voltage integration, external language model, grammar parser, automatic correction policy or human-designed answer list in the learner. The model structure and learning rules remain engineered. The [teacher](../crates/brain-lab/examples/sequence/eval/continuation/relay.rs) and [reference methods](../crates/brain-lab/examples/sequence/eval/continuation/relay/models.rs) live outside inference.

## Reproduce all four studies

```sh
python3 scripts/check-sequence.py --group relay
cargo test --locked -p brain-core sequence::delay::relay
cargo test --locked --no-default-features -p brain-lab --example sequence
```

To print a single world, run `target/debug/examples/sequence relay-eval --seed 101001`. The follow-up commands are `credit`, `forms` and `practice`. Append `--seeds 16 --json` and choose the corresponding starting seed to regenerate each full report.

## Plan before implementation

The previous [one-example experiment](continuation-support.md) learned a new association in a familiar role and usually lost it when the word changed position. Test whether the circuit can share a sensory association across delays while separately learning **when** to use it. Keep the same 12-event window, randomized 20-of-180 spike codes and one-step feedback. The learner sees each complete line as one stream. It has no prompt delimiter semantics, supplied roles, answer positions, reference translation, future events or stored sentences.

### Mechanism to test

Recruit exact detectors for observed spike populations. A source that fired in the recent window adds one contact count to the newly observed population, independently of its delay. For each active source let targets compete by squared co-occurrence count divided by the target's total exposure. This discounts common outputs. A tied maximum activates nothing. Also learn ordinary direct motor contacts on each single delay detector.

Each such detector may excite any of the 12 delays. Before changing the associations, check which sources would have activated the observed population. Reinforce those delay connections and depress the others. During generation, positive delay votes open the corresponding source's learned projection. Direct and routed votes compete. Conflicting ties are silent. This is a **programmed factorization** of timing and event identity. The association rule, exact detection, delay range and competition are supplied. No particular meaning or word order is supplied. A detector for a complete frame can act as a discrete symbol. A learned delay is a distance measured back from the next prediction, so changing word order can change which connections are eligible. Compare with explicit counts.

### Paired test

Use development seeds 42–44, then untouched 101001–101016. Reuse the [synthetic language](continuation.md) with four cues, two opposite ordering conventions, two possible answer lengths and arbitrary translations disjoint from the prompts. Train on all 288 lines in one shuffled pass per teacher. Record guesses before feedback. Test the 240 held-out prompts. Freeze while generating and score the whole reply including its end event.

For each cue and each teaching position make a fresh copy. Introduce **four new names**, each once, paired with the same familiar partner under that cue and position. Teach all four before testing. In a matched copy rotate the four new translations by one. Keep the inputs, vocabulary and order identical. Require exact generation under both assignments and both conventions on each identical prompt. Do not score the introductions as transfer.

- Test the new names with two different old partners, in both positions under all four cues. Score unchanged role, reversed role, other cues with unchanged role, and other cues with changed role separately. These partners never appear in an introduction.
- Test every ordered pair of different new names under every cue. No two new names appeared together in a lesson. Check retention of old combinations and responses to an unknown entity, an unknown cue and a reordered prompt. Count even partial replies as responses.
- Stress ambiguity in a separate copy by introducing two new names and two new translations in a **single** line. Query each with an old partner under the original cue and in its original position. Swap the labels in a matched copy. There is no explicit alignment supervision.
- Compare the previous paired-delay circuit, previous conditional table, a symbolic version of the new mechanism, frozen learning, scrambled background replies within cue, disabling the delay gates and removing cross-event associations. Keep the same inputs for every scoring condition. Ablations operate at prediction only on otherwise trained copies.

Require at least 90% exact paired replies on reversed roles, changed cues and pairs of new names, with a lead of at least 20 percentage points over the earlier circuit, scrambled, disabled and frozen controls. Require at least 95% retention of old probes. Measure unsupported replies independently. More than 1% in any category rules out reliable refusal. A tie with the symbolic version provides no evidence of a neural advantage. Even success would demonstrate role transfer in a constructed language, not general word understanding.

## Development, before the reserved run

Seeds 42–44. The relay got 192/192 same-position prompts, 184/192 reversals, 560/576 other cues with unchanged position, 568/576 other cues with changed position and 1,104/1,152 new pairs correct under all four conditions. The symbolic version tied. The previous circuit passed the same-position test and got zero on the other four. On the co-introduction stress test the relay got **0/24**, where the old circuit got 24/24. It also responded to all 384 malformed orderings. Keep the implementation and thresholds unchanged for the reserved run.

Each introduction set is scored against two different familiar partners excluded from that set. Test both positions of introduction under each of four cues. The four counterfactual models learn the two ordering conventions crossed with the original or rotated assignments of the four new labels. A joint hit requires success in all four independent copies. The co-introduction test uses one copy per convention and swap per cue with two new words in their original positions. The shuffled control corrupts the background only. It still receives the correct introductions. Negative probes use one cue per new name and per copy. The unknown entity occupies the first position. No feedback follows any test probe.

## Reserved results

[Per-world report](results/relay.jsonl) for 101001–101016. Denominators count prompts tested under **two assignments and two teachers**. All four generations, including stop, must be correct. Different rows and prompts within a world are correlated. The same four new names are used in separate copies for each introduction position and cue.

| Model | Same role /1,024 | Reversed /1,024 | Changed cue /3,072 | Both changed /3,072 | Two separately taught names /6,144 | Two names taught together /128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Relay | 1,024 | 1,016 | 3,056 | 3,064 | 6,096 | 0 |
| Earlier paired delays | 1,024 | 0 | 0 | 0 | 0 | 128 |
| Earlier conditional table | 1,024 | 0 | 0 | 0 | 0 | 128 |
| Whole-symbol relay | 1,024 | 1,016 | 3,056 | 3,064 | 6,096 | 0 |
| Cut gates | 0 | 0 | 0 | 0 | 0 | 0 |
| Cut projections | 0 | 0 | 0 | 0 | 0 | 0 |
| Frozen | 0 | 0 | 0 | 0 | 0 | 0 |
| Scrambled background | 0 | 0 | 0 | 0 | 0 | 0 |

**The new mechanism passed the transfer criterion.** The independent whole-symbol implementation matched it. We have evidence for the value of sharing associations across delays here. We have no evidence that a neural implementation is necessary for it.

Before background feedback the relay generated 8,032/9,216 complete replies correctly. On individual events including input words and stop, it got 48,234 right, 6,046 wrong and stayed silent 24,056 times. Frozen old combinations scored 7,680/7,680. The same 240 combinations were checked repeatedly across copies after introductions, with 122,880/122,880 correct. No first encounter with a new name yielded a complete correct reply. Half of those 2,048 guesses were partial, the rest silent.

**The refusal criterion failed.** Out of 2,048 negative probes per category, the relay gave 1,024 partial replies for an unknown entity, 544 partial and 512 completed replies for an unknown cue, and 2,048 completed wrong replies after reordering. Even a complete response can be unsupported.

**Two introductions in one sentence defeated the new mechanism.** When both new names precede both new labels, the same association counts support either translation. With equal exposure and strength, the circuit stays silent at the uncertain word. The older circuit can exploit unchanged positions here. This suggests a test of whether the learned timing can influence which associations are strengthened.
