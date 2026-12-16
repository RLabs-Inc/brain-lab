# Can one emitted word change the order of the next two names?

**Changing one burst changed the order of both names.** On a synthetic task designed to test this path, the CPU circuit completed 7,680 unseen prompts. Disconnecting motor feedback left all 7,680 opening words correct and lost both names every time. A whole-symbol counting model also solved the task and made more correct forecasts during teaching.

## Try it

On the `research/sequence-memory` branch, run the [four-name example](../examples/wave.txt). The first 32 lines teach. The last four lines begin with `>` and only stimulate the network. Mira and Juno never occur together in any of the lessons.

```sh
cargo run --quiet --locked --no-default-features -p brain-lab --example sequence -- wave --quiet < examples/wave.txt
target/debug/examples/sequence wave --quiet --path no-return < examples/wave.txt
target/debug/examples/sequence wave < examples/wave.txt
```

Here are the first two queries with feedback and quiet supervision. Numbers are ticks after the last input. We watch the entire interval, even after an end marker.

```text
> mira ta juno ko
+2 "here" +4 "red" +6 "meets" +8 "gold" +10 [end] [observed 36 ticks]
> mira ta juno ka
+2 "there" +4 "gold" +6 "meets" +8 "red" +10 [end] [observed 36 ticks]
```

Try the first query with the returning spikes disconnected. The pulses scheduled directly from the input still arrive.

```text
+2 "here" +6 "meets" +10 [end] [observed 36 ticks]
```

With feedback restored but no quiet supervision, the words come back and so does the [extra ending](propagation.md).

```text
+2 "here" +4 "red" +6 "meets" +8 "gold" +10 [end] +14 [end] [observed 36 ticks]
```

Change the teaching convention yourself. The command below exchanges the two output names on every lesson and leaves all queries intact. The first query should now produce “here gold meets red”. The automated example test also changes the encoding seed.

```sh
awk '$1 != ">" { tmp=$6; $6=$8; $8=tmp } { print }' examples/wave.txt | target/debug/examples/sequence wave --quiet
```

To try your own words, start `target/debug/examples/sequence wave --quiet` with no input file. Empty lines do nothing, a plain line teaches, and a line starting with `>` queries the current network. Each line begins with empty pending queues. The display vocabulary persists in memory until exit. No sample text loads at startup. The words “here” and “there” have no spatial meaning in this test.

## Plan before measurement

The [first autonomous test](propagation.md) allowed the prompt to trigger every word directly. It also exposed extra end signals. Separate the two issues.

1. **Teach quiet ticks.** Run that original task on worlds 106001–106016. Alongside the original learning rule, try treating all observed empty ticks as negative observations on all motor channels. Supply a full 24 ticks of quiet after each line, as well as the ordinary gaps between events. This is explicit additional supervision. A new model has no built-in knowledge of an ending. Keep the line marker an ordinary pattern. Require a gain of at least 20 points in exact held-out groups, at least 90% exact groups and a loss of at most 5 points on correct-through-end compared to ignoring silence.
2. **Make direct timing insufficient for a pair detector.** Use 107001–107016. Retain the same 288/240 split, opposite teachers and 12 unrelated input/output name pairs. Replace the four cues with all four combinations of two independent binary signals in positions two and four. Their parity selects one of two new opening words. The first teacher puts the translated names in forward order for one opener and reverse order for the other. The second teacher reverses both conventions with the same openers. A common bridge separates the names. No opener, reply or role tag is supplied at test. This task is deliberately favorable to returning spikes. Two prompt events together determine the opener. A detector combining a returned opener with one input name could determine the corresponding output. No pair of prompt events determines that name consistently. A model with three-way contacts might solve this directly.

For both studies use development worlds 42–44. Retain the 36-tick score, separate forecasts and replay, groups, stress probes and controls from the first test. Compare learning from quiet, ignoring quiet, cutting motor re-entry, removing competition, clearing older paths, no learning, shuffled replies and the same event-driven table with a host stop. Apply each path intervention to the quiet-trained model. Count lost and gained names after cutting the return path. Require at least 90% exact groups and a 20-point lead over disconnected, cleared, frozen and shuffled controls to credit returning spikes on the second task. A tie with the symbolic model gives no evidence of a spike advantage. Retain the separate 90% robustness and below 1% unsupported-activity criteria.

**Intervention on the opener.** For the second task replay each unseen prompt with its original delayed impulses. Replace the first generated volley at tick +2 with the actual volley from the same network given the opposite final input. Record whether the entire new trace matches the other convention including silence. As a sham, substitute its own first volley. Count missing, mixed or incorrect donors as failures. The donor is a separate free run. The evaluator uses the expected answer only to score, never to choose a spike pattern. Require 90% success in each condition. A forced substitution is a diagnostic, never a free-generation success.

## Development

Across 42–44 both tasks reached 360/360 groups after learning from quiet ticks. Ignoring them gave zero exact groups on both. Cutting feedback preserved the original 360 and lost all 360 on the two-cue task. All 1,440 sham and 1,440 switched runs on the second task matched their respective targets. Extra ticks still disrupted generation. Before fresh worlds, add counts of correct opener volleys and storage keys as diagnostics. Keep the model, scoring rules and controls fixed.

## What was supplied

The [task generator](../crates/brain-lab/examples/sequence/eval/continuation/propagation/ordering.rs) sets the word boundaries, the parity task, the target opener, the two name orders, the common middle word and the train/test split. This is a deliberately structured miniature language. For each world the teacher gets random, unrelated codes for all symbols. Two different prompt pairs of cues can have the same parity. There are 288 distinct teaching prompts but only 144 distinct teaching replies. No complete held-out reply appears among them. A test checks both directions of every pair, the reversed teachers and the ambiguity of every pair of prompt positions for each output name. Only the evaluator knows these roles.

The [network](propagation.md#what-travels-through-the-network) gets timed sensory patterns. It learns repeated coincidences, their delays and signed weights. It receives no rule for parity or for swapping names. In the intact run a generated burst can combine with a delayed input to excite a detector. In the disconnected run the burst is still observable but launches no new impulses. Neither the text vocabulary nor a decision about when to stop can affect the next tick.

The new `--quiet` option explicitly supplies 24 blank ticks after a lesson. At **every** observed blank, including gaps within a line, active detectors subtract one from all 180 motor weights. An input that has so far predicted only silence stores one shared negative offset per contact key. Its first active target starts from that offset. This is extra training information and extra storage. The original task used 3,299 detectors and 19,543 additional quiet-only keys per intact model. The two-cue task used 2,438 and 12,142. The detector IDs, outgoing contacts, cached projections, timing queues and display vocabulary also cost memory. There is no fixed storage limit. The readout uses the same competition in either case. It has no instruction to stop a run on any word.

## Reserved results

Each entry counts exact responses including the correct quiet tail. Forecasts are recorded **before** teaching each line. Frozen replay and unseen probes are separate. The two sets of worlds are independent. Within a world many probes share forms and training data. Both teachers see the same inputs. A group requires success in both directions under both teachers.

### Learning when to be quiet

[Worlds 106001–106016](results/quiet.jsonl), original language.

| Path | Before lesson /9,216 | Replay /9,216 | Unseen /7,680 | Groups /1,920 |
| --- | ---: | ---: | ---: | ---: |
| Quiet supervision | 1,513 | 9,216 | 7,680 | 1,920 |
| Ignore quiet | 0 | 0 | 0 | 0 |
| All competent projections | 22 | 9,216 | 7,680 | 1,920 |
| Disconnect feedback | 1,746 | 9,216 | 7,680 | 1,920 |
| Clear older impulses | 0 | 0 | 0 | 0 |
| No learning | 0 | 0 | 0 | 0 |
| Shuffled replies | 0 | 0 | 0 | 0 |
| Whole symbols with host stop | 3,751 | 9,216 | 7,680 | 1,920 |

Quiet supervision passed the criterion. Both the quiet-trained and original circuits got all 7,680 traces right through the marker. Only the latter emitted extra markers on all 7,680. Disconnecting feedback again preserved both names and all exact replies.

### Does the opener influence word order?

[Worlds 107001–107016](results/ordering.jsonl), two cues. The opener column checks only the first volley at +2 on unseen items. The remaining columns check complete traces.

| Path | Opener /7,680 | Before lesson /9,216 | Replay /9,216 | Unseen /7,680 | Groups /1,920 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quiet supervision | 7,680 | 1,347 | 9,216 | 7,680 | 1,920 |
| Ignore quiet | 7,680 | 3 | 0 | 0 | 0 |
| All competent projections | 7,680 | 15 | 9,216 | 7,680 | 1,920 |
| Disconnect feedback | 7,680 | 370 | 0 | 0 | 0 |
| Clear older impulses | 0 | 0 | 0 | 0 | 0 |
| No learning | 0 | 0 | 0 | 0 | 0 |
| Shuffled replies | 7,680 | 0 | 2 | 0 | 0 |
| Whole symbols with host stop | 7,680 | 6,489 | 9,216 | 7,680 | 1,920 |

Cutting the return path lost 7,680 correct first names and 7,680 correct second names, with zero gains. The shuffled control preserves the two cue signals and their opener while breaking which names go with them. The unchanged opener under both controls helps locate the effect.

For the **separate intervention**, a new run received the original prompt. At +2 the evaluator clamped the burst generated by the same circuit for another prompt differing only in the fourth input. The evaluator records the imposed burst at that tick. Every later tick ran freely. The two names switched and the entire trace matched the donor convention on 7,680/7,680 probes. Reapplying the recipient's own burst preserved the original reply on 7,680/7,680. A missing or mixed donor would fail. These forced runs contribute zero items to the free score.

Returning spikes mattered here. The experiment deliberately provides a useful intermediate word. A stronger detector could use more input contacts at once. The simpler event-based table already matched final performance and made 6,489 exact forecasts during teaching. The intact circuit also made 6,489 forecasts correct through the marker, but only 1,347 stayed quiet afterwards. Removing competition dropped that to 15. This is evidence for a causal pathway in a constrained architecture. It establishes neither an advantage for spikes nor general conversational ability.

### What still fails

Both quiet-trained circuits scored **0/7,680** on each of three changes, a one-tick pause, a two-tick pause, and an inserted unfamiliar word. On the original task both pauses caused premature activity every time. On the two-cue task neither pause caused premature activity but the answers still failed. The event-driven table ignores physical time and passed both pauses by construction. It failed every insertion.

The original quiet-trained circuit fired on all 7,680 unfamiliar-name probes and zero unfamiliar-cue probes. The two-cue circuit fired on every unfamiliar name and every unfamiliar cue. Both stayed quiet on fully unfamiliar input. In the demo, the missing name leaves a hole between “here” and “meets”. Reliable silence and timing robustness failed. The next useful challenge is to vary the pace without telling the circuit where words should fall and measure losses on the original pace as well.

The [execution study](frontier.md) compiles the same learned connections into two new backends and checks every motor tick against this circuit.

## Determinism and reproduction

The CPU circuit draws no random numbers when answering. Its state, the timed inputs and path settings determine the output, including the union of tied projections. A frozen query starts with clear queues. Teaching changes the state. The benchmark seed changes the codes and order of lessons. The console seed changes only the encoding for a given text file. Across the two-cue worlds the intact model made 68–98 exact forecasts out of 576 per world before feedback, then 480/480 on each world's unseen set. This range combines code and presentation changes. It does not isolate their contributions.

Two fresh executions of the following ordering command produced byte-identical JSON, also identical to the published file. Two runs of the console demo with the same seed gave byte-identical output. The last four displayed replies were also unchanged when we reversed the **presentation order** of the 32 lessons and tried seeds 42, 43, 44 and 107001. Reversing the **names within the lessons** changed the answers as shown above. These observations apply to this experiment and locked build. They give no guarantee about timing measurements, other models or GPU dynamics.

```sh
cargo build --quiet --locked --no-default-features -p brain-lab --example sequence
target/debug/examples/sequence ordering --seed 107001 --seeds 16 --json > target/ordering-check.jsonl
cmp target/ordering-check.jsonl docs/results/ordering.jsonl
target/debug/examples/sequence quiet --seed 106001 --seeds 16
python3 scripts/check-sequence.py --group propagation
```

For a single world in human-readable form run `target/debug/examples/sequence ordering --seed 107001`. The [original experiment](propagation.md) explains the score fields. In the two-cue task `first` is the first name at +4, `second` the second name at +8 and `opener` the opening volley at +2. Counts of detectors and quiet-only keys sum both teachers within each world. The [CI check](../scripts/check-sequence.py) compares every recorded metric in these three reports.
