# Can the circuit finish a reply on its own?

## Plan before measurement

Can the same inputs start two different learned word orders, with no further stimulation? Does each word need activity from the preceding output? A delayed path from the prompt could schedule the entire reply in parallel. Simply observing a sequence would leave that explanation open.

Use [the existing synthetic language](continuation.md#synthetic-language) with independent development worlds 42–44, then reserve 105001–105016. Teach one pass of 288 shuffled lines per teacher per world. Every ordinary event including the final line marker arrives two ticks after its predecessor. Opposite teachers reverse the two output names for every cue, with identical prompts, alphabets and lesson order. The 240 unseen prompts per teacher use familiar fragments. Neither these prompts nor their complete replies occur in teaching.

Try a clocked CPU circuit with 24 ticks of propagation, single and paired delayed coincidences, and signed synapses to the 180 motor channels. Reuse the earlier complete positive projection rule. At each tick let the strongest active projections through together, including simultaneous winners. Return all their spikes to the network. Compare removing the competition and letting every competent projection through. External events override internal firing during presentation. No text decoder, candidate filter, teacher signal or special stopping action may intervene after release. Keep ticking through gaps, collisions and the line marker. No learning from a generated response.

Score 36 ticks after the last input. Require every expected volley at its taught spacing, including the end marker, and zero other spikes through the deadline. Also report correct through the marker regardless of later activity, activity after a correct ending, simultaneous incompatible outputs, silence and activity near the deadline. Report first responses before teaching each line separately from frozen replay. A group requires exact success in both prompt directions under both teachers.

Compare intact propagation, all projections, cutting only motor re-entry (delayed prompt currents survive), clearing older paths between events, no plasticity, shuffled replies within each cue and the previous whole-symbol conditional counter with its host loop and stop rule. Track losses and gains from cutting re-entry on the same prompts, including the first and second output names. An unfamiliar first name, an unfamiliar cue, and an entirely unfamiliar prompt have no assigned answer. Count any output. Probe separately with one extra quiet tick before the final input and with an unfamiliar event inserted in that position at normal cadence. Count premature output during quiet input ticks.

Require 90% exact held-out groups and a 20 percentage point lead over cleared, frozen and shuffled controls for autonomous ordered continuation. Require a further 20 points over the re-entry cut to credit returning spikes for whole replies. Check whether losses affect the words or just the ending. Claim an advantage over the host loop only with a 20 point lead over the count baseline. Require 90% exact groups on each timing change for robustness and less than 1% activity on each unsupported class for reliable silence. Preserve failures. These probes cannot establish natural language understanding or biological fidelity.

## Development

Across 42–44, all 1,440 held-out traces were correct through the first end marker, and zero were quiet afterwards. The same thing happened with the return path cut. A console trace showed two end markers, so also count correct prefixes followed *only* by additional markers. Keep the primary score fixed. Measure a second empty tick in the timing probe to match the duration of one inserted event. The event-driven reference receives no indication of either physical pause. The all-unfamiliar check repeats the same opaque four-event prompt in each world.

## Reserved worlds

[Per-world measurements](results/propagation.jsonl) on 105001–105016. In each pair below the first count is correct **through** the marker. The second also requires silence afterwards. We keep the observation window open for 36 ticks, even after a correct or unreadable volley. The symbol baseline alone uses a host that stops reading at the marker.

| Path | Before lesson /9,216 | Frozen replay /9,216 | Unseen /7,680 | Exact groups /1,920 |
| --- | ---: | ---: | ---: | ---: |
| Strongest projections | 3,815 / 0 | 9,216 / 0 | 7,680 / 0 | 0 |
| All competent projections | 35 / 0 | 9,216 / 0 | 7,680 / 0 | 0 |
| Disconnect returning spikes | 4,103 / 0 | 9,216 / 0 | 7,680 / 0 | 0 |
| Clear older impulses | 0 / 0 | 0 / 0 | 0 / 0 | 0 |
| No learning | 0 / 0 | 0 / 0 | 0 / 0 | 0 |
| Shuffled replies | 1 / 0 | 0 / 0 | 0 / 0 | 0 |
| Whole symbols with host stop | 3,815 / 3,815 | 9,216 / 9,216 | 7,680 / 7,680 | 1,920 |

**The circuit failed the primary test.** Every correct held-out ending in the first three rows was followed by at least one more end signal, with no other extra words. None was still active in the final six ticks. Cutting re-entry lost and gained zero first names, second names or complete word sequences. Delayed input paths alone sufficed to generate both orders. Clearing those paths lost every ordered continuation. Removing competition hurt during learning. We cannot credit recurrence with the order here.

With either one or two extra quiet ticks the intact model fired prematurely on 7,680/7,680 attempts per change and gave zero exact replies. An inserted unfamiliar event also gave zero. The event-based table ignored the pauses by construction and also failed the insertion. The intact model emitted something for every unfamiliar name and every unfamiliar cue, but stayed quiet on the entirely unfamiliar probe. The table produced output on 3,840 unfamiliar names and zero unfamiliar cues. Repeating the all-unknown question many times provides only one distinct case per world. Reliability and robustness both failed.

## What travels through the network?

The [CPU circuit](../crates/brain-core/src/sequence/delay/wave.rs) operates in discrete ticks. It reuses the signed projection rule from [delayed coincidence](continuation.md). This is a simplified model with explicit delays, binary firing and synchronous competition. There is no membrane voltage, conduction noise, background firing or learned tokenization. The older Metal simulator, the event-driven relay and chat are unchanged.

| Supplied by the program | Changed by teaching |
| --- | --- |
| Each external event has 20 active channels out of 180. The host supplies timing, training lines, resets, the opportunity to continue, and one additional pattern at the end of each line. | Which sets of 20 contacts form sensory assemblies, stored by exact pattern. |
| A firing assembly sends one impulse down each learned path. Delays range from 1 to 24 ticks. Detectors require one impulse or two coincident impulses from distinct delays. | The single and paired contacts that were coactive before observations, their delays and the lists of outgoing paths. Every qualifying pattern is recruited, with no fixed budget or pruning. |
| Active detectors add one to each observed motor channel and subtract one from every absent channel, with saturating signed 32-bit arithmetic. In this first experiment empty ticks cause no updates. | The 180 signed synapses per detector. Their current projection and strength are cached after each update. |
| A projection needs exactly 20 positive synapses. The weakest positive weight gives its strength. The strongest projections fire together. The open condition removes this competition while keeping the projection requirement. | Which motor channels receive spikes and which delayed paths can reliably cause them to fire. |
| A nonempty motor volley excites every assembly whose 20 contacts are present, including subsets of a collision. All simultaneous spikes are combined by union. | The actual responses, including simultaneous incompatible volleys, omissions and repeated endings. No target strings, rules for ordering names or special end behavior occur in the circuit. |

The [host](../crates/brain-lab/examples/sequence/propagation.rs) buffers one lesson and inserts a blank tick between input events. During training it visits the line in order. Only previous observed events can activate detectors for the current update. Input events clamp the corresponding tick during a query. On other ticks pending signals arrive, including during input gaps. A ring of 24 queues contains detector IDs in flight. A count array accumulates their impulses for the current tick. These buffers start empty on every run. No weights change in a run. The host stores the 36 returned volleys **before** decoding anything. A prompt can therefore start a reply without a single motor spike coming back. In contrast, the older [host loop](../crates/brain-lab/examples/sequence/speak.rs) appends each predicted event to history and stops on silence or a designated end pattern.

The console splits case-sensitive words on whitespace, assigns seeded sparse codes and maintains a display vocabulary from lessons. A leading `>` means query. Other punctuation has no special role. A collision of word codes is an error. The evaluator uses randomized patterns directly. Its [generator and scorer](../crates/brain-lab/examples/sequence/eval/continuation/propagation.rs) hold the prompts, expected events, stop identity, teacher choice and score windows. None enters the motor competition. Before each teaching line a fresh frozen run forecasts the response to its prompt. The shuffled arm scores that forecast against the shuffled lesson and later probes against the intended teacher.

In the per-seed data, `first` and `second` measure individual name slots. `words` checks every word and intervening tick. `through_end` additionally checks the ending. `exact` requires silence through tick 36. `mixed` counts traces with a volley wider than 20, `late` counts activity on ticks 31–36 and `premature` counts activity during prompt gaps. These diagnostics overlap. Only the post-prompt interval contributes to exactness. Unknown-input counts include any firing during a gap or after release. The symbol control uses [one- and two-event conditional counts](../crates/brain-lab/examples/sequence/eval/continuation/baselines.rs) with a majority margin, host feedback and a host stop. It cannot produce collisions. Its outputs are placed at the usual cadence for scoring.

## Reproduce

```sh
cargo run --quiet --locked --no-default-features -p brain-lab --example sequence -- propagation --seed 105001 --seeds 16
python3 scripts/check-sequence.py --group propagation
```

[Next experiment](return-path.md) tests learning from quiet ticks and a task in which returning spikes can control name order.
