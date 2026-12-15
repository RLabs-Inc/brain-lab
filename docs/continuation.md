# Can the circuit finish a sentence it has never heard?

## Plan recorded before implementation

The [sequence circuit](sequence-memory.md) could recall taught endings but usually stayed silent on new combinations. Try predicting **a whole new continuation**, including when to stop. Give the learner the next event only after predicting it. On a frozen test, feed each prediction back as the next input. Never supply the correct intermediate words, a target length, a list of possible answers or a second attempt.

### Hypothesis

Some regularities concern **two** earlier events together. For instance, who appears first in a reply might depend on a name and an action. A cell sensitive to both events at two delays can be shared by many utterances. If this works, we should be able to change the convention by changing the examples alone.

Use the same 20 simultaneous spikes out of 180 as before. Save the last 12 frames of activity, reset it at each new line and learn from every event including a line-end symbol. Recruit detectors for each active single delay and each pair of distinct delays. Require all afferent contacts to fire at their delays. During a lesson, add one unit to each active detector's output weights for the observed spikes and subtract one for absent spikes. At prediction, a detector needs exactly 20 positive motor weights. Its weakest positive vote sets its strength. Take the strongest pattern and refuse ties between different patterns. These choices, including the memory window and learning rule, are designed. Which contacts become active and what they predict depend on observations.

This is a discrete neural model with a strong bias toward recurring delayed conjunctions. Exact coincidence can be indexed directly. A conditional frequency table over the same events may be equally good. Test it. The circuit gets spike patterns alone. No word identities, role tags, question labels, answer positions, special transformations, syntax or built-in copy operation. The host supplies whitespace tokenization, line boundaries and the opportunity to continue a prompt. A vocabulary can display only exactly matching patterns.

### Synthetic language

Use 42–44 for development and reserve 97001–97016 for replication. In each world, randomly assign distinct opaque patterns to twelve entities, four cues, a common separator, twelve unrelated output names, connecting words and a stop signal. Inputs are four events, an entity, a cue, a different entity and the separator. The response contains the two translated names separated by one or two connecting words unique to the cue, then stop. For each length, one cue preserves order and one reverses it. The second teacher flips order on **all** cues with the same vocabulary, prompts and teaching order. The code defining this miniature language belongs only to the evaluator.

Randomly arrange the twelve entities on a ring. Train once on all directed pairs at circular distance one through three under every cue. Hold out both directions of every other pair under every cue. Shuffle the 288 lessons and test the 240 held-out prompts without feedback. Each entity occurs equally often in each role and every cue is familiar. No target continuation in the test may occur as a complete training continuation. Repeated fragments are intentional.

### How to falsify the claim

- Score the entire generated reply including the end signal. Count a prompt as paired only if it is right under **both** teachers. Also require both directions of a pair under both teachers for the group score. Report frozen replay separately. Stop after 12 predictions and count truncation as failure.
- Measure online word forecasts over *all* events and complete free generations before each lesson, separately from post-training tests. Distinguish errors, silence, partial replies and truncation. No learning from guesses.
- Check a new name, a new cue, swapping the two adjacent middle events and inserting an extra event between cue and second name. Count every unsupported reply, including partial output. Also test prefixing one extra event before an otherwise supported prompt as a separate robustness check.
- Compare single delays, keeping only the latest event after training, no learning, shuffled whole replies within each cue, the earlier recurrent circuit, latest full-prefix lookup and a whole-symbol frequency table with the same one- and two-delay predictors. Keep shuffled output words and lengths intact. For controls that cannot learn, score frozen probes only.
- Require at least 90% of held-out groups under both teachers and a lead of at least 20 percentage points over single delays, shuffled labels, frozen, last-only and full-prefix lookup to claim a contribution from the delayed pairs. A useful dialogue candidate **also** needs fewer than 1% unsupported replies in each category. Record these as separate gates. A tie with the conditional table gives no evidence of a neural advantage.

A successful result here would demonstrate recombination within a tightly controlled language. All words and all cue conventions have appeared before. It would say little about open-ended language, learning a new word in one shot or retrieving arbitrary facts. Preserve the failures as well as the successes.

## Development observations

The first run exposed a capacity refusal in the previous recurrent circuit. Keep its 256 context slots per channel. Count every refused event, then advance the activity without learning that event. There were 4,592 refused updates across the six development streams. The full-prefix table supplies a second reference without this capacity limit.

On seeds 42–44 the new circuit generated 1,440/1,440 exact held-out replies across both teachers, including stop. All 360 groups passed. Single delays, frozen, shuffled, last-only, recurrent and prefix lookup scored zero groups. **The whole-symbol conditional table tied the circuit**. On the same prompts with one unknown first name there were 720 partial replies. A new cue gave silence, but reordering the middle events or inserting one unknown event each elicited 1,440/1,440 responses. The circuit only got 683/1,728 complete replies on the first encounter before training on that line. Proceed unchanged to the reserved worlds.

The shuffled control scores its online responses against the observed stream and its frozen replay against the intended teacher. The last-only control reads only the most recent event after training on entire histories. Report its online numbers as restricted forecasts with full-history updates. A stop alone on an unsupported prompt counts as an answer. A silent response after emitting any words counts as partial.

## Reserved results

All 16 independent worlds used identical counts per condition. Items within a world share conventions and observations. The two teachers are paired. A group contains two prompt directions scored under both teachers. Online replies were generated *before* learning each line. Frozen replay came after the entire stream.

| Method | Online exact /9,216 | Frozen replay /9,216 | Held out /7,680 | Groups /1,920 |
| --- | ---: | ---: | ---: | ---: |
| Delayed pairs | 3,829 | 9,216 | 7,680 | 1,920 |
| Single delays | 18 | 0 | 0 | 0 |
| Last event at readout | 0 | 0 | 0 | 0 |
| Frozen | — | 0 | 0 | 0 |
| Replies shuffled within cue | 5 | 3 | 0 | 0 |
| Previous recurrent circuit | 0 | 4,708 | 0 | 0 |
| Latest full prefix | 0 | 9,216 | 0 | 0 |
| Conditional table | 3,829 | 9,216 | 7,680 | 1,920 |

The circuit completed both orientations under opposite conventions for every held-out group. All 7,680 additional probes with an unfamiliar leading symbol were also correct. The previous recurrent circuit refused 24,130 individual updates. A full-prefix table remembered every line yet also failed to recombine. Capacity alone cannot explain that result.

**Transfer passed. Reliability failed.** Of 7,680 probes per change, the new circuit produced 3,840 partial replies to an unfamiliar first entity and stayed silent on every unknown cue. Swapping the middle two events produced 1,920 finished and 5,760 partial replies. Inserting an unknown event produced 3,840 finished and 3,840 partial replies. The conditional table matched all of these totals. Both can respond to fragments of an unsupported prompt.

**Real-time performance is lower.** During training, 42,022 of 78,336 individual events were forecast correctly, 11,262 incorrectly and 25,052 with silence. Before observation of each new line the circuit produced 3,829 exact free generations, 2,502 wrong finished replies, 1,152 partial replies and 1,733 silences. No complete replies were credited for merely predicting one word. Each trained model recruited 3,299 cells with 2,375,280 bytes of signed motor weights alone. Allocation overhead, detector contacts, temporary state and any text vocabulary cost extra.

The [per-seed report](results/continuation.jsonl) compares the [circuit](../crates/brain-core/src/sequence/delay.rs), [controls](../crates/brain-lab/examples/sequence/eval/continuation/baselines.rs) and [teacher](../crates/brain-lab/examples/sequence/eval/continuation.rs). The index stores exact one- and two-event sensory patterns at given delays. It is real associative storage. The whole-symbol control counts competing next words for the same predictors and takes the strongest positive majority margin. **There is no evidence of a neural advantage here.** There is evidence that pairing earlier events supports novel combinations under these particular conditions.
