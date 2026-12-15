# Can a word change places after one lesson?

## Plan before implementation

The previous [one-example experiment](continuation-support.md) learned a new association in a familiar role and usually lost it when the word changed position. Test whether the circuit can share a sensory association across delays while separately learning **when** to use it. Keep the same 12-event window, randomized 20-of-180 spike codes and one-step feedback. The learner sees each complete line as one stream. It has no prompt delimiter semantics, supplied roles, answer positions, reference translation, future events or stored sentences.

### Mechanism to test

Recruit exact detectors for observed spike populations. A source that fired in the recent window adds one contact count to the newly observed population, independently of its delay. For each active source let targets compete by squared co-occurrence count divided by the target's total exposure. This discounts common outputs. A tied maximum activates nothing. Also learn ordinary direct motor contacts on each single delay detector.

Each such detector may excite any of the 12 delays. Before changing the associations, check which sources would have activated the observed population. Reinforce those delay connections and depress the others. During generation, positive delay votes open the corresponding source's learned projection. Direct and routed votes compete. Conflicting ties are silent. This is a **programmed factorization** of timing and event identity. The association rule, exact detection, delay range and competition are supplied. No particular meaning or word order is supplied. A detector for a complete frame can act as a discrete symbol. Compare with explicit counts.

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
