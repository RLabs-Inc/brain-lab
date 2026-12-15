# How much of the prompt supports the reply?

## Plan before the follow-up

The [free generation test](continuation.md) failed on unsupported inputs. Strong excitation from one fragment can drown out unfamiliar information. Test a fixed inhibition rule based on which existing delay cells fire. Do not change teaching, correct an answer using the gate, or give the gate labels, expected strings, positions of interest or a copy of the lessons.

Consider the recent taps as points. Connect two when their joint detector exists and fires at these delays. Compare four choices at **every generated step**. Open uses the original readout. Adjacent requires a connection between every two consecutive taps. Shared requires at least one tap connected to every other tap. All requires every possible pair. A single tap must itself be familiar in all restricted versions. The tests of connectivity are programmed. Experience supplies the connections. Each rule can only suppress a forecast.

Train once per teacher as in the original study. Use development seeds 42–44 and reserve 98001–98016. Replay the held-out, unfamiliar, inserted, reordered and extra-prefix tests. Add a malformed six-event prompt made by starting with the first entity, cue and second entity, repeating the cue and first entity, then the separator. Every adjacent pair has occurred in teaching. Test legitimate repeated entities in both positions separately. In that probe, both teachers should produce the same translated name twice. An unrecognized extra prefix remains a positive robustness test. Do not describe a gate as universally helpful if it sacrifices that result.

Finally introduce one previously unseen entity and one previously unseen output name in **one** additional full line per teacher. Use the new entity in the first position with a single cue. Test eleven new partners without feedback and test reversing the positions, keeping the cue, as well as using all three other cues in both directions. Check all original held-out items after the edit. Keep the extra lesson, role, marker and label entirely outside prediction. This distinguishes recombination, local one-example transfer and broader reuse of a new word.

Use the original primary criterion of 90% complete groups and fewer than 1% responses on each unsupported category including the new malformed prompt. Compare silent, partial, wrong and truncated outcomes. A tradeoff or failure stays in the report. No modification of the original test or default rule.

## Development

Seeds 42–44. Open, adjacent and shared connectivity retained all 360 held-out groups. Requiring all pairs lost every group. Adjacent still emitted a partial answer on every malformed chain. Shared produced no answers on the five negative changes, but also lost every otherwise valid reply with a new leading event. After one new lesson shared got 66/66 same-role recombinations, 0/66 reversals and 0/396 other-cue probes. Keep all four arms and the original criteria for replication. The single demonstration uses the first, short cue and one fixed partner within the randomized alphabet. No positive claim about longer cues or reversed roles follows from success there.

## Sixteen untouched worlds

Results across both teachers. Each world contributed 120 groups, 240 prompts per teacher and 48 additional repeated-entity prompts per teacher. Unsupported replies include any output before silence. A malformed chain repeats the cue. Each of its adjacent pairs has been seen. The fourth column sums four separate tests with 7,680 probes apiece.

| Rule | Groups /1,920 | Repeated entity /1,536 | Replies to unfamiliar name, cue, reorder or insertion /30,720 ↓ | Replies to chain /7,680 ↓ | With extra prefix /7,680 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Open | 1,920 | 1,536 | 19,200 | 7,680 | 7,680 |
| Adjacent | 1,920 | 1,536 | 0 | 7,680 | 0 |
| Shared | 1,920 | 1,536 | 0 | 0 | 0 |
| All | 0 | 0 | 0 | 0 | 0 |

**Shared passed the two specified gates** on these worlds and lost every valid reply with the extra prefix. Adjacent failed when all neighbors looked familiar. All required even the pair that had been deliberately withheld. Every restricted rule is programmed, and these numbers give no evidence that the circuit discovered how much support to require. The same checks could be applied to a symbolic table.

### A new name after one example

Every arm recovered the new example itself 32/32 times. The table counts complete replies on new prompts. Eleven partners per teacher were tested for the same cue and role. Reversing the two entities and changing the cue are separate tests.

| Rule | New partner /352 | Reversed /352 | Other cues /2,112 | Original prompts still right /7,680 |
| --- | ---: | ---: | ---: | ---: |
| Open | 352 | 176 | 176 | 7,680 |
| Adjacent | 352 | 0 | 0 | 7,680 |
| Shared | 352 | 0 | 0 | 7,680 |
| All | 0 | 0 | 0 | 0 |

The shared rule was silent on each reversal. On other cues, 1,056 probes gave silence, 352 gave fragments and 704 ended incorrectly. A single demonstration was enough for local recombination in this setting. The result depends on 288 earlier lines using the same vocabulary structure. It does not demonstrate a word meaning independent of position.

[Measurements](results/continuation-support.jsonl) · [Evaluator](../crates/brain-lab/examples/sequence/eval/continuation/support.rs) · [Readout](../crates/brain-core/src/sequence/delay.rs)

## Follow-up planned after trying a smaller example

The three-line [sparse example](../examples/speak-sparse.txt) did not support the new name with the shared rule. The eight-line [example](../examples/speak.txt) did. They differed in vocabulary size as well as experience. Hold the same twelve entities and four cues fixed and compare zero, one, two, three and six distinct partners per entity in each role under each cue. Use the directed ring offsets +1, +2, +3, −1, −2 and −3 in that order. Preserve original shuffled order within each subset. At zero, only the single additional teaching line is observed. At six, all 288 background lines are available.

On fresh seeds 99001–99008 introduce the new entity in the first position with a single partner. For both teachers and each of the four cues, start from a separate copy of the identical background learner. Test the other eleven partners before and after the single lesson. Include a counterfactual lesson with a different, previously unseen output name for the new entity. Count success only if the entire generated sequence ends correctly under **both assignments** for the identical prompt. Check all other cues and reversed roles. Compare open, shared, singles and a whole-symbol conditional table, all trained from scratch on the same lines. A gain over zero exposure would show dependence on prior experience. Require perfect same-role transfer to call a given tested dose sufficient here. Any observed threshold is specific to this language and design.

On development seed 42 the paired circuit went from 0/88 to 88/88 between one and two partners per role. This changes both variety and total examples. Before the reserved run add a matched control. Repeat the same 48 one-partner lines a second time in the original order. Compare with 96 distinct lines. The new name gets just one demonstration in both arms. Keep the 48 unique and 96 repeated conditions distinct in the data.

## Variety helped where repetition failed

Eight fresh worlds, two teachers, four cues and eleven new partners give **704 paired probes** for the same role at each level of prior experience. Each probe must follow two different teachings about the new name. The model sees exactly one of those teachings in each copy. Every complete answer must change to follow its own lesson.

| Prior partners per entity per role and cue | Unique lines | Presentations | Open /704 | Shared /704 | Singles /704 | Conditional table /704 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1 | 48 | 48 | 0 | 0 | 0 | 0 |
| 1 | 48 | 96 | 0 | 0 | 0 | 0 |
| 2 | 96 | 96 | 704 | 704 | 0 | 704 |
| 3 | 144 | 144 | 704 | 704 | 0 | 704 |
| 6 | 288 | 288 | 704 | 704 | 0 | 704 |

Before teaching the new name no arm got the answer right, even under the first assignment alone. With one partner per role the shared circuit was silent on all 704 first-assignment probes. After repeating those 48 lines it finished all 704 replies **incorrectly**. With the same number of presentations spread over two partners per role, it followed both assignments every time. That is a result about these particular examples. Even with partner count held fixed, the connectivity of the training pairs could matter.

At two, three and six prior partners the open circuit and conditional table each got 176/704 reversals and 528/4,224 other-cue probes correct under both assignments. Shared got 0/704 reversals and 176/4,224 other-cue probes at each of those levels. Variation helped inside a familiar construction. It did little to establish the new word's use across constructions. These are correlated tests on eight worlds.

The before-lesson paired count is necessarily zero because the same unmodified learner cannot produce two different targets for one prompt. Individual assignment counts and the single-delay control are more informative. The [per-seed report](results/continuation-exposure.jsonl) retains both scores, including mistakes. The [evaluator](../crates/brain-lab/examples/sequence/eval/continuation/exposure.rs) clones the background circuit before each teaching, then freezes it during every test.

### Replay the checks

```sh
cargo run --quiet --locked --no-default-features -p brain-lab --example sequence -- support --seed 98001 --seeds 16 --json
target/debug/examples/sequence exposure --seed 99001 --seeds 8 --json
```

The [interactive example](continuation.md#try-a-new-name) makes the same distinction between a new partner and a new role in a smaller, hand-written setting. Its result is a demonstration. None of its words enter the randomized tests.
