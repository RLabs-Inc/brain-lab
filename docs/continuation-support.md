# How much of the prompt supports the reply?

## Plan before the follow-up

The [free generation test](continuation.md) failed on unsupported inputs. Strong excitation from one fragment can drown out unfamiliar information. Test a fixed inhibition rule based on which existing delay cells fire. Do not change teaching, correct an answer using the gate, or give the gate labels, expected strings, positions of interest or a copy of the lessons.

Consider the recent taps as points. Connect two when their joint detector exists and fires at these delays. Compare four choices at **every generated step**. Open uses the original readout. Adjacent requires a connection between every two consecutive taps. Shared requires at least one tap connected to every other tap. All requires every possible pair. A single tap must itself be familiar in all restricted versions. The tests of connectivity are programmed. Experience supplies the connections. Each rule can only suppress a forecast.

Train once per teacher as in the original study. Use development seeds 42–44 and reserve 98001–98016. Replay the held-out, unfamiliar, inserted, reordered and extra-prefix tests. Add a malformed six-event prompt made by starting with the first entity, cue and second entity, repeating the cue and first entity, then the separator. Every adjacent pair has occurred in teaching. Test legitimate repeated entities in both positions separately. In that probe, both teachers should produce the same translated name twice. An unrecognized extra prefix remains a positive robustness test. Do not describe a gate as universally helpful if it sacrifices that result.

Finally introduce one previously unseen entity and one previously unseen output name in **one** additional full line per teacher. Use the new entity in the first position with a single cue. Test eleven new partners without feedback and test reversing the positions, keeping the cue, as well as using all three other cues in both directions. Check all original held-out items after the edit. Keep the extra lesson, role, marker and label entirely outside prediction. This distinguishes recombination, local one-example transfer and broader reuse of a new word.

Use the original primary criterion of 90% complete groups and fewer than 1% responses on each unsupported category including the new malformed prompt. Compare silent, partial, wrong and truncated outcomes. A tradeoff or failure stays in the report. No modification of the original test or default rule.

## Development

Seeds 42–44. Open, adjacent and shared connectivity retained all 360 held-out groups. Requiring all pairs lost every group. Adjacent still emitted a partial answer on every malformed chain. Shared produced no answers on the five negative changes, but also lost every otherwise valid reply with a new leading event. After one new lesson shared got 66/66 same-role recombinations, 0/66 reversals and 0/396 other-cue probes. Keep all four arms and the original criteria for replication. The single demonstration uses the first, short cue and one fixed partner within the randomized alphabet. No positive claim about longer cues or reversed roles follows from success there.
