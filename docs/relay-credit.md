# Which earlier activity deserves credit?

## Plan before implementation

In the [first relay study](relay.md) two new entities presented together were indistinguishable from counts alone. Does learned timing supply useful credit even when there is no reliable translation yet?

Keep the same network. Before the next event arrives, allow a unique strongest positive delay gate to mark one currently active source if it beats every direct motor vote. After observation, add one extra association count to that source alone, alongside ordinary co-occurrence updates. The delay can win with no known output yet. Do this on **every event from the start** with no special check for names, novelty, grammar or task phase. Normal exposure counts and motor teaching stay unchanged. The extra unit, choice of a single source and competition against direct votes are programmed. The chosen delay comes from prior learning. Compare with no extra credit and with the same update moved one slot older, wrapping at the window boundary.

Use 42–44 for development and 102001–102016 for replication. Repeat the original tests. In a fresh copy per cue teach a single line containing two new entities with two new labels. Swap the assignments in a matched copy. Test each name separately in either position with an old partner under all cues. Test them together in the reverse order under the taught cue and in both orders under every other cue. Never credit a replay of the joint line. Again require exact completion under both assignments and both ordering conventions. Include the earlier paired circuit and a learner with corrupted background feedback. Measure ordinary held-out accuracy, false replies and any loss of the previous one-example transfer.

Require 90% exact paired answers for separately questioned co-taught names, including changed cue and position, and for the new orders of the pair. Require a lead of at least 20 percentage points over no extra credit, shifted credit and scrambled teaching on those changed-role and new-order tests. Retain at least 95% of original held-out recall. If it works, the claim is timing-assisted disambiguation inside this artificial language. Use the same unsupported-input criterion as before. Do not install a fallback.

## Development

On 42–44, the extra vote restored all 24 original-position and 24 reversed-role probes. Other cues scored 70/72 in the same role and 71/72 with roles changed. New orders of the joint pair scored 81/84. Uniform and shifted credit both got zero in these five categories. The previous circuit got only the 24 original-position probes. Add a whole-symbol counting implementation before the reserved run to test whether spiking output weights are necessary. Keep the circuit unchanged.

A tiny text example with only one cue stayed silent on the reversed pair even with extra credit. A second example interleaving an opposing cue transferred both names, but still produced a fragment on another query. Keep both examples as demonstrations of the limits.
