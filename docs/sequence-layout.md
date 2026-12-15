# Where should extra neurons go?

## Test set before measuring

Use the growing circuit with **8,192 available context cells**, recycling off, the same 20 spikes per event and 14-spike threshold. Vary the number of available sensory and motor channels independently across 90, 180, 360 and 720. For each larger sensory bank there are more onset cells and more possible sensory columns competing for the same middle pool. Include an intervention where only the last input can use the wider codes, and one where only the first two inputs can. This isolates possible overlap where final transitions drive the readout.

For each of eight fresh seeds 95001–95008, shuffle the same 16 × 8 × 16 grid for all layouts. Teach the same 256 triples in the same order with independent opaque outcomes. Measure all 256 taught and the next 256 untaught combinations. Replace one spike per input on an additional pass. Generate separate codebooks for each width. Keep a codebook fixed whenever that side's width is unchanged. A shift of sensory width changes the representation, not the number of examples. No re-tuning thresholds or synaptic rules.

Track writes, recruited cells, correct, wrong, abstentions, unsupported replies and storage. Require higher recall without more unsupported replies for a useful improvement. Measure whether it matters where the extra channels are made available. These tests cover one narrow problem. No optimality claim about general language or biology follows.

## First observations and planned diagnostic

At 180 channels for early events, final events and outputs we saw 1,937/2,048 clean hits. Increasing output width to 720 left this count unchanged. Increasing only the final sensory width to 720 gave 2,047/2,048. Increasing only the first two sensory widths to 720 gave 1,937/2,048. All layouts declined the 2,048 untaught triples.

To check the interference hypothesis after seeing these results, repeat the same runs while tracking terminal cell IDs and outgoing contacts immediately after a lesson and after all other lessons. Count missed items that were initially correct, kept the same firing population, but no longer have 14 full copies of the original outgoing contacts. Compare with successful items. This is retrospective diagnosis on the same examples. The model will never receive the comparison data during inference.
