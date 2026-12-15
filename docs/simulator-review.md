# Which parts of the simulator should we keep?

**Keep the simulation machinery. Replace the learning loop in a separate experiment.** The next milestone is a circuit that recognizes a specific experience, changes its answer after correction, and withholds an answer when a crucial part of that experience is missing. The ordinary chat program remains useful as a simpler comparison.

## Where the evidence points

### 1. A spike can reach the answer without going through the middle

The [flat network](../crates/brain-gpu/src/continuous.rs) draws both endpoints across all zones. The [initialization shader](../crates/brain-gpu/shaders/init/init.metal) gives sensory connections into the output the same boost as connections into the middle. A flat network with a large middle zone is therefore no guarantee that middle neurons drive the decision.

The [controlled experiment](continuous-probe.md) removes just the direct pathway while leaving the relay intact. With 600 middle neurons there were thousands of middle spikes per run, yet **zero output spikes across three runs**. Increasing relay strength restored activity. That version scored 46/300. A constant guess of the most frequent character scores 75/300. We need a trained path from the state that represents context to the choice.

### 2. Credit accumulates more broadly than the scored decision

The [continuous loop](../crates/brain-lab/src/continuous.rs) injects the current character, advances the simulation, scores the next character before injecting it and samples feedback at deadlines. The [sparse kernels](../crates/brain-gpu/shaders/sparse/sparse.metal) apply direct timing changes and accumulate essentially the same timing signal in an eligibility trace. Later scalar reward adds a second change with a 0.01 learning rate. With a 0.999 decay, about 90.5% of an isolated trace remains after 100 ticks. The scalar path does not clear that credit on payment. Displayed dopamine is released after the scalar update and does not drive it.

At the 50-tick input and 100-tick feedback defaults, repeating `ab` pays only every second prediction. The first prediction is for `b`, so only predictions for `a` earn feedback. The separate micro probe uses a 20-tick input period. Moving or omitting reward there changed some decisions but offered no measured accuracy advantage. A useful check is to rotate the stream relative to the feedback schedule.

The older [epoch network](../crates/brain-gpu/src/network.rs) has a different rule. The [reward repair](learning-claims.md) there does not change continuous plasticity.

### 3. A high diagnostic score can coexist with total silence from the decoder

[Observation code](../crates/brain-lab/src/observe.rs) compares activity in different output blocks and tracks consistency for a target. Consider two output blocks with activity `[1,0]` and `[0,1]` repeated on every trial. Their spatial patterns differ and remain perfectly stable, but their mean activities tie. The decoder abstains every time. Use these traces to debug activity. Judge behavior with predictions, abstentions, a strong baseline and response to intervention.

### 4. Different seed numbers can mean almost identical experiments

The connectivity shader hashes the sum of slot index and seed. For raw seeds 42 and 43 with 504,000 slots, 503,999 generated endpoint pairs coincide after a one-slot shift. The current flat initializer can also generate self-connections despite the configuration flag. Use widely spaced wiring seeds for flat-network comparisons and inspect the generated edges. Chat, role and context experiments already derive wiring seeds separately. Changing existing checkpoint wiring would require a compatibility plan.

## What the smaller circuit contributes

The [new CPU circuit](circuit.md) isolates two distinct time scales. Hidden voltage carries context briefly and the learned output synapses persist. An experiment can remove voltage, shift the reward, or transfer the weights to a clean circuit. This makes it possible to tell what caused a particular success. It also exposes a serious failure when a familiar ending follows an unfamiliar beginning.

| Keep available | Require before promotion |
| --- | --- |
| Metal kernels, sparse dispatch, zone and spike measurements | Check against a small deterministic reference with identical inputs, resets and learned state |
| Associative chat and the exact-token role readout | A learned replacement must handle unseen wording and unknown inputs with the relevant grammar branch disabled |
| Continuous and epoch runners as historical controls | Compare identical episodes, equal credit opportunities and the same decoder before claiming a benefit |
| Small circuit and its exposure diagnostic | Test new combinations of familiar cues, partial novelty, corrections and longer sequences before using it for dialogue |

## Next decision

Teach short sequences in which the same ending requires different answers. Include a case where a familiar start and a familiar end have never occurred together. Compare an exact sequence table, a simple ordered feature model, a feedforward spiking circuit and a recurrent one. Give them the same stream, correction budget and answer vocabulary. Score before every update. Publish wrong answers, refusals, memory costs and latency. A gain confined to replay, or bought by guessing more often on unfamiliar inputs, is insufficient reason to expand the simulator.
