# What does Brain Lab actually learn?

Our goal is a system that acquires new associations **and ways of communicating** during interaction. A person should be able to teach a new expression, use it with another name, correct a misunderstanding and expect the system to say when it lacks evidence. Today these abilities are separate experiments. **There is no general conversational model here yet.**

## Follow one answer

Suppose you teach `Mira likes samba.` and ask `What does Mira like?`

1. [Language rules](../crates/brain-lab/src/chat/language.rs) recognize this sentence and question. The programmer supplied the idea of a preference and the correspondence between “likes” and “like”.
2. The [memory](../crates/brain-lab/src/chat/memory.rs) encodes the subject and relation. The default CPU route computes addresses from a seeded digest. With `--spiking`, activity from a fixed Metal circuit supplies the addresses. Neither route sees “samba” when forming this cue.
3. Teaching adds the word to a decoding vocabulary and writes signed fragments of its pattern into sparse weight rows. A correction writes new values to those rows. Nothing trains in the background.
4. A question activates the rows, scores the stored candidate patterns and applies fixed score and margin thresholds. **Which word wins is learned.** The choice to refuse weak matches is programmed. A collision can still cause an error.
5. [Conversation code](../crates/brain-lab/src/chat.rs) controls wording, follow-ups, pronouns, corrections, chains and category checks. `Why?` prints a lookup path. A path can faithfully explain a wrong retrieval. Repeating a successful answer in a new template tests the programmed parser as well as memory.

A stored vocabulary is real storage. A checkpoint contains learned information even without a list of triples. Ordinary chat neither learns the English rules nor composes unrestricted prose. Read the [grammar](chat-grammar.md) and [checkpoint guide](checkpoints.md) before interpreting a demo.

## Evidence by experiment

| Experiment | Supplied by people or code | State that changes with experience | Defensible interpretation |
| --- | --- | --- | --- |
| [Chat and audit](chat-audit.md) | Grammar, cue mapping, relation traversal, thresholds, rendering | CPU associative weights and decoding vocabulary on **both** backends | Online storage and recovery of arbitrary supplied values under a controlled grammar |
| [Binding](experiments.md) | Direct owner and object slots, candidate values, episode boundaries | Readout for each episode | One-shot recall, separate from parsing |
| [Context](experiments.md) | Character boundaries, two labels, fixed dynamics, prefix split | Supervised mean traces for two classes | Earlier cues can be decoded under these conditions |
| [Word roles](role-experiment.md) | Token boundaries, two roles, classroom labels, a window of neighboring observations | Signed position weights shared across candidates | Limited transfer within a synthetic language. This code never answers chat questions |
| [Order circuit](circuit.md) | Sensory wiring distribution, leak, spike threshold, response time, forced exploration and payoff | Hidden-to-motor weights, plus exposure bits in one diagnostic | Scalar feedback can teach order-dependent choices. Hidden wiring is fixed. Familiarity remains unreliable |
| [Autonomous propagation](propagation.md) and [word order](return-path.md) | Synthetic task, input timing and clamps, 24-tick paths, coincidence, competition, optional quiet teaching and 36-tick readout | Sensory contacts, delays, signed motor weights, quiet-only offsets and a separate display vocabulary | Returning spikes changed both names on a task designed to need an intermediate word. Whole-symbol counts matched the final score. Timing changes and unfamiliar inputs remain unreliable |
| [Activity-driven execution](frontier.md) | Frozen graph format, packet scheduling, thresholds, competition, indexing rule and bounded queue capacity | The same CPU learner supplies the projections. Training channel counts affect memory layout. Queries make no weight changes | CPU and Metal matched all reference spikes on the synthetic controls. Execution agreement preserves successes and errors. No additional learning or energy benefit established |
| [Resident updates](live.md) and [Metal scheduling](dispatch.md) | Same teaching clock and voting rule. CPU groups recent events, assigns rows and manages capacities. GPU scheduling, queue limits and priorities are supplied | Observed contacts, silent offsets and activity counts on CPU. Signed weights and cached motor projections updated on Metal in both live GPU modes | Both name slots fell silent under equal opposing evidence. Matching the CPU verifies execution. A speedup on independent batches does not establish conversational competence or energy efficiency |
| [Metal hardware study](metal-hardware.md) | Frozen packing, 32 SIMD lanes, a 24-tick history per mask, a 64-arrival limit and an optional programmed rule for selecting full scans. Controlled bursts are synthetic | Uses existing CPU-learned projections. Queries update temporary activity only. Timing probes and host verification cannot change predictions | Every tested schedule reproduced the reference including mistakes. CPU won single queries and eight workers won the frozen batch comparison. No new language skill or energy saving was demonstrated |
| [Grouping active connections](metal-grouping.md) | Striped or packed scheduling, CPU bitsets, a 24 KiB byte index derived from required input masks, and deliberately wired recurrent tests | Frozen projections from the same CPU teacher in the prompt study. Only temporary spike histories, arrival counts and motor traces change during inference | The GPU led at 240 independent sustained streams. CPU histories won on the trained prompts. A programmed ring is a hardware load and provides no learning evidence |
| [Continuous Metal](continuous-probe.md) | Character coding, output blocks, timing, immediate plasticity and reward schedule | Synaptic weights and eligibility, optionally structure | A simulation with measurable activity. Accuracy on the small repeat gives no evidence of a useful reward advantage |
| [Epoch simulator](../crates/brain-lab/src/laboratory.rs) | Explicit teaching spikes, graded feedback, character decoder, adaptation formulas | Plastic synapses and enabled adaptive parameters | Replay of seen text. Generating a familiar prefix is weak evidence of transfer |

### What changed in the legacy measurements

- [Reward-modulated STDP](../crates/brain-gpu/tests/reward_stdp.rs) in the epoch network previously changed weights directly while the credit used by later rewards stayed zero. The repaired pathway accumulates timing credit first. On an identical pair of spike histories the signs of the changes reverse with the dopamine signal. This verifies one mechanism. The continuous runner has a separate path that still combines direct and reward updates.
- Epoch replay freezes learning and resets dynamics. The same [winner rule](../crates/brain-lab/src/generation.rs) handles generation and replay. Ties, non-finite scores and silence abstain. The denominator retains misses. Differential sign agreement between CPU and GPU measures implementation agreement. Accuracy requires selecting the correct character. Output silence earns no chemical teaching reward.
- The epoch network now uses the requested trace and eligibility decay and the low 32 bits of the seed for wiring. Prior runs with nondefault flags may differ. Adaptive settings can subsequently change parameters. The continuous CLI has its own configuration and does not forward the two epoch decay flags.
- `--free` still executes programmed heuristics. [Feedback](../crates/brain-lab/src/adaptive.rs) uses actual prior measurements. The old fixed autonomy totals had no empirical basis. **Epoch log compatibility** changed. Readers must tolerate missing `autonomy.network_derived_count`, `autonomy.partially_derived_count` and `autonomy.total_params`. Individual source flags remain. Continuous schema v2 and chat checkpoints are unaffected.

## How we will decide what to keep

The [simulator review](simulator-review.md) follows the signal through the implementation and explains why reward timing, wiring seeds and the sensory pathway matter.

Keep the Metal kernels, sparse indexing and controlled dialogue as reference systems. Build and falsify small learning mechanisms separately before expanding the large simulator. The [continuous intervention](continuous-probe.md) found a direct pathway capable of bypassing the middle layer. The [order circuit](circuit.md) removes that path and makes each update inspectable. Their workloads differ, so we cannot claim the small circuit beats Metal.

The next integration test should give both designs the same cues, feedback opportunities and response deadlines. Measure the first cue's influence after an identical ending. Disable direct sensory-to-output edges while preserving a calibrated relay, then compare frozen, feedforward and recurrent variants with the same teaching rule. Include unfamiliar starts, endings and combinations of familiar words. Track false answers, latency and storage alongside correct answers. Keep that test separate from English until a learned component can replace one named grammar rule on held-out wording.

## Ground rules for new experiments

1. **Name the skill and the shortcut.** Specify the split, primary score, simplest strong baseline, and what would make us reject the claim before tuning. Keep initial failures. Reserve fresh seeds after inspecting a result.
2. **Isolate teaching.** Keep answer keys, sample IDs, target-dependent ordering, labels and fixtures outside the inference path. Predict before feedback. Freeze during evaluation or report online results separately. Never answer from an oracle when the model abstains.
3. **Locate the change.** Name every persistent state item, where it is written and how it reaches the answer. Report host buffers, token boundaries, candidate masks, thresholds and other scaffolding. Activity and changing weights alone prove neither learning nor usefulness.
4. **Try to break the explanation.** Change what the teacher says while fixing the question. Hold out combinations. Remove learned state, mute the claimed pathway, restore it and compare against simpler alternatives. A broken negative control invalidates that claim. Dependence on spikes alone gives no evidence of a benefit over simpler inputs.
5. **Count mistakes honestly.** Publish denominators, per-seed counts, abstentions, untouched cases, and guesses on fully and partially unfamiliar inputs. Explain correlations and limitations. Use synthetic examples for public reports. Keep real user data private.
