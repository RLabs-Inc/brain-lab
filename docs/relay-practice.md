# Can old examples teach a new sentence form?

## Before measurement

Inserting one event immediately before the last prompt event broke every generation in the [variable-length test](relay-forms.md). Now let the learner hear the new form on familiar entities only. Can it still use the two new names **without ever hearing them in the new form**? And will it still answer the original forms?

Compare the timing-credit relay with an otherwise identical network that recruits both single and two-delay control cells. This is the same generic pair detector used in the [first continuation study](continuation.md). A pair can condition a timing gate on two pieces of earlier activity. No special word, onset, filler, ignored event or grammar rule enters the circuit. The larger network uses extra synapses. Include the paired variant with credit shifted one slot.

Use development worlds 42–44, then 104001–104016. Reuse the four randomized shapes and paired teachers. After the initial 288 lessons teach a single two-name introduction under one cue per world, cycling the cue index across seeds. From the resulting state make three independent copies. One repeats the 288 ordinary lessons. One hears those same lessons, in the same order, with one shared unfamiliar event inserted immediately before Q. The third hears the insertions with whole replies shuffled within cue. Keep all four counterfactual models separate. The extra practice stream contains neither newly introduced name nor either new output label. Record background and practice forecasts before feedback.

Before and after practice test each new name with a familiar partner in both positions across the four cues, and all seven additional orders of the new pair, in both original and inserted forms. Use exact generation including stop under both teachers and both assignments. No probe ever teaches. A successful result needs at least 90% both with and without the insertion on the single-name probes, 90% on new pair orders with the insertion, and a 20-point advantage over the repeated and scrambled streams on the inserted probes. Count any losses on original prompts. Report ties, wrong answers and incomplete replies. No claim of robustness to completely new words follows from success after practice.

## Development

On seeds 42–44 the original relay got 45/48 single-name probes before extra practice and 0/48 in either form after practice with the insertion. The paired variant began with 23/48 and ended with 16/48 in each form. On inserted pair probes it got 6/21 after practice. Extra temporal contacts did not uniformly improve performance. Proceed with the same arms and fresh seeds. Inspect the loss of previously correct original probes separately from gains on new ones.

## Results

[Measurements](results/relay-practice.jsonl) across 104001–104016. Every row uses copies of the same trained circuit within a world. We tested 16 combinations of one new name with a familiar partner per world and seven additional orders of the two new names. A hit must pass both convention and label changes. “Lost” counts previously correct original combinations across both categories that no longer pass. The same queries are repeated on the three copies. They do not constitute independent samples.

| Control cells | Additional teaching | One new name, original form /256 | One new name, extra event /256 | Two new names, original form /112 | Two new names, extra event /112 | Lost |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Single | Before | 200 | 0 | 83 | 0 | — |
| Single | Repeat original | 200 | 0 | 83 | 0 | 0 |
| Single | Insertion | 0 | 0 | 0 | 0 | 283 |
| Single | Insertion, shuffled | 0 | 0 | 0 | 0 | 283 |
| Paired | Before | 162 | 0 | 64 | 0 | — |
| Paired | Repeat original | 162 | 0 | 64 | 0 | 0 |
| Paired | Insertion | 136 | 126 | 58 | 54 | 55 |
| Paired | Insertion, shuffled | 136 | 0 | 58 | 0 | 55 |

**No arm passed.** Practice with the insertion destroyed all 283 previously correct original probes in the single-delay condition. With paired control cells, correct teaching helped with the insertion while shuffled teaching failed. The larger model still lost 55 of 226 earlier successes. It gained 23 previously missed original probes, so the net drop of 32 understates forgetting. The paired model with shifted credit scored zero on every transfer category, before and after practice.

Costs differed. Before the extra stream, the first copy in each world averaged 298 recruited populations and detectors for single control and about 6,210 for paired control. This experiment does not hold the cell budget constant. More cells alone did not resolve the conflict. While learning the shifted stream, across all copies the single-delay model finished 0/18,432 ordinary practice replies correctly before feedback. Paired control finished 5,626/18,432. These practice lines concern familiar names. The transfer scores above are for names absent from all practice lines.

The [evaluator](../crates/brain-lab/examples/sequence/eval/continuation/relay/forms/practice.rs) measures lost answers explicitly. The [circuit](../crates/brain-core/src/sequence/delay/relay.rs) has no special path for the extra symbol. This is a reason to study how timing is learned and preserved. A line containing an extra word can still be misread after extensive exposure.

[Back to the demonstration and reproduction commands](relay.md#try-the-experiment)
