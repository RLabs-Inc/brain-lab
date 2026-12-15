# Experiments and measured results

For more recent work, see the [continuous pathway controls](continuous-probe.md), [small spiking circuit](circuit.md), [word roles](role-experiment.md), and [chat audit](chat-audit.md). The [learning inventory](learning-claims.md) explains what each can demonstrate.

These are local runs on an Apple M1 Max with Rust 1.100.1 and the locked
dependencies. Run `cargo build --locked -p brain-lab` first. Commands below
use the debug build. Results are counts, with abstentions included in the
denominator. The seeds describe the runs. Floating-point GPU operations and
the standard library's hashing implementation can vary across environments.

## Can it remember who has what?

In each episode, two owners get two different values for the same object.
A randomly selected one of those owners is queried after unrelated writes.
Run the episode again with empty memory and exchange only the two values.
The owner, question and distractors stay identical. Always guessing one
value scores one out of two and never gets both right. A second probe in each
episode asks about a new owner. The two probes in a pair are correlated.

The benchmark calls the memory directly with synthetic owners and two possible
values per pair. The interactive grammar is tested separately. The benchmark
tests **one-shot recall**. There is no training across episodes.

```sh
target/debug/brain-lab binding --spiking --seed 1001
target/debug/brain-lab binding --seed 1001
```

With 16 distractors, 32 pairs per seed and fresh seeds 1001–1003, the Metal
and CPU versions each answered 192/192 known questions correctly, got 96/96
pairs right and declined 192/192 unknown questions. Permuting owners before
writing the Metal cues yielded 98/192 correct and 7/96 complete pairs.
Returning the last value scored 96/192 and 0/96 pairs.

### A longer delay

Use the first eight pairs per seed with 64 distractors. The loop runs the
same examples with one change at a time.

```sh
for control in single-traces input-traces sensory-only
do
  target/debug/brain-lab binding --spiking --seed 1001 --pairs 8 --distractors 64 --control "$control"
done
target/debug/brain-lab binding --spiking --seed 1001 --pairs 8 --distractors 64
target/debug/brain-lab binding --seed 1001 --pairs 8 --distractors 64
```

| Cues | Correct / 48 | Both right / 24 | Known abstentions | Unknowns declined / 48 |
| --- | ---: | ---: | ---: | ---: |
| Middle trace pairs | 46 | 22 | 2 | 48 |
| Middle trace pairs, sensory connections only | 46 | 22 | 2 | 48 |
| Individual middle traces | 32 | 8 | 3 | 23 |
| Input trace pairs | 39 | 15 | 4 | 30 |
| CPU signed cues | 41 | 17 | 7 | 45 |
| Shuffled owners, middle trace pairs | 24 | 1 | 2 | 48 |
| Most recent value | 24 | 0 | 0 | 0 |

The strongest result here is that pairs of active neurons supported more
accurate recall than individual neurons. They also give the readout many more
possible weights. The comparisons do not match memory budgets. Removing every
synapse except input-to-downstream connections tied the full network. These
small experiments give no evidence that recurrent connections are necessary.
The CPU comparison hashes the owner and item jointly and has 512 possible cue
indices. Its results measure a separate representation.

### What is learned

In [binding.rs](../crates/brain-lab/src/binding.rs), each answer word has a
fixed 128-component signed pattern. For a sparse cue `x`, predicted pattern
`y = Wᵀx` and target `t`, each active row updates by
`W[i] += x[i] (t − y) / ‖x‖²`. The decoder compares the output to the
available answer patterns. It abstains on a weak or ambiguous match or when
less than 90% of cue energy reaches previously trained rows. These thresholds
are heuristics. As the memory fills, new cues can hit familiar rows.

The [fixed network](../crates/brain-lab/src/reservoir.rs) has 180 inputs,
540 middle neurons, 180 outputs and 600 connections per neuron. A name and
an object each activate ten inputs in disjoint halves. The answer is never
injected. The default readout uses the products of pairs of middle traces,
including squares. Only active rows allocate weights. No owner-to-value
dictionary is consulted. The session retains answer vocabulary and weights.

To check the causal path, disconnect the sensory projection. The write should
report no activity and the question should return `I don't know.`

```sh
target/debug/brain-lab binding --spiking --input-weight 0 \
  --text "Mira has a red key. Which key does Mira have?"
```

## Do earlier characters affect the answer?

```sh
target/debug/brain-lab context
target/debug/brain-lab context --input-weight 0 --seeds 1
```

The [context experiment](../crates/brain-lab/src/context.rs) presents two
prefix characters, two cues and a shared final `a`. Predict `b` after `xxa`
or `yya` and `c` after `xya` or `yxa`. Neither cue alone predicts the target.
Two of twenty active input neurons per character are replaced with random
alternatives. A pair changes just the first cue. Each example starts at rest.

A supervised CPU readout learns one mean trace vector per class from 32
examples. The 32 test examples use eight held-out two-character prefixes.
The four cue combinations appear in both splits. Only the readout learns.
At 20 ticks per character, across seeds 42–44, the totals were

| Readout | Correct / 96 | Both right / 48 |
| --- | ---: | ---: |
| Middle traces | 84 | 36 |
| Input traces | 52 | 4 |
| Shuffled training labels | 48 | 2 |
| Sensory connections only | 85 | 37 |
| Constant answer | 48 | 0 |

With input weight zero, the middle readout abstained on 32/32 trials.
Neuron dynamics and the fixed sensory projection alone appear sufficient
for this task. Learning a general language rule remains an open question.

## Recheck continuous text prediction

```sh
target/debug/brain-lab --continuous --text cat --middle 10000 --cpn 1000 \
  --max-ticks 3000 --seed 42 --log-file target/cat.jsonl
target/debug/brain-lab --continuous --text micro --middle 600 --cpn 600 \
  --input-weight 0.9 --injection-interval 20 --max-ticks 2000 --seed 42 \
  --observe-interval 400 --log-file target/micro.jsonl
```

| Run | Input / middle / output spikes | Correct | Abstentions | Majority accuracy |
| --- | --- | ---: | ---: | ---: |
| Original cat settings | 12,000 / 0 / 0 | 0/60 | 60 | 26.7% |
| Stronger sensory projection on micro | 2,000 / 3,288 / 599 | 15/100 | 1 | 25.0% |

These runs differ in several settings. They check activity and scoring.
Neither beats the majority baseline. The continuous mode retains its
historical initial weight of 0.05 unless `--input-weight` is supplied.

Schema v2 logs count one prediction per completed character. Display and
reward intervals cannot add predictions. Silence and ties abstain. The
rolling comparison uses the same last 100 targets for model and majority,
and requires a full window to flag an improvement. Logs can include the
source text. Historical logs could award a correct guess to silent output.
The older epoch evaluation also reuses training text, so keep its results
separate from held-out tests.

The [sparse regression](../crates/brain-gpu/tests/sparse_a.rs) compares
every compacted index against a CPU reference through 14 million slots.
[Growth tests](../crates/brain-gpu/tests/continuous_slots.rs) cover new
connections beyond the initial range and vacant neuron slots.

## Next experiment

Hold the readout budget fixed and test new owner–object combinations with
several objects per owner, corrections and variable delays. Compare the
frozen projection against recurrent plasticity using the same held-out
episodes. Require a gain in complete swapped pairs without an increase in
false answers for unfamiliar cues before scaling up.
