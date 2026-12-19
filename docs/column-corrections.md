# When does a correction take effect?

**At 268,435,456 cells, the third correction worked on every pair. The first two usually weakened and then erased the old answer.** That delay follows a rule we programmed. The model chose which cells fired and their contacts changed through experience. It did not discover a three-step correction strategy.

At 1,048,576 cells the plastic version corrected faster, then lost most of the answers we had left alone. A direct lookup table handled the exact sequences after one correction and kept all the other answers. This particular task gives us a reason to study interference and no reason to prefer the circuit over a table for exact recall.

[Per-seed counts](results/column-corrections.jsonl) · [Evaluator](../crates/brain-lab/examples/columns/corrections.rs) · [Contact rule](../crates/brain-core/src/columns.rs) · [Hardware study](metal-columns.md)

## Follow-up protocol

The [hardware check](metal-columns.md) exposed a surprise. After two lessons from each teacher, the plastic circuit at 268,435,456 cells returned just 97 of the 2,050 changed targets. The same circuit at 1,048,576 cells returned 2,047. This follow-up was designed **after** seeing those results. The original timing and verification workloads stand.

One possible cause is the programmed motor contact. If the same cell stores a byte twice, its strength reaches two. Two contrary observations take it to zero. The next observation can recruit the new byte. More stable paths could therefore delay a correction. Measure this directly without changing any update, threshold or routing rule.

- Develop on 42. Use fresh seeds 118001–118003, all four populations and both wiring rules. Generate 1,025 new pairs of byte strings per seed. Teach A twice in shuffled order. Then teach B to just the first member of each pair for four rounds. The other member gets no further teaching. The two differ only at the first byte. Both are equally likely to receive any output. No pair metadata enters the model.
- At zero through four correction rounds, measure frozen recall separately for the changed and untouched halves, including old answers and silence. Check unfamiliar first bytes. Count correct predictions on the correction stream before each target arrives, separately from replay.
- At each changed probe, compare its final firing IDs with the same probe after A. Count how many of the original endpoints held A at strength two and subsequently follow the predicted sequence of states. Require the same endpoint and expected motor state at every checkpoint so far. Distinguish route loss from a changed contact at a retained endpoint.
- Include an exact-key table that replaces an answer on the first observation. It can use the entire request as a key. Keep its entries and the checkpoint history inside the evaluator. Fixed wiring disables incoming adaptation in the circuit. Check the 256-thread GPU path against CPU predictions, spikes and all cell words. A higher score on the third round alone cannot establish why a correction succeeded.

## What a user would see on an exact repeat

Three fresh seeds, 3,075 pairs in total **per condition**. Each row below uses the same stimuli and labels. Every count is out of 3,075. The four numbered columns count changed members that give B's answer on a frozen read after the indicated round. “Both” requires B on that member and A on its untouched neighbor in the same pair. “Retained” counts only untouched neighbors originally correct after A that remain correct after round four.

| Cells | Incoming contact | 1 | 2 | 3 | 4 | Both at 4 | Retained / originally correct |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | plastic | 17 | 14 | 11 | 12 | 0 | 0 / 8 |
| 4,096 | fixed | 814 | 31 | 825 | 38 | 0 | 0 / 1 |
| 1,048,576 | plastic | 2,790 | 3,075 | 3,075 | 3,075 | 658 | 658 / 3,066 |
| 1,048,576 | fixed | 0 | 874 | 3,075 | 3,075 | 3,075 | 3,075 / 3,075 |
| 16,777,216 | plastic | 2 | 1,560 | 3,075 | 3,075 | 3,075 | 3,075 / 3,075 |
| 16,777,216 | fixed | 0 | 9 | 3,075 | 3,075 | 3,075 | 3,075 / 3,075 |
| 268,435,456 | plastic | 0 | 127 | 3,075 | 3,075 | 3,075 | 3,075 / 3,075 |
| 268,435,456 | fixed | 0 | 1 | 3,075 | 3,075 | 3,075 | 3,075 / 3,075 |
| Exact-key table | — | 3,075 | 3,075 | 3,075 | 3,075 | 3,075 | 3,075 / 3,075 |

The tiny network barely acquired the original answers. Its alternating fixed scores give a misleading impression of progress if we check only one round. At 1,048,576 cells, plastic wiring lost 2,408 of 3,066 initially correct neighbors. Per seed the retained counts were 214/1,022, 223/1,021 and 221/1,023. The same-size fixed control kept all of them. With plastic wiring the number of pairs correct on both members actually **fell** from 2,611 after one correction to 1,920, 1,035 and 658.

The unfamiliar probe replaces the first byte with one never taught in that context. There are 6,150 such probes after each round. At round four the plastic circuit gave an unsupported answer on 2,559, 191, 0 and 0 probes in order of increasing size. The fixed circuit answered 6, 57, 0 and 0. The exact table always abstained. The lack of a matching key makes this an easy test for that baseline.

## What the circuit predicted before seeing feedback

These scores come from the online teaching stream. Each prediction is taken before the current row's output target is applied. Its input contacts can already have changed during that request. Other rows in the same round may already have taught the circuit. A rounds have 6,150 rows each and B rounds have 3,075. No replay scores appear here.

| Cells | Wiring | A1 | A2 | B1 | B2 | B3 | B4 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | plastic | 9 | 9 | 6 | 2 | 4 | 6 |
| 4,096 | fixed | 5 | 75 | 1 | 178 | 21 | 164 |
| 1,048,576 | plastic | 0 | 4,183 | 0 | 2,534 | 3,069 | 3,075 |
| 1,048,576 | fixed | 0 | 6,150 | 0 | 0 | 869 | 3,075 |
| 16,777,216 | plastic | 0 | 6,150 | 0 | 2 | 1,553 | 3,075 |
| 16,777,216 | fixed | 0 | 6,150 | 0 | 0 | 9 | 3,075 |
| 268,435,456 | plastic | 0 | 6,150 | 0 | 0 | 127 | 3,075 |
| 268,435,456 | fixed | 0 | 6,150 | 0 | 0 | 1 | 3,075 |
| Exact-key table | — | 0 | 6,150 | 0 | 3,075 | 3,075 | 3,075 |

The largest plastic circuit got **127** right while receiving the third correction and **3,075** on a frozen replay immediately afterward. Reporting only replay as online performance would hide most of the delay.

## Following the contacts

For each changed probe, record the 32 final column IDs at the end of A. An endpoint is one final active cell for one probe and one column. The same physical cell can appear in many probes. Across the three seeds there are 98,400 possible observations per round, including quiet positions.

At 268,435,456 cells with plastic wiring, 97,805 observations started on an active cell with the old byte at strength two. The last column below counts only members of that initial set that kept the same cell **and** matched every expected motor state so far.

| B rounds | Old answers | New answers | Silent | Expected state | Endpoints still following |
| ---: | ---: | ---: | ---: | --- | ---: |
| 0 | 3,075 | 0 | 0 | A at strength 2 | 97,805 |
| 1 | 3,075 | 0 | 0 | A at strength 1 | 97,718 |
| 2 | 0 | 127 | 2,948 | empty | 97,657 |
| 3 | 0 | 3,075 | 0 | B at strength 1 | 97,634 |
| 4 | 0 | 3,075 | 0 | B at strength 2 | 97,625 |

For the 180 departures, the endpoint changed or went quiet first. None first departed by a different motor state on a retained endpoint. In the fixed control 98,322 eligible endpoints followed all four steps. A stable endpoint with two matching observations therefore explains much of the delay. A single answer can still win with as few as two votes, including from cells outside the tracked set.

At 1,048,576 cells with plastic wiring only 9,666 endpoint observations started in the required state. Of those, 5,702 first lost the endpoint and 229 first showed a different motor state. Only 3,735 followed the whole sequence. This measures endpoints of changed requests. It does not identify the exact synapses responsible for forgetting each untouched neighbor. We tested whether the losses still occur without a teacher change.

## Was a new answer necessary to disrupt the neighbor?

After seeing the correction results, we ran a [paired CPU control](../crates/brain-lab/tests/column_retention.rs) at 1,048,576 cells. These are the **same three seeds**, so this is a diagnostic on the observed failures. Both copies saw exactly the same stream and order. One continued teaching A to the selected member. The other taught B. Both probed all original pairs and unfamiliar variants after each round. The evaluator retained a Boolean for each originally correct untouched member and counted which copies could still retrieve it.

| Extra rounds | Neither retained | Only changing to B retained | Only repeating A retained | Both retained |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 | 3,066 |
| 1 | 193 | 3 | 0 | 2,870 |
| 2 | 1,138 | 5 | 9 | 1,914 |
| 3 | 2,021 | 12 | 10 | 1,023 |
| 4 | 2,400 | 9 | 8 | 649 |

Repeating A retained **657** of the initially correct untouched neighbors. Switching to B retained **658**. Both lost the same 2,400 associations. With fixed incoming contacts, both kept 3,075 of 3,075 throughout. The CPU test checks every hidden spike across the two copies, plus every incoming source, strength and diagnostic flag at each checkpoint. They were identical between teachers for a given wiring, as expected because motor labels do not feed back into hidden competition here.

**Repeating a subset was enough to disrupt the others.** The failure persists even when there is no new answer to store. The incoming contact rule changes which paths repeated activity takes. This control cannot yet tell whether each loss came from a different endpoint, a shared motor overwritten along the way, or both. A useful future intervention would freeze only incoming contacts *after* initial acquisition and compare continued practice from the same learned state.

Run the paired test to print all six sets of per-seed counts. Each array uses the column order in the table.

```sh
cargo test --locked -p brain-lab --no-default-features --test column_retention -- --nocapture
```

## Checks and limits

The 256-thread Metal kernel matched CPU on 688,800 predictions and 264,499,200 column decisions across these 24 runs. We compared every cell word at five checkpoints per run. To generate the comparison, the host retains the synthetic lessons, presentation order, targets, frozen readouts, initial endpoint IDs, eligibility masks and per-item retention flags. A separate ordered map stores full 12-byte keys and the last observed byte. The map predicts before inserting and abstains on missing keys. It is never consulted by a neuron or uploaded to Metal. The monitor's expected strength sequence has no effect on inference.

The programmed [circuit and thresholds](metal-columns.md#what-changes-from-experience) were frozen before this follow-up. The table has a different storage model and no matched memory budget. The examples are synthetic random associations with known boundaries, and success requires retrieving one byte. There is no evidence here of language understanding, a learned correction policy or faster learning than a table.

Run a small CPU example, or reproduce the published configurations with the full check. On a compatible Mac append `--metal` to the last command for device verification. The full GPU check includes the four-schedule test and needs over 10 GiB free.

```sh
cargo run --locked --release -p brain-lab --no-default-features --example columns -- --corrections --cells 1048576 --seed 118001
scripts/check-columns.sh --full
```
