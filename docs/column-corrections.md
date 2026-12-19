# When does a correction take effect?

## Follow-up protocol

The [hardware check](metal-columns.md) exposed a surprise. After two lessons from each teacher, the plastic circuit at 268,435,456 cells returned just 97 of the 2,050 changed targets. The same circuit at 1,048,576 cells returned 2,047. This follow-up was designed **after** seeing those results. The original timing and verification workloads stand.

One possible cause is the programmed motor contact. If the same cell stores a byte twice, its strength reaches two. Two contrary observations take it to zero. The next observation can recruit the new byte. More stable paths could therefore delay a correction. Measure this directly without changing any update, threshold or routing rule.

- Develop on 42. Use fresh seeds 118001–118003, all four populations and both wiring rules. Generate 1,025 new pairs of byte strings per seed. Teach A twice in shuffled order. Then teach B to just the first member of each pair for four rounds. The other member gets no further teaching. The two differ only at the first byte. Both are equally likely to receive any output. No pair metadata enters the model.
- At zero through four correction rounds, measure frozen recall separately for the changed and untouched halves, including old answers and silence. Check unfamiliar first bytes. Count correct predictions on the correction stream before each target arrives, separately from replay.
- At each changed probe, compare its final firing IDs with the same probe after A. Count how many of the original endpoints held A at strength two and subsequently follow the predicted sequence of states. Require the same endpoint and expected motor state at every checkpoint so far. Distinguish route loss from a changed contact at a retained endpoint.
- Include an exact-key table that replaces an answer on the first observation. It can use the entire request as a key. Keep its entries and the checkpoint history inside the evaluator. Fixed wiring disables incoming adaptation in the circuit. Check the 256-thread GPU path against CPU predictions, spikes and all cell words. A higher score on the third round alone cannot establish why a correction succeeded.
