# Does the name survive a different sentence shape?

## Plan before measurement

The [co-introduction experiment](relay-credit.md) changed the words and order while keeping every prompt four events long. Here the new names must also move in time.

Use 42–44 for development then 103001–103016. Keep the same randomized alphabets, two teachers, two label assignments, one pass of 288 background lines and full free generation. Randomly assign the four cues to the following four familiar shapes in each world. A and B are entities, C is a cue, Q ends the prompt and F is the same extra, opaque filler symbol throughout a world. All are ordinary spike events. The evaluator supplies these structures. No shape identifier enters learning.

| Form | First name distance from reply | Second name distance from reply |
| --- | ---: | ---: |
| A C B Q | 4 | 2 |
| C A B F Q | 4 | 3 |
| A F C B F Q | 6 | 3 |
| A F B F C F Q | 7 | 5 |

Give one joint introduction of two new names in each shape, with a fresh copy per introduction. Test each name in each role with a familiar partner absent from the introduction, under every cue. Count other-cue trials separately according to whether the distance of the new name from the reply changed. Also count the subset where **both its absolute position and its distance from the reply** changed. Test each new pair order other than the taught prompt. Require the correct full reply under both teachers and both assignments. Measure old combinations separately before introduction.

Stress the assumption of a familiar form. Add an unfamiliar symbol before the supported probe or immediately before Q. Treat both as requests for the same reply. They each add one event, but the internal insertion changes every earlier delay. No feedback follows any probe. Include uniform credit, shifted credit, earlier paired delays, shuffled feedback and explicit counts. Require at least 90% of the both-changed subset and 90% of new pair orders for cross-form transfer, at least 20 percentage points above uniform and shifted credit and shuffled feedback. Extra-event robustness is a separate claim requiring 90% on each perturbation. Keep all results even if these criteria fail.

## Development

On seeds 42–44, timing credit scored 88/96 when both position and delay changed. Only 73/84 new pair orders succeeded, below the intended 90% mark. An extra leading event gave 177/192 while inserting the same event before Q gave zero. The whole-symbol model matched the circuit. Keep the protocol and model fixed. The preregistered scores count an answer only if all four counterfactual generations succeed, including stop. There are 32 prompts in the both-changed subset and 28 new pair orders per world.
