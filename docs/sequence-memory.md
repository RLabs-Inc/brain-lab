# Can a circuit recognize a whole sequence?

## Protocol before measurement

The [previous circuit](circuit.md) often accepted a new start followed by a familiar ending. Even recognizing every individual symbol would miss an unfamiliar ordering of familiar symbols. The aim here is to learn arbitrary associations online, correct one, and withhold a response when there is insufficient evidence for **the sequence**. An exact ordered lookup table is a strong baseline. Success here would be associative memory, a prerequisite for some dialogue tasks. It would say little about learning the meaning of words.

### Mechanism

Build an event-driven CPU circuit. A sensory frame contains 20 of 180 simultaneous spikes. Each channel excites a column with one onset cell and 32 context cells. On later events, a cell must receive the current sensory spike **and** enough excitation from cells active on the preceding event. Only the strongest matching cell in a column may fire. During learning a previously unused cell can form unit synapses to that preceding population. There is no direct sensory-to-answer connection. Only the last active population drives binary connections to the output channels.

Use a fixed threshold of 14 coincident spikes out of 20 for recognizing a context and exciting each output channel. Require a complete frame to answer. A teaching signal strengthens connections to the observed output channels and clears competing output connections on active cells. No lookup by string or replay from a log. This is a deliberately structured form of supervised memory. It gives different prefixes separate cells, leaving room for interference where assemblies overlap. The finite number of cells is a hard limit.

The host supplies the encoding, sequence boundary, response time and subsequent observation. Predictions must be measured before any change to the circuit. Training can replay the current turn once after observation. No earlier turns are retained in the learner. Checks must score raw output spikes before any text decoding. State explicitly what temporary and long-term data are stored.

### Tests and comparisons

Use seeds 42–44 for development. Record initial counts before considering changes. Reserve 91001–91032 for replication. Generate synthetic frames independently of their role. Use identical stimuli, outcomes and teaching order for all methods. Do not select a threshold on replication results.

- **Pairs.** Teach ten directed edges between neighbors on a five-symbol ring. Require both directions to be correct. Test the ten unseen diagonals, five repeats, an unfamiliar first or last cue and two unfamiliar cues.
- **Recombination.** Take every permutation of four symbols. Teach the twelve even permutations and withhold the twelve odd ones. Randomize the symbol assignment. Every prompt has the same bag of words. Every adjacent pair occurs at every possible position in teaching, including every possible ending. Assign independent opaque outcomes. The learner never sees parity. A system remembering only the last two symbols can answer all taught examples and will be wrong to answer every withheld example.
- Mix both kinds of lessons in one circuit. Test one displaced sensory spike per frame and an extra or missing event. Change one ring edge, insert unrelated lessons, then probe both the old and new association and all untouched sequences. Use a second teacher with the same vocabulary and rotated outputs. Count prompts right under both teachers.
- Compare exact and tolerant ordered episode tables, a last-two-events version of the circuit trained and tested with the same restriction, frozen learning, shuffled teaching and cutting recurrent excitation after learning. Report every unsupported reply. Count abstentions as misses for taught sequences. Keep speed and storage separate from accuracy.
- **Stress the limit.** Teach many different beginnings with a common final symbol. Track rejected updates and damage to old choices. Include a near-collision where two sensory codes overlap by the match threshold. Publish failures.

The primary criterion is answering all taught permutations while declining all withheld permutations across the replication seeds. A positive claim about the learned recurrent pathway also needs performance above the frozen, shuffled and disconnected controls. A claim of an advantage over the simpler memory needs a gain under the same conditions. Equal accuracy gives no such evidence.

## First measurements

The locked CPU build on an M1 Max, seeds 42–44, got 36/36 taught permutations and gave 0/36 replies to withheld orderings. Both teachers were right on 66/66 identical prompts. The last-two-symbol control recalled 35/36 taught permutations but answered **35/36** unsupported ones. The full circuit declined every first encounter, retained all 63 untouched outcomes after corrections and recalled 66/66 mildly perturbed prompts. The tolerant episode table did equally well with far less storage. At the 14-spike boundary, a distinct but very similar first cue triggered an unsupported answer in every development run.

Every development circuit accepted 32 different beginnings with one common ending and rejected the next 32 without damaging accepted memories. This localized capacity limit also applies when other columns still have plenty of room. No threshold or model changes were made before replication.
