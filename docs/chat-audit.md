# Which parts of a chat answer depend on teaching?

`chat-eval --audit` asks the same ten free-response questions under several controlled conditions. Each seed uses fresh, temporary sessions. No personal chat file is read or changed.

```sh
cargo run --locked -p brain-lab -- chat-eval --audit
cargo run --locked -p brain-lab -- chat-eval --audit --seed 42 --seeds 3 --json
# On macOS with Metal
cargo run --locked -p brain-lab -- chat-eval --audit --spiking
```

For a larger memory test, use [chat-eval --facts](chat-evaluation.md) separately. The audit has a fixed size so the two versions of each question stay matched.

## What changes

The [audit](../crates/brain-lab/src/chat/eval/audit.rs) draws eight distinct words of equal length. It uses six as names and two as preferences. In each of two chains, a parent has a son, the son has a friend, and the friend likes something. Session A gets these six facts in shuffled order. A fresh session B gets the same statements in the same order with the two friends exchanged. The seed, questions, learned row addresses and candidate vocabulary should match across sessions.

For each parent, the audit asks for the son's friend directly by naming the son, then indirectly by naming the parent. A third question asks what that parent's son's friend likes. All six answers should change. Two additional questions check that the friends' own preferences stay the same. Two ask about the sons' untaught preferences and should receive explicit unknowns.

Every statement and question runs through `Session::turn`. Before each question, the audit clears conversational focus and prior explanations. After each question it checks the entire saved memory state and, on Metal, the fixed network's weights against their values before that set of questions.

## How to read the controls

With `--json`, each line describes one seed. `facts` contains pairs of A and B statements. Each entry in `probes` gives a question and its A and B targets. The following reply arrays use that same question order. A JSON `null` or a printed `?` means the session explicitly replied “I don't know.”

| Field | What the session has when it answers |
| --- | --- |
| `before` | An empty session before teaching. |
| `learned` | Session A after all six teaching attempts. |
| `no_middle` | Metal only, after teaching A. The network runs normally, then the projection receives zeros in place of middle-layer traces. All weights and candidate values remain available. |
| `no_rows` | Normal cues in A with just the learned weight rows removed. The answer vocabulary and candidate patterns remain available. |
| `restored` | The original trained state put back in A without reteaching. Compare with `learned` to check recovery. |
| `swapped` | The independently taught session B. |

`changed_both_correct` counts questions answered correctly in **both** sessions among the six whose targets changed. Repeating a fixed answer scores zero on this measure. `stale_after_swap` counts B replies equal to the old A target. Check `writes` for how many teaching attempts each session acknowledged.

An answer in `before`, `no_rows` or `no_middle` raises an error even if the answer is wrong. The command also rejects empty trained memory, different row addresses or vocabularies, state changes during questioning and unexpected reply types. The report lists failed controls in `failures`. Execution errors such as a state change abort immediately. A successful exit can still include ordinary recall errors. Inspect the raw replies and paired scores.

## What this can establish

If answers track the swap, disappear after row removal and return after restoration, these particular answers depend on stored associations. Losing answers when Metal traces are hidden tests dependence on that signal. The experiment leaves the [parser](chat-grammar.md), relation traversal, random coding, decoding thresholds and wording of replies programmed throughout. It cannot establish that the model learned those rules, that recurrence is necessary, or that the system understands unrestricted English. Several questions share the same two chains, so they provide correlated evidence.

## Measured outcome

In the locked debug build on an Apple M1 Max with Rust 1.100.1, seeds 42–44 produced the same counts with CPU cues and with Metal spike cues. Each backend got **18/18 changed questions right in both worlds**, with zero stale answers. All six unchanged and six missing probes behaved as expected in each world. Removing learned rows left 0/30 replies containing an answer on each backend. Hiding the middle signal on Metal also left 0/30. Every reply returned to its original value on restoration. This tests dependence on the readout and, on Metal, on a working signal. A simpler address function also passed.
