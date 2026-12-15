# Evaluating a growing chat memory

`chat-eval` starts one empty session per seed. It sends statements and questions through the same parser and answer path as `chat`, then saves and reloads a temporary checkpoint. It never opens your chat file. The [workload generator](../crates/brain-lab/src/chat/eval.rs) keeps the answer key outside the session.

```sh
cargo build --locked -p brain-lab
target/debug/brain-lab chat-eval --facts 12
target/debug/brain-lab chat-eval --facts 1000 --seed 42 --seeds 3
target/debug/brain-lab chat-eval --facts 1000 --seed 42 --seeds 3 --spiking
target/debug/brain-lab chat-eval --facts 1000 --seed 42 --seeds 3 --json > target/chat-eval.jsonl
```

The defaults are 1,000 initial facts, seed 42, one session and CPU cues. The minimum of 12 facts leaves room for two distinct paths and unrelated preferences. `--spiking` selects Metal. To compare the two backends, use the same build, seed range and fact count. Each seed controls the shuffled dialogue and the model. The script is repeatable with the locked dependencies. Timing and GPU output can vary across environments.

## What the session sees

1. Teach all initial facts in shuffled order. Each relationship or preference consumes one fact. Names such as `p123` and values such as `v17` are shuffled separately. Some people like one of a few common values and others have unique preferences.
2. Ask about every fact, two kinds of missing information, and previously untaught combinations of relationships. End with adjacent pairs such as “What does p17 like?” and “What about p52?” The second question changes both the person and the correct answer.
3. Change about one fifth of the independent preferences. Rotate the friends among the sons so every son gets a different friend whose preference was already taught. Shuffle these updates together. Ask the same questions again in the same order, including every untouched fact.
4. Save once, drop the session and file lock, then reopen and restore in the same process. Repeat the final “What about…” question without a lead-in. Expect a request for clarification because conversational focus is temporary. Replay all the questions and compare each reply to both the current answer key and the reply before saving.

For example, three statements can support two new questions.

```text
Dante is Rodrigo's son.
Ivy is Dante's friend.
Ivy likes jazz.

Who is Rodrigo's son's friend?
What does Rodrigo's son's friend like?
```

The correct answers are `ivy` and `jazz`. If Lea already likes samba and becomes Dante's friend, the same questions should now yield `lea` and `samba`. Neither complete path is taught. The [grammar](chat-grammar.md) supplies the traversal rules, so this measures retrieval and composition within a controlled language. It provides no test of learning the English grammar itself.

### Counting the trials

For `N` initial facts the generator builds `C = max(2, floor(N / 12))` disjoint chains. Each chain uses three facts. The other `F = N − 3C` facts are independent preferences. Each question pass has `N + 6C` turns. With 1,000 initial facts the planned counts are as follows.

| Part of each question pass | Trials |
| --- | ---: |
| Direct recall of initial facts | 1,000 |
| Two-hop identity and three-hop preference | 83 each |
| Unseen name and familiar person with no preference | 83 each |
| Explicit lead-in and follow-up | 83 each |
| Total per pass | 1,498 |

There are 151 preference updates and 83 link updates at this size, leaving 766 untouched facts. Writes are counted separately from questions. Only `Reply::Learned` acknowledges a write. A failed write stays in the question denominator.

## Reading the output

`--json` emits one object per seed. The tables are `before`, `after` and `reloaded`. The initial direct rows split repeated preferences, unique preferences and links. Later rows split changed likes, changed links and untouched facts.

| Field | Interpretation |
| --- | --- |
| `hits` / `total` | Exact replies over all trials. An unknown on a known question is a miss. Only an explicit unknown passes a missing-information control. |
| `unknown_replies` | All explicit unknowns in that row, including correct declines. Clarification requests count as misses on scored questions. |
| `stale_answers` | Replies that still give the original answer after the target changed. |
| `best_constant` | Hits from always returning the most frequent target **within that row**, chosen in hindsight. On missing-information rows this always declines and scores every trial. |
| `both_correct` | For questions whose answers changed, how often both the original and revised answers were correct. A fixed reply to each question scores zero. |
| `reload_parity` | Exact agreement across the reload, including identical mistakes. Check `reloaded` for accuracy. |
| `focus_cleared` | Whether the isolated follow-up after reopening prompted clarification. |

The same facts support several questions and the passes reuse the same script. These trials are correlated. Compare individual seed reports and inspect both known-answer and unknown-control rows.

### Timing boundaries

`write_latency` includes initial writes and corrections. `question_latency` pools all three scored passes, including the lead-ins. Each measurement wraps one synchronous `Session::turn` call, from parsing through construction of the reply. The report gives the sample count, nearest-rank median and 95th percentile, and maximum in microseconds. It excludes dialogue generation, initial model construction, the isolated focus check, scoring, printing and persistence.

`save_ms` and `load_ms` each include opening and locking the temporary path and the corresponding session operation. Restoration includes rebuilding the backend. `checkpoint_bytes` measures the saved file. Interactive `chat --memory` saves after each learned fact, so its end-to-end write time also includes checkpoint work.
