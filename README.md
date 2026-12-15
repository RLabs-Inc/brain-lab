![Brain Lab · Conversational memory that learns one turn at a time](docs/assets/brain-lab.svg)

<p align="center">
  <a href="#try-it"><strong>Try it</strong></a> &nbsp; · &nbsp;
  <a href="docs/chat-grammar.md">What to say</a> &nbsp; · &nbsp;
  <a href="docs/architecture.md">How it works</a> &nbsp; · &nbsp;
  <a href="docs/results/README.md">Results</a> &nbsp; · &nbsp;
  <a href="https://github.com/RLabs-Inc/brain-lab/actions/workflows/check.yml">Builds</a>
</p>

**Can a small network learn from a conversation while it's happening?** Brain Lab is an experiment in teaching a machine facts one at a time. Change one fact and watch the answer to a question three links away change with it. Ask **why** to see the path.

Everything runs locally. No model downloads, API keys or training jobs. A hand-written English grammar interprets each turn. A sparse associative memory learns the connections. The experiment covers a small slice of conversation, with one current answer per subject and relation.

## Try it

Install a current stable Rust toolchain on Linux or macOS. On macOS, install the Xcode command line tools for the linker. From a terminal run

```sh
git clone https://github.com/RLabs-Inc/brain-lab.git
cd brain-lab
cargo run --locked -p brain-lab -- chat
```

Try changing who Dante's friend is. The two questions are identical.

```text
> Dante is Ada's son.
Got it.
> Sol is Dante's friend.
Got it.
> Sol likes jazz.
Got it.
> Mira likes samba.
Got it.
> What does Ada's son's friend like?
jazz
> Why?
ada's son is dante → dante's friend is sol → sol likes jazz.
> Mira is Dante's friend.
Got it.
> What does Ada's son's friend like?
samba
> Why?
ada's son is dante → dante's friend is mira → mira likes samba.
```

Press Ctrl-D to leave. Replay the [example](examples/relationships.txt) with `target/debug/brain-lab chat < examples/relationships.txt`. Piped and scripted turns print only replies.

### Remember across sessions

```sh
target/debug/brain-lab chat --memory demo.brain --text "Mira has a red key. Sol has a blue key."
target/debug/brain-lab chat --memory demo.brain --text "Which key does Mira have? What about Sol?"
```

The second process answers `red` and `blue`. The memory saves after each successful write. Conversational focus resets on exit. Without `--memory`, the session is temporary. Checkpoints contain unencrypted learned information. Keep them private and read the [storage guide](docs/checkpoints.md) before sharing any files.

### Try the spiking network

On a Mac with Metal, run the same dialogue through a 900-neuron spiking network. Only activity in its middle layer supplies the cues for memory. The network stays fixed and the readout learns during the conversation.

```sh
target/debug/brain-lab chat --spiking --memory spikes.brain
```

A checkpoint remembers its backend and seed. Use separate files to compare the two modes. The [grammar guide](docs/chat-grammar.md) covers questions, pronouns, corrections, categories and missing information.

## What worked?

We taught **1,000 facts per session** in three shuffled runs. Then we changed 234 facts per session, repeated the questions, saved the memory and reopened it. Both backends used the same questions and memory capacity.

| Test across three runs | CPU cues | Metal spike cues |
| --- | ---: | ---: |
| Direct recall after teaching | 3,000 / 3,000 | 2,922 / 3,000 |
| Corrected facts recalled | 702 / 702 | 702 / 702 |
| Untouched facts retained | 2,298 / 2,298 | 2,218 / 2,298 |
| Three-link questions right before **and** after a change | 249 / 249 | 233 / 249 |
| Missing facts correctly declined after updates | 498 / 498 | 498 / 498 |
| Replies identical after reload | 4,494 / 4,494 | 4,494 / 4,494 |

**The CPU comparison wins on this task.** The spiking version sometimes abstained on known facts. The questions use a controlled grammar and synthetic names. Reload agreement includes identical mistakes. These results measure retrieval and composition within that grammar. They leave open whether recurrence helps or a system can learn the grammar itself.

[Read the measurements](docs/results/README.md) · [Inspect the evaluation](docs/chat-evaluation.md) · [Explore earlier experiments](docs/experiments.md)

## Run the lab

| Command after building | Experiment | Platform |
| --- | --- | --- |
| `target/debug/brain-lab chat-eval --seeds 3` | Online learning, corrections and restart | Linux and macOS |
| `target/debug/brain-lab chat-eval --seeds 3 --spiking` | Same workload through Metal | macOS |
| `target/debug/brain-lab binding --spiking` | Paired recall with exchanged answers | macOS |
| `target/debug/brain-lab context` | Earlier character cues with held-out prefixes | macOS |
| `target/debug/brain-lab --help` | Available commands and configuration | Both |

```sh
# CPU build and tests on Linux or macOS
cargo test --locked -p brain-lab --no-default-features

# Full simulator suite on a Mac with a Metal device
cargo test --workspace --locked -- --test-threads=2
```

## Where the research goes next

Can a learned language interface handle a new phrasing after one demonstration? Can recurrent plasticity improve recall when the inputs are noisy? We welcome small, reproducible experiments that keep both successes and failures visible.

[Architecture](docs/architecture.md) · [Contributing](CONTRIBUTING.md) · [MIT license](LICENSE)
