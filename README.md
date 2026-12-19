![Brain Lab · Conversational memory that learns one turn at a time](docs/assets/brain-lab.svg)

<p align="center">
  <a href="#try-it"><strong>Try it</strong></a> &nbsp; · &nbsp;
  <a href="docs/chat-grammar.md">What to say</a> &nbsp; · &nbsp;
  <a href="docs/architecture.md">How it works</a> &nbsp; · &nbsp;
  <a href="docs/learning-claims.md">What learns?</a> &nbsp; · &nbsp;
  <a href="docs/results/README.md">Results</a> &nbsp; · &nbsp;
  <a href="https://github.com/RLabs-Inc/brain-lab/actions/workflows/check.yml">Builds</a>
</p>

**Can a small network learn from a conversation while it's happening?** Brain Lab is an experiment in teaching a machine facts one at a time. Change one fact and watch the answer to a question three links away change with it. Ask **why** to see the path.

Everything runs locally. No model downloads, API keys or training jobs. A hand-written English grammar interprets each turn. A sparse associative memory learns the connections. The experiment covers a small slice of conversation, with one current answer per subject and relation.

**[What is learned and what is programmed?](docs/learning-claims.md)** The CPU version learns without a spiking simulator. The Metal version uses real spikes to address the same kind of memory. Neither learns English from the conversation. We are testing how to replace pieces of that interface with learned behavior.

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

### Watch a reply form one burst at a time

In the [autonomous CPU experiment](docs/return-path.md), a short lesson teaches two word orders. After the prompt, the host waits 36 ticks and displays every burst. Try disconnecting the returning spikes. The first word still fires, and the names disappear.

```sh
git switch research/sequence-memory
cargo run --quiet --locked --no-default-features -p brain-lab --example sequence -- wave --quiet < examples/wave.txt
target/debug/examples/sequence wave --quiet --path no-return < examples/wave.txt
```

The task is synthetic. A [simpler first test](docs/propagation.md) worked through delayed signals from the prompt alone. The two-cue version needs feedback in this circuit, and a whole-symbol model matches its final accuracy. A pause can still break every reply. This experiment runs separately from chat.

### Let spikes schedule the next computation

The [frozen graph experiment](docs/frontier.md) runs the entire prompt and continuation on CPU or in a single Metal dispatch. The same teacher trains both on CPU. Try the two commands on a Mac with Metal.

```sh
cargo run --quiet --locked -p brain-lab --example sequence -- wave --quiet --backend metal < examples/wave.txt
target/debug/examples/sequence frontier --seed 108001 --bench
```

For Linux or CPU-only use `--no-default-features` and `--backend packet`. On our M1 Max, a single warm query was faster on CPU. A 240-query batch took about the same time on both engines. The study also measures the cost of extra idle connections and of rebuilding a graph after teaching.

### Teach the circuit directly on Metal

In the [live experiment](docs/live.md) the host identifies coincident events. Metal updates the signed synapses and generates a reply from those weights. Reverse the teacher once and both names disappear from every held-out answer. Repeat the reversal and the names return in the new order. A whole-symbol counting model learned faster and matched the final score.

```sh
cargo run --release --locked -q -p brain-lab --example sequence -- wave --quiet --backend metal-live < examples/wave.txt
target/release/examples/sequence live-check --seed 109001
target/release/examples/sequence dispatch --seed 110001
```

For CPU only, build with `--no-default-features`, use `--backend live` and skip `dispatch`. On a Mac, [check the device](scripts/check-metal.sh) or read the [GPU timing and overload study](docs/dispatch.md). On our M1 Max the CPU finished one teach-and-query cycle faster. With 240 independent queries after a lesson, the best Metal schedule beat one CPU thread. Both comparisons use the same synthetic circuit.

### Where the GPU spends its time

A [hardware study on the M1 Max](docs/metal-hardware.md) measured the teaching and inference passes separately. One GPU update took 9 µs and generating the next reply took 208 µs. On a separate frozen circuit, keeping recent spike history in 32 parallel lanes reduced the GPU response time from 509 to 346 µs. A CPU thread took 3 µs. Eight CPU workers also beat the best GPU batch time. The new representation currently fits 32 distinct source patterns.

The [follow-up experiment](docs/metal-grouping.md) distributes only the active connections across lanes. On a constructed circuit with 16 short lists, pooling cut GPU time from 4.92 to 1.08 ms for 512 free ticks. We then gave the CPU the same compact graph. Metal retained a small lead on 240 independent streams of sustained activity. On 240 short prompts from the learned circuit, eight CPU workers finished in 100 µs against 297 µs for packed Metal.

```sh
target/release/examples/sequence dispatch --stages --seed 111001
target/release/examples/sequence hardware --seed 111001
target/release/examples/sequence hardware --matched --seed 115001
```

These commands require Metal. On Apple silicon with the macOS 26 SDK and runtime, [compare the original and Metal 4 command APIs](scripts/check-metal4.sh) using the same shader, buffers and learned connections.

### One learner, four GPU schedules

In the [recurrent column experiment](docs/metal-columns.md), every byte makes 32 columns choose among eight candidate cells. Giving each candidate its own GPU lane cut the time for 64 ordered lessons from 5.06 to 2.50 ms on the M1 Max at 268 million cells. One CPU thread took 2.28 ms. For 256 independent reads, 64 threads per request finished in 1.40 ms against 1.54 ms for eight CPU workers.

[What happens when an answer changes?](docs/column-corrections.md) At one million cells the plastic circuit learned every replacement but lost most untouched neighbors. Repeating the old answers caused almost the same loss. At 16.8 million cells it kept the neighbors and needed three corrections to learn every replacement. A direct table handled the exact requests in one. Try the small CPU comparison locally.

```sh
scripts/check-columns.sh
cargo run --locked --release -p brain-lab --no-default-features --example columns -- --corrections --cells 1048576 --seed 118001
```

### Try to fool it

The [chat audit](docs/chat-audit.md) teaches two different worlds with the same vocabulary. Watch the answers change, then see what happens when the experiment removes just the weights. On Metal it also hides the middle-layer signal.

```sh
target/debug/brain-lab chat-eval --audit --seeds 1
```

Want to invent a language? In a separate [word role experiment](docs/role-experiment.md), type two labels after `=>` to teach which words play which roles. Leave off the labels to get a prediction.

```sh
target/debug/brain-lab roles < examples/roles.txt
```

```text
> ka Mira Sol tu => Mira Sol
before lesson  ?
> ka Ivo Lia tu
Ivo [2] → Lia [3]
> Ivo tu ka Lia
Lia [4] → Ivo [1]
```

Run `target/debug/brain-lab roles` to teach your own examples. This readout learns from labeled positions and a short window of neighboring words. On ten fresh runs direct word identities got 640/640 paired probes right, compared with 579/640 for middle spike traces.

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

## Inside the simulator

The [simulator review](docs/simulator-review.md) traces how a spike reaches a decision, how rewards affect connections and what we plan to keep.

What happens if we disconnect the shortest path? In [a controlled Metal experiment](docs/continuous-probe.md), removing direct sensory-to-output synapses silenced all 300 output windows even as the middle neurons kept firing. Restoring activity through a stronger relay still left the system below a constant guess.

We built a [small CPU spiking circuit](docs/circuit.md) with no such shortcut. Can it learn which of two signals arrived first? It receives a reward after each exploratory action. A fresh circuit gets the learned connections for testing. The challenge is telling a reliable choice from an unsupported guess when only the ending is familiar.

```sh
target/debug/brain-lab circuit-eval --seeds 1
```

The three columns show different ways of deciding when to respond. Read the **unsupported replies** rows alongside accuracy. This prototype runs independently of chat.

## Run the lab

| Command after building | Experiment | Platform |
| --- | --- | --- |
| `target/debug/brain-lab chat-eval --seeds 3` | Online learning, corrections and restart | Linux and macOS |
| `target/debug/brain-lab chat-eval --seeds 3 --spiking` | Same workload through Metal | macOS |
| `target/debug/brain-lab chat-eval --audit` | Changed facts, removed weights and recovery | Linux and macOS |
| `target/debug/brain-lab roles` | Teach two word roles from the keyboard | Linux and macOS |
| `target/debug/brain-lab role-eval` | Transfer to new names and marker combinations | Linux and macOS |
| `target/debug/brain-lab circuit-eval` | Order, reward and unfamiliar inputs | Linux and macOS |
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
