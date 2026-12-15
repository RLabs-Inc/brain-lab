# Contributing to Brain Lab

A useful experiment starts with a question that could have a disappointing answer. Describe the behavior you expect, the simplest baseline that might match it and the measurement that would change your mind.

## Build and test

Use a current stable Rust toolchain. Run these from the repository root.

```sh
cargo test --locked -p brain-lab --no-default-features
cargo run --locked -p brain-lab --no-default-features -- chat-eval --facts 1000 --seed 42
```

For the GPU workspace, use macOS with a Metal device.

```sh
cargo test --locked --workspace -- --test-threads=2
cargo run --locked -p brain-lab -- chat-eval --facts 1000 --seed 42 --spiking
```

The hosted checks exercise the CPU CLI on Linux and macOS and compile the Metal tests. Run GPU behavior tests on hardware. Keep existing checkpoints private and use a temporary directory for restart tests.

## Finding the code

| Area | Location |
| --- | --- |
| Conversation, memory and evaluation | [chat](crates/brain-lab/src/chat.rs) and [modules](crates/brain-lab/src/chat/) |
| Simulation and continuous learning | [laboratory](crates/brain-lab/src/laboratory.rs) and [continuous runner](crates/brain-lab/src/continuous.rs) |
| Shared models | [brain-core](crates/brain-core/src/) |
| GPU execution and shaders | [brain-gpu](crates/brain-gpu/) |
| Training tasks | [brain-tasks](crates/brain-tasks/) |
| Terminal displays | [brain-viz](crates/brain-viz/) |

## Submitting changes

- Include a small reproducer and regression test. Show the exact command, operating system, backend, seed and build profile for measurements.
- Compare the same question before and after a fact changes. Include untouched facts, unknown questions, abstentions and a baseline. Report individual seeds.
- State explicitly which rules are programmed and which parameters learn. When the state format or the cue mapping changes, version it and test what happens to older files.
- Share synthetic examples. Keep real conversations, checkpoints, environment files and private logs out of commits and issues.

## Reporting a learning result

Use the [learning claims guide](docs/learning-claims.md) to separate evidence from interpretation. Include the programmed assumptions, state that changed, strongest shortcut, results after removing that state, and one observation that would overturn your explanation. Keep a failing run visible when changing a threshold.

Useful small checks run without Metal.

```sh
cargo run --locked -p brain-lab --no-default-features -- chat-eval --audit --seeds 3
cargo run --locked -p brain-lab --no-default-features -- role-eval
cargo run --locked -p brain-lab --no-default-features -- circuit-eval --seeds 1
```
