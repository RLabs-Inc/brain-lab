# Brain Lab research practice

Read [what learns](docs/learning-claims.md) before changing a model or interpreting a benchmark.

- Keep generators, teachers and expected results separate from inference. Never insert a phrase, answer, vocabulary exception or hidden fallback to pass a demonstration.
- Document every programmed cue, decision rule and host-side memory. State exactly which variables change from experience.
- Pair new learning claims with a simpler baseline, a changed teacher, a disabled mechanism and an unfamiliar-input control. Preserve failures. Report predictions made before feedback separately from training replay.
- Keep public examples synthetic. Do not publish private conversations, checkpoints, local archives or raw experiment logs.
