# Can one lesson change a resident circuit without rebuilding it?

**Yes.** In the live Metal backend, one lesson changes signed synapses on the GPU and the next query reads their projections directly. The CPU still decides which observations reach which synapses. The [scheduling study](dispatch.md) examines how much time that division costs. The [original packet study](frontier.md) uses a CPU-trained snapshot instead.

## Watch a correction happen

On a Mac with Metal, from the root of the `research/sequence-memory` branch, run the [same 32 lessons](../examples/wave.txt) three times in one process. The shell swaps two fields of the **teacher** in the second and third passes. The questions stay fixed.

```sh
cargo build --release --locked -p brain-lab --example sequence
{
  cat examples/wave.txt
  for pass in 1 2
  do
    awk '$1 != ">" { tmp=$6; $6=$8; $8=tmp } { print }' examples/wave.txt
  done
} | target/release/examples/sequence wave --quiet --backend metal-live
```

The first question in each block is `> mira ta juno ko`. The pair never occurs together during teaching. These are the three observed traces on the M1 Max.

```text
+2 "here" +4 "red" +6 "meets" +8 "gold" +10 [end] [observed 36 ticks]
+2 "here" +6 "meets" +10 [end] [observed 36 ticks]
+2 "here" +4 "gold" +6 "meets" +8 "red" +10 [end] [observed 36 ticks]
```

Notice the gap. With equal opposing evidence the names disappear. A second pass under the new teacher brings them back in the opposite order. The fourth question uses an unfamiliar name and still gets a partial answer. Silence on some channels is a consequence of the vote rule. It gives no evidence that the model knows when it lacks information.

Use `--no-default-features` at build time and `--backend live` for CPU only. Use `reference` for the original CPU simulator. The earlier `packet` and `metal` backends rebuild snapshots after a lesson. The optional [`metal-wide` backend](dispatch.md#more-room-for-simultaneous-arrivals) allows 256 arrivals at a tick. The console handles lessons and questions as separate commands. It never assumes the next question is available while teaching.

## What changes and who does the work

| Component | Programmed behavior | State from experience |
|---|---|---|
| [Console](../crates/brain-lab/examples/sequence/speak.rs) | Case-sensitive whitespace boundaries, seeded 20-of-180 code, collision check, one marker per line, alternating input and blank ticks, optional 24 trailing blank ticks | In-memory code-to-word vocabulary extended on teaching only. Used for display and collision checks |
| [CPU planner](../crates/brain-core/src/frontier/live.rs) | Consider every single event and pair of events from the last 24 ticks. Group observations by contact key while preserving order within each row | Source masks, channel counts, delay addresses, pair contacts, row IDs, fan-out lists and a negative offset per key with only silent targets |
| [Metal teacher](../crates/brain-gpu/shaders/teach.metal) or incremental CPU teacher | One signed saturating vote per channel and observation. Add one on active channels and subtract one elsewhere. A supervised blank subtracts one everywhere | 180 signed 32-bit weights per recruited row. Cache a six-word mask and its weakest positive weight only when exactly 20 weights are positive. Otherwise clear all seven words |
| [Packet executor](../crates/brain-gpu/shaders/frontier.metal) | Clamp inputs, deliver delayed packets, check partners, merge strongest ties, feed actual motor bursts back through the circuit and observe 36 ticks after release | Reads the current contacts and cached projections. Temporary queues start empty for each query. No update from a generated response |

A key recruits a full row at its first active target. Earlier quiet observations initialize every weight to the same nonpositive value. The host packs the initialization or keep flag, stable row number and range of observed masks for each row. A SIMD group of 32 lanes updates one row. The Metal teacher writes both the weights and the current projection to shared GPU buffers. Inference never receives the lesson commands, teacher identity, expected ending or a list of possible replies. A query can propagate a collision even if the console cannot decode it.

The planner indexes an assembly once under its least frequent required spike at recruitment, breaking ties by channel number. It reserves 24 three-word packet headers per source. Each outgoing entry contains a partner address or zero and a stable row number. Only occupied delays schedule packets. Growing lists leave old ranges allocated. A row that loses support stays addressable with a zero projection. There is no pruning. [The host](../crates/brain-gpu/src/frontier/live.rs) copies edited topology ranges and command words, growing shared allocations geometrically and copying old data when needed. It blocks until updates finish. Errors during a staged update invalidate the live device model.

The [evaluator](../crates/brain-lab/examples/sequence/eval/continuation/propagation/frontier/live.rs) alone maintains the original Wave circuit, a newly compiled graph, the incremental CPU learner, a whole-symbol counting control and, on Metal, a separate live device model. After every teaching operation it reads back all signed weights and projections for an exact CPU comparison. Those full reads cost time. They are absent from the console and the [timed runs](../crates/brain-lab/examples/sequence/eval/continuation/propagation/frontier/live/bench.rs).

```sh
target/release/examples/sequence live-check --seed 109001 --seeds 4
target/release/examples/sequence live-check --seed 109001 --bench
```

Use the development build to reproduce the timing protocol below. Add `--json` to either command for machine-readable summaries. The [device check](../scripts/check-metal.sh) runs correctness checks on the release binary. Linux CI reproduces the CPU summaries.

## Plan before implementation

The [packet study](frontier.md) made repeated inference cheap. A lesson still invalidated the graph. Test an alternative that keeps detector identities stable across lessons, touches only the rows affected by observed events and computes the signed motor update on the GPU. Preserve the original CPU learner and the frozen graph for independent checks. Keep the old console backends available.

Separate the responsibilities. The host supplies the same timed patterns and optional supervised quiet ticks. It enumerates single and paired coincidences and assigns persistent IDs. Store an offset for a key that has only ever seen silence. Allocate its weights when its first active target arrives. Keep each affected row's observations in chronological order, including repeats within a line. A CPU implementation and a Metal kernel should update the signed weights and reduce them to motor spikes independently. Prediction must use those projections directly. No teacher, vocabulary, correct labels or CPU-computed projections may enter Metal inference.

Give each input assembly fixed locations for all 24 possible delays. Separate the changing list of outgoing IDs from the projections. Grow tables geometrically, count the cost of relocation, and avoid changing rows for absent inputs. A surviving but silenced detector must emit nothing. A failed update must never lead to answers from a half-updated graph. Retain the firing and queue limits. Measure the storage and extra inference work of retaining inactive rows.

### What would count as success?

Use development seed 42 and reserve 109001–109004. Reuse the two-cue worlds and both opposite initial teachers. For each, teach the original 288 lessons in order, then the same prompts under the opposite convention twice. For every lesson make a full prediction before feedback. Check after teaching on the current prompt, a rotating unseen prompt, a fully unfamiliar prompt and a partially unfamiliar one. Compare raw motor ticks with the original Wave and a fresh compilation. At the three phase boundaries also compare the 240 held-out prompts. Count correct full traces with a quiet tail, lost and gained correct answers and stale original answers separately. Use a frozen model and shuffled replies as controls on development data and test against a simple whole-symbol learner. Preserve failures by the original learning rule. The experiment asks about execution equivalence and cost, with no new claim of conversational learning.

Require zero mismatched ticks, including collisions and abstentions. Verify exact signed weights, including a change that cancels a projection and one that restores it, repeated within-line evidence, late recruitment after silence and capacity growth. Measure the number of rows touched and how often storage has to grow. A strict local update requires no topology changes or whole-buffer copies when a familiar line recurs with no new detectors. On the first reserved world and teacher time full teach-then-query cycles including all required work, excluding external scoring. Measure fresh acquisition and each change of convention separately. Use three launches and compare medians for CPU and Metal. A reduction in work does not establish a speed or energy advantage.

## Development findings and scoring details

World 42 reached 240/240 correct held replies in each direction, then 0/240, then 240/240. The whole-symbol control followed the same trajectory and learned faster before feedback. During the failure all 240 openers still fired and both scheduled name slots were quiet. Keep these diagnostics along with premature firings during the prompt, complete silence after release, exact paired labels and live versus freshly rebuilt packet and edge counts. The primary score is still the exact 36 ticks after release. Extend both negative controls to all reserved worlds too.

One early unit test expected a different set of motor channels to win after two opposing lessons. That expectation was wrong. After a quiet observation and two lessons for B, B's channels have +1 and the disjoint channels for C have −3. One observation of C silences B. C first becomes positive after **four** such observations. Check the intervening silence as well as the final recovery. Keep the rule unchanged.

For timings rotate the order of five backends after each lesson. Use the same three passes with teacher 0 first. Include encoding of timed spikes from event codes, all teaching, graph work, any dispatch and wait, answer buffer allocation, transfer and trace construction. Exclude vocabulary, lesson generation, scoring and diagnostic readbacks. Verify the results outside the clock. Report setup separately, then the upper middle, nearest-rank 95th percentile and mean of all 288 cycles per phase, including the first. Across launches summarize by median and range. Track shared buffer capacity, bytes the host writes during teaching and lessons that relocate existing data.

## Reserved results

In [four worlds](results/live.jsonl) the original CPU circuit, a rebuilt CPU graph, the incremental CPU model and incremental Metal matched on **5,201,280 motor ticks**. The portable build reproduced the per-world reports byte for byte. Each of the 24 runs has three phases. Per phase we compare 288 × 5 prompts plus 240 held-out prompts, each for seven input ticks and 36 free ticks. Before every feedback event we predict on the next prompt. After teaching we check the same input, a rotating withheld prompt and two unfamiliar inputs. Each phase ends with the full held set. Checks include every channel at every tick, even when the response is wrong. The per-run SHA-256 digests cover the output as little-endian words in evaluation order.

With the intended lessons, across four worlds and both initial teachers, the results were

| Lesson pass | Before feedback /2,304 | Immediately after /2,304 | Held out /1,920 | Whole symbols before | Whole symbols after | Whole symbols held |
|---|---:|---:|---:|---:|---:|---:|
| Initial order | 351 | 935 | 1,920 | 1,624 | 2,102 | 1,920 |
| Reverse both orders | 5 | 74 | 0 | 14 | 184 | 0 |
| Repeat reversal | 389 | 977 | 1,920 | 1,812 | 2,206 | 1,920 |

On the second pass **all 1,920 openers were still correct**. Both name slots were silent on every probe. No complete stale reply survived. All 1,920 were correct under the new teacher after the third pass. Lost and gained refer to success under the current teacher, whose target changed. This does not measure retention of unrelated facts. The same held prompts recur without feedback. They share a small vocabulary, task and lessons. The counting table knows when to stop and receives the same output cadence from the evaluator. It made far more correct predictions before feedback.

Shuffling the replies or disabling learning gave zero correct held replies in every phase. For shuffled teaching, forecasts are compared to the actual incoming feedback and post-lesson checks use the intended unshuffled convention. The circuit stayed quiet on every entirely unfamiliar prompt. With only the first name unfamiliar, it fired on 2,302, 2,304 and 2,304 of 2,304 checks. These count any firing, including early or fragmentary responses. The model cannot reliably recognize missing information.

### What locality costs

The eight normally taught circuits each reached 2,438 rows plus **12,142 host keys** that had only ever observed silence. A changed lesson in passes two and three touched 126 rows on average, 5.2% of the row bank. All 4,608 of those lessons left the topology unchanged. The live graph still visited 20,421,719 outgoing contacts across all three phases against 13,382,409 for rebuilding after each line. The live graph retains inactive detector slots for potential reuse. It also scheduled 1,269,179 packets versus 1,161,759. This is a cost of the representation even when predictions agree.

On world 109001 with teacher 0 first, 135/288 first-pass updates required neither a topology edit nor a relocation of existing data. Twelve updates moved existing data. The host wrote 3,608,312 bytes to shared teaching buffers including 2,093,976 relocated bytes. The second and third passes each wrote 1,451,520 bytes of commands and relocated zero bytes. Combined capacity for topology, motor, signed weights and teaching commands was 2,367,488 bytes. These figures exclude host data structures, query buffers, temporary old buffers during growth, device writes and allocator overhead. They measure explicit copies and capacities. They do not measure memory bus traffic.

### Teach a line and ask once

On one Apple M1 Max, Cargo development profile with optimization level 2. Median of three launch medians in microseconds, with median launch p95 in parentheses. Each phase contains all 288 consecutive cycles. [Ranges, means, setup and counts](results/live-cost.csv) use nanoseconds and bytes. Session creation runs in fixed order and later backends may benefit from a warm driver.

| Backend | Acquire | Reverse | Repeat |
|---|---:|---:|---:|
| Original CPU | 194 (243) | 194 (219) | 197 (230) |
| Rebuilt CPU | 549 (651) | 577 (651) | 582 (675) |
| Live CPU | **122 (145)** | **121 (135)** | **121 (138)** |
| Rebuilt Metal | 1,047 (1,561) | 1,058 (1,332) | 1,055 (1,373) |
| Live Metal | 780 (1,604) | 761 (1,239) | 770 (1,280) |

The live CPU won all three phases. Live Metal improved the median over rebuilding but had a worse initial p95. These are single, synchronous, interactive cycles. They exclude time to type a query and include one CPU wait after teaching and another after submitting the query on live Metal. The rebuilt Metal path trains on CPU. No energy measurement or general language task is involved.
