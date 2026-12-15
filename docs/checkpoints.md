# Chat checkpoints

Chat sessions are temporary by default. Pass `--memory FILE` to keep learned
state between runs. Use a separate path for each memory. Try teaching a
fact in one process and asking about it in another from the workspace root.

```sh
cargo build --locked -p brain-lab
memory_dir=$(mktemp -d)
printf '%s\n' 'Mira has a red key.' | target/debug/brain-lab chat --memory "$memory_dir/lab.brain"
printf '%s\n' 'Which key does Mira have?' | target/debug/brain-lab chat --memory "$memory_dir/lab.brain"
```

The first process saves silently. The second should print `red`. The example
uses a temporary directory. For long-term use, keep the file in a private
directory on a local filesystem.
Run `target/debug/brain-lab chat --memory "$memory_dir/lab.brain"` without a
pipe for an interactive session.

The [memory state](../crates/brain-lab/src/chat/memory.rs) includes a schema
version, seed, spiking mode, learned weight rows and the answer vocabulary
with its patterns. Omit `--seed` and `--spiking` when resuming. Brain Lab
restores both settings from the file. Metal memories require a working
Metal device. A new session starts with fresh conversational context. Use
the name again when asking a question.

Anyone who can read the file can see the vocabulary, potentially including
old answers after a correction. Its contents are unencrypted. Only open
files you trust. The checksum detects accidental damage but cannot
authenticate the author.

## Files on disk

For a checkpoint named `lab.brain`, Brain Lab uses two files.

| File | Purpose |
| --- | --- |
| `lab.brain` | The most recent saved state. A missing file allows a fresh start. An empty or invalid file is an error. |
| `lab.brain.lock` | An empty file used for an exclusive advisory lock. It stays on disk between sessions. |

Brain Lab creates missing parent directories with mode `0700` and new files
with mode `0600`, subject to the process umask. Existing parent directories
are resolved to their canonical paths. Both filenames must refer to regular
files without symbolic or hard links. Names ending in `.lock` are reserved.

The running process holds the lock through an open file descriptor. A second
session using the same path fails immediately. Closing the session or exiting
the process releases the lock. **Leave the lock file in place.** Its presence
alone does not mean a session is running.

## Saving and recovery

Brain Lab saves after each learned statement or correction. Reading an
answer does not save anything. The first save creates a file only if the
destination is still absent. To replace an existing file, the session must
first load it successfully. Each
save writes a temporary file in the same directory, syncs it, checks that
the lock and previous contents still match, publishes the file atomically
and syncs the directory. Other programs can ignore advisory locks. Avoid
editing, moving or syncing the files while Brain Lab is using them.

- To back up a memory, close the session and copy just the checkpoint to a
  private location. Each successful save replaces the previous version.
- If a checkpoint fails to load, keep the original for diagnosis. Open a
  known good backup under a fresh filename, or use a new path to start over.
  Older or unknown formats are never migrated automatically.
- If a save fails before publication, the previous checkpoint remains in
  place. An error syncing the directory can occur after publication. Reopen
  the checkpoint to check which state is present.

## Format version 1

[The checkpoint module](../crates/brain-lab/src/chat/checkpoint.rs) stores
one CBOR value preceded by a fixed 52-byte header. Numeric header fields use
little-endian byte order. Offsets count bytes from zero.

| Offset | Bytes | Field |
| ---: | ---: | --- |
| 0 | 8 | ASCII `BRNCHAT` followed by a zero byte |
| 8 | 4 | Unsigned format version, currently 1 |
| 12 | 8 | Unsigned payload length, 1 to 134,217,728 bytes (128 MiB) |
| 20 | 32 | Raw SHA-256 digest of the payload |
| 52 | variable | Exactly one CBOR-encoded state value |

The reader checks the header and actual file length before allocating the
payload buffer. It verifies the digest before decoding and rejects trailing
bytes, including a second CBOR value. The chat code owns the state schema
and any checks specific to the model.

## Verification

Run the storage tests from the workspace root after fetching dependencies.

```sh
cargo test --locked --offline -p brain-lab chat::checkpoint
```

The tests use temporary directories. They cover creation, atomic replacement,
reopening, lock conflicts, permissions, invalid data, incompatible types,
unexpected file changes, linked files and failed serialization.
