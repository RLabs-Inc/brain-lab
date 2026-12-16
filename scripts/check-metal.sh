#!/bin/sh
# Exercise the real device separately from CPU-only CI. Run from the repo root.
set -eu
if [ "$(uname -s)" != Darwin ]; then
    echo 'This check requires macOS and a Metal GPU.' >&2
    exit 1
fi

MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 \
    cargo test --locked -p brain-gpu --lib frontier:: -- --nocapture

cargo build --locked --release -p brain-lab --example sequence
sequence="${CARGO_TARGET_DIR:-target}/release/examples/sequence"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
"$sequence" wave --quiet --backend reference < examples/wave.txt > "$scratch/reference"
for backend in live packet metal metal-live metal-wide; do
    "$sequence" wave --quiet --backend "$backend" < examples/wave.txt > "$scratch/$backend"
    cmp "$scratch/reference" "$scratch/$backend"
done

# The executable checks device weights and raw traces internally. Compare
# each world to the published scores and digests as a second check.
"$sequence" live-check --seed 109001 --seeds 4 --json > "$scratch/live"
cmp docs/results/live.jsonl "$scratch/live"
"$sequence" frontier --seed 111001 --seeds 4 --json > "$scratch/lanes"
cmp docs/results/metal-lanes.jsonl "$scratch/lanes"
"$sequence" frontier --seed 113001 --seeds 4 --json > "$scratch/grouping"
cmp docs/results/metal-grouping.jsonl "$scratch/grouping"

# These validate traces, work and weights. Timing is machine-dependent.
"$sequence" dispatch --seed 110001
"$sequence" dispatch --wide --seed 110002
"$sequence" dispatch --stages --seed 111001
"$sequence" hardware --seed 111001
"$sequence" hardware --grouped --seed 113001
"$sequence" hardware --concurrency --seed 114001
"$sequence" hardware --matched --seed 115001
echo 'Metal checks passed.'
