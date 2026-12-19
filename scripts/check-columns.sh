#!/bin/sh
# Compare deterministic counts and trace digests. Never compare wall clocks in CI.
set -eu
cd "$(dirname "$0")/.."
cells=4096,1048576
lines=4
metal=false
for flag in "$@"; do
    case "$flag" in
        --full) cells=$cells,16777216,268435456; lines=8 ;;
        --metal) metal=true ;;
        *) echo "usage: $0 [--full] [--metal]" >&2; exit 2 ;;
    esac
done
if "$metal" && [ "$(uname -s)" != Darwin ]; then
    echo "Metal validation needs macOS" >&2
    exit 2
fi
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
head -n "$lines" docs/results/metal-columns.jsonl > "$work/expected"
cargo test --locked -p brain-core columns::
cargo test --locked -p brain-lab --no-default-features --example columns
cargo run --locked --release --quiet -p brain-lab --no-default-features --example columns -- \
    --seed 116001 --cells "$cells" --json > "$work/cpu"
cmp "$work/expected" "$work/cpu"
if "$metal"; then
    MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 cargo test --locked -p brain-gpu --lib columns::
    cargo run --locked --release --quiet -p brain-lab --example columns -- \
        --seed 116001 --cells "$cells" --json > "$work/metal"
    cmp "$work/expected" "$work/metal"
fi
echo "Matched $lines recurrent configurations (Metal enabled: $metal)"
