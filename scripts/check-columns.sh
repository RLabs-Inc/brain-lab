#!/bin/sh
# Compare counts and trace digests. Wall clocks depend on the machine.
set -eu
cd "$(dirname "$0")/.."
cells=4096,1048576
lines=4
seeds=118001
profile=dev
metal=false
for flag in "$@"; do
    case "$flag" in
        --full)
            cells=4096,1048576,16777216,268435456
            lines=8
            seeds="118001 118002 118003"
            profile=release
            ;;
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
set -- $seeds
head -n "$((lines * $#))" docs/results/column-corrections.jsonl > "$work/corrections"

replay() {
    cargo run --locked --profile "$profile" --quiet -p brain-lab "$@" --example columns -- \
        --seed 116001 --cells "$cells" --json > "$work/actual"
    cmp "$work/expected" "$work/actual"
    for seed in $seeds; do
        cargo run --locked --profile "$profile" --quiet -p brain-lab "$@" --example columns -- \
            --seed "$seed" --cells "$cells" --corrections --json
    done > "$work/observed"
    cmp "$work/corrections" "$work/observed"
}

cargo test --locked -p brain-core columns::
cargo test --locked -p brain-lab --no-default-features --example columns --test column_retention
replay --no-default-features
if "$metal"; then
    MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 cargo test --locked -p brain-gpu --lib columns::
    replay
fi
echo "Matched $lines hardware checks and $((lines * $#)) correction checks (Metal enabled: $metal)"
