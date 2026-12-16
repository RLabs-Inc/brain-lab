#!/bin/bash
# Compare native submission APIs with the same binary shader and buffer contents.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $(uname -s) != Darwin || $(uname -m) != arm64 || $(sw_vers -productVersion | cut -d. -f1) -lt 26 ]]; then
    echo 'This experiment requires Apple silicon, macOS 26+ and the corresponding SDK.' >&2
    exit 1
fi
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
cargo build --locked --release -p brain-lab --example sequence
xcrun swiftc -O -target arm64-apple-macosx26.0 scripts/MetalSubmission.swift -o "$scratch/submit"
"${CARGO_TARGET_DIR:-target}/release/examples/sequence" hardware --seed "${1:-112001}" --submission-input | "$scratch/submit"
