"""Replay the published CPU experiments and compare every non-resource metric."""

import argparse
import json
from pathlib import Path
import subprocess


def measurements(lines):
    rows = [json.loads(line) for line in lines]
    for row in rows:
        for method in row.get("runs", []):
            # Build, allocator and machine dependent.
            method.pop("mean_ns", None)
            method.pop("bytes", None)
    return rows


def check(report, command, start, seeds, widths=None):
    args = ["cargo", "run", "--quiet", "--locked", "--no-default-features", "-p", "brain-lab"]
    if widths:
        args += ["--", command, "--cells", ",".join(map(str, widths))]
    else:
        args += ["--example", "sequence", "--", command]
    args += ["--seed", str(start), "--seeds", str(seeds), "--json"]
    expected = measurements(Path(f"docs/results/{report}.jsonl").read_text().splitlines())
    actual = measurements(subprocess.check_output(args, text=True).splitlines())
    keys = [(seed, w) for seed in range(start, start + seeds) for w in (widths or [None])]
    for rows in [expected, actual]:
        if [(r["seed"], r.get("hidden")) for r in rows] != keys:
            raise ValueError(f"{report} has missing, duplicate or reordered measurements")
    for key, recorded, observed in zip(keys, expected, actual):
        if recorded != observed:
            raise ValueError(f"{report} {key} differs\n{recorded}\n{observed}")
    print(f"{report} reproduced across {seeds} seeds", flush=True)


def replay_propagation():
    check("propagation", "propagation", 105001, 16)
    check("quiet", "quiet", 106001, 16)
    check("ordering", "ordering", 107001, 16)
    check("frontier", "frontier", 108001, 4)
    check("live", "live-check", 109001, 4)
    check("metal-lanes", "frontier", 111001, 4)
    check("metal-grouping", "frontier", 113001, 4)


def replay_relay():
    check("relay", "relay-eval", 101001, 16)
    check("relay-credit", "credit", 102001, 16)
    check("relay-forms", "forms", 103001, 16)
    check("relay-practice", "practice", 104001, 16)


def replay_sequence():
    check("continuation", "continue-eval", 97001, 16)
    check("continuation-support", "support", 98001, 16)
    check("continuation-exposure", "exposure", 99001, 8)
    check("sequence", "eval", 91001, 32)
    check("sequence-scale", "scale", 93001, 16)
    check("structure", "structure", 94001, 16)
    check("sequence-layout", "layout", 95001, 8)
    check("sequence-boundary", "boundary", 96001, 8)
    check("pulse-scale", "circuit-eval", 93001, 16, [540, 4096, 16384, 65536])

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("all", "sequence", "relay", "propagation"), default="all")
    group = parser.parse_args().group
    if group in ("all", "propagation"):
        replay_propagation()
    if group in ("all", "relay"):
        replay_relay()
    if group in ("all", "sequence"):
        replay_sequence()
