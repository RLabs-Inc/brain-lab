"""Repeat one reserved hardware experiment and emit an aggregate CSV."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
REPORTS = {
    "stages": (
        ["dispatch", "--stages", "--seed", "111001", "--json"],
        9,
        "seed streams method cycles ticks submissions missing missing_passes",
        "wall p95 gpu teach query stage",
    ),
    "lanes": (
        ["hardware", "--seed", "111001", "--json"],
        56,
        "seed case streams method ticks rows bytes checks packets visits peak adaptive_scans",
        "wall p95 gpu pack upload",
    ),
    "grouping": (
        ["hardware", "--grouped", "--seed", "113001", "--json"],
        92,
        "seed case streams method ticks rows bytes checks packets visits peak adaptive_scans steps",
        "wall p95 gpu pack upload",
    ),
    "concurrency": (
        ["hardware", "--concurrency", "--seed", "114001", "--json"],
        94,
        "seed case streams method ticks rows bytes checks packets visits peak adaptive_scans steps",
        "wall p95 gpu pack upload",
    ),
    "matched": (
        ["hardware", "--matched", "--seed", "115001", "--json"],
        116,
        "seed case streams method ticks rows bytes checks packets visits peak adaptive_scans steps",
        "wall p95 gpu pack upload",
    ),
    "columns": (
        ["--bench", "--seed", "117001", "--cells", "4096,1048576,16777216,268435456", "--json"],
        168,
        "seed cells wiring mode rows bytes_per_row method population_bytes device_aux_bytes trials",
        "wall p95 gpu setup",
    ),
    "submission": (
        ["scripts/check-metal4.sh", "112001"],
        4,
        "seed streams method trials ticks",
        "wall p95 encode gpu",
    ),
}


def summarize(name, launches, output):
    _, count, fixed, times = REPORTS[name]
    if len(launches) != 3 or any(len(rows) != count for rows in launches):
        raise ValueError("Expected three complete runs")
    fields = fixed.split()
    header = fields + [
        f"{metric}_{tag}_ns" for metric in times.split() for tag in ("min", "mid", "max")
    ]
    paired = name in ("grouping", "concurrency", "matched", "columns")
    if paired:
        header.extend(f"wall_launch_{i}_ns" for i in range(1, 4))
    seen = set()
    table = []
    for group in zip(*launches):
        row = group[0]
        if name == "columns":
            key = (row["cells"], row["wiring"], row["mode"], row["rows"], row["method"])
            if row["method"].startswith("metal") and any(not r["gpu_ns"] for r in group):
                raise ValueError(f"Missing GPU interval for {key}")
        else:
            key = (row.get("case"), row["streams"], row["method"])
        if key in seen:
            raise ValueError(f"Duplicate configuration {key}")
        seen.add(key)
        values = [row[field] for field in fields]
        if any([record[field] for field in fields] != values for record in group):
            raise ValueError(f"Work counts or configuration changed for {key}")
        if row.get("missing") or row.get("missing_passes"):
            raise ValueError(f"Missing device timestamps for {key}")
        for metric in times.split():
            samples = [record[metric + "_ns"] for record in group]
            if all(sample is None for sample in samples):
                values.extend([None] * 3)
            elif any(sample is None for sample in samples):
                raise ValueError(f"Missing {metric} timing for {key}")
            else:
                values.extend(sorted(samples))
        if paired:
            values.extend(record["wall_ns"] for record in group)
        if name == "columns":
            values.append(round(row["rows"] * 1e9 / sorted(r["wall_ns"] for r in group)[1]))
        table.append(values)
    if name == "columns":
        header.append("requests_per_second")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", choices=REPORTS)
    name = parser.parse_args().report
    args = REPORTS[name][0]
    if name != "submission":
        example = "columns" if name == "columns" else "sequence"
        subprocess.run(
            ["cargo", "build", "--locked", "--release", "-p", "brain-lab", "--example", example],
            cwd=ROOT, check=True,
        )
        binary = Path(os.environ.get("CARGO_TARGET_DIR", "target")) / "release/examples" / example
        args = [str(binary), *args]
    launches = []
    for _ in range(3):
        data = subprocess.check_output(args, cwd=ROOT, text=True)
        launches.append([json.loads(line) for line in data.splitlines()])
    summarize(name, launches, sys.stdout)


if __name__ == "__main__":
    main()
