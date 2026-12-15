"""Run matched synthetic controls against the actual portable Brain Lab CLI."""

import json
import subprocess


def run(*args):
    command = ["target/debug/brain-lab", *args, "--seed", "42", "--seeds", "3", "--json"]
    output = subprocess.check_output(command, text=True)
    return [json.loads(line) for line in output.splitlines()]


audit = run("chat-eval", "--audit")
assert [row["seed"] for row in audit] == [42, 43, 44]
for row in audit:
    assert not row["failures"], row["failures"]
    assert row["same_addresses_and_vocabulary"]
    assert row["before"] == row["no_rows"] == [None] * 10
    assert row["restored"] == row["learned"]
    assert row["changed_both_correct"] == {"hits": 6, "total": 6}
    for world, key in enumerate(["learned", "swapped"]):
        assert row[key] == [probe["targets"][world] for probe in row["probes"]], key

roles = run("role-eval")
assert [row["seed"] for row in roles] == [42, 43, 44]
for row in roles:
    observations = {obs["observation"]: obs for obs in row["observations"]}
    direct = observations["word identity"]
    assert direct["learned"]["paired"] == row["pairs"] == 64
    assert direct["both_teachers"] == row["tests"] == 128
    assert direct["shuffled"]["paired"] < row["pairs"]
    assert observations["bag of words"]["learned"]["paired"] == 0
    for obs in observations.values():
        assert obs["untrained_answers"] == obs["silent_answers"] == 0

circuits = run("circuit-eval")
assert [(r["seed"], r["hidden"]) for r in circuits] == [
    (seed, size) for seed in [42, 43, 44] for size in [540, 4096]
]
for row in circuits:
    assert row["frozen"]["direction_abstentions"] == 20
    assert row["reset"]["direction_pairs"] <= 3
    assert row["learned"]["pairs"] <= row["learned"]["direction_pairs"]
    for control in ["unfamiliar", "new_first", "new_second", "repeat"]:
        replies = row[control]
        assert max(replies["familiarity"], replies["margin"]) <= replies["direction"]

# Fixed development seeds provide a regression check, never a fresh experiment.
large = [r for r in circuits if r["hidden"] == 4096]
assert sum(r["learned"]["pairs"] for r in large) > sum(r["shifted"]["pairs"] for r in large)
assert any(r["learned"]["pairs"] >= 8 for r in large)
print("Chat interventions, role transfer and circuit controls passed.")
