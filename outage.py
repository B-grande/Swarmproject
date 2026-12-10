"""Replay a saved swarm trial with a temporary outage between two groups."""

import argparse
import json
from pathlib import Path
from this import d


def select_all(tick, pairs):
    return range(len(pairs))

def delivered_ids(tick, pairs, attempted, group_a, start, reconnect):
    if len(attempted) != len(set(attempted)):
        raise ValueError(f"Duplicated sample ID at tick {tick}")

    offline = start <= tick < reconnect
    delivered = []

    for sample_id in attempted:
        if not 0 <= sample_id < len(pairs):
            raise ValueError(f"Unknown sample ID {sample_id} at tick {tick}")

        a, b = pairs[sample_id]
        same_group = (a in group_a) == (b in group_a)
        if same_group or not offline:
            delivered.append(sample_id)

    return delivered

def apply_outage(trial, group_a, start, reconnect, select=select_all):
    """Return the trial with delivered ranges and a per-tick packet log."""
    group_a = set(group_a)
    if not group_a or not group_a < set(trial["robot_ids"]):
        raise ValueError("group_a must be a nonempty, proper subset of robot_ids")
    if not 1 <= start < reconnect:
        raise ValueError("Expected 1 <= start < reconnect")

    steps = []
    log = []

    for tick, step in enumerate(trial["steps"], start=1):
        ranges = step["ranges"]

        # A sample ID is its row in this tick. Two readings can share a pair.
        pairs = tuple((a, b) for a, b, _ in ranges)
        attempted = list(select(tick, pairs))
        delivered = delivered_ids(tick, pairs, attempted, group_a, start, reconnect)
        steps.append({**step, "ranges": [ranges[i] for i in delivered]})
        log.append({"tick": tick, "attempted": attempted, "delivered": delivered})

    return {**trial, "steps": steps}, log


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--group-a", nargs="+", required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--reconnect", type=int, required=True)
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()

    trial = json.loads(args.trial.read_text())
    filtered, log = apply_outage(trial, args.group_a, args.start, args.reconnect)

    args.log.write_text(json.dumps(log, indent=2) + "\n")
    print(json.dumps(filtered, allow_nan=False))
