"""Export the six-robot ARGoS trial for the localization baselines."""

import argparse
import json
import math
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from itertools import combinations, pairwise
from pathlib import Path
from random import Random


ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "experiments" / "triangle.argos"

# Standard deviations from the baseline example, in meters and radians.
INITIAL_STD = (0.1, 0.1, 0.05)
ODOM_STD = (0.02, 0.02, 0.01)
RANGE_STD = 0.03


def record_poses(ids, tick_count, config_path=CONFIG):
    # The controller writes positions.csv, so run it in a temporary directory.
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        (work / "build").symlink_to(ROOT / "build", target_is_directory=True)
        log = work / "poses.log"

        subprocess.run(
            ["argos3", "-z", "-n", "-c", str(Path(config_path).resolve()), "-l", str(log)],
            cwd=work,
            check=True,
        )
        lines = log.read_text().splitlines()

    frames = [{} for _ in range(tick_count)]
    for line in lines:
        if not line.startswith("BUZZ: TRIAL,"):
            continue

        _, tick, robot, x, y, yaw = line.split(",")
        tick = int(tick)
        name = f"kh_{robot}"

        if not 0 <= tick < tick_count or name not in ids or name in frames[tick]:
            raise ValueError(f"Unexpected pose for {name} at tick {tick}")

        frames[tick][name] = [float(x), float(y), float(yaw)]

    for tick, frame in enumerate(frames):
        if set(frame) != set(ids):
            raise ValueError(f"Incomplete pose log at tick {tick}")

    return [[frame[name] for name in ids] for frame in frames]


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def body_motion(previous, current):
    """Convert world-frame displacement to forward, sideways, and turn."""
    x, y, yaw = previous
    dx, dy = current[0] - x, current[1] - y
    c, s = math.cos(yaw), math.sin(yaw)
    return c * dx + s * dy, -s * dx + c * dy, wrap(current[2] - yaw)


def make_trial(config_path=CONFIG):
    config = ET.parse(config_path)
    experiment = config.find("framework/experiment").attrib
    robots = config.findall("arena/kheperaiv")

    ids = [robot.attrib["id"] for robot in robots]
    limits = [float(robot.attrib["rab_range"]) for robot in robots]
    seed = int(experiment["random_seed"])
    rng = Random(seed)

    tick_count = round(float(experiment["length"]) * int(experiment["ticks_per_second"]))
    truth = record_poses(ids, tick_count, config_path)

    def noisy(values, std):
        return [rng.gauss(value, sigma) for value, sigma in zip(values, std, strict=True)]

    initial = [noisy(pose, INITIAL_STD) for pose in truth[0]]
    for pose in initial:
        pose[2] = wrap(pose[2])

    steps = []
    for before, after in pairwise(truth):
        odometry = [noisy(body_motion(p, q), ODOM_STD) for p, q in zip(before, after)]

        ranges = []
        for i, j in combinations(range(len(ids)), 2):
            distance = math.dist(after[i][:2], after[j][:2])
            if distance <= min(limits[i], limits[j]):
                ranges.append([ids[i], ids[j], rng.gauss(distance, RANGE_STD)])

        steps.append({"odometry": odometry, "ranges": ranges})

    return {
        "seed": seed,
        "robot_ids": ids,
        "initial_poses": initial,
        "initial_std": INITIAL_STD,
        "odom_std": ODOM_STD,
        "range_std": RANGE_STD,
        "ground_truth": truth,
        "steps": steps,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(make_trial(), allow_nan=False) + "\n")
