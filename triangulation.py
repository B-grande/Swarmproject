"""Compare three ways to spend the lower triangle's range slot after an outage."""

import csv
import json
import xml.etree.ElementTree as ET
from collections import Counter
from copy import deepcopy
from datetime import datetime
from functools import partial
from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import matplotlib.pyplot as plt

from baselines import run_baselines
from export_trial import CONFIG, make_trial
from outage import delivered_ids
from plot_recovery import GROUP_A, RECONNECT, START, STOP, metric_history, recovery_update
from range_selection import geometry_ids, random_ids


LOWER = ("kh_3", "kh_4", "kh_5", "kh_6")
LOCAL = tuple(combinations(LOWER, 2))
CROSS = tuple(product(sorted(GROUP_A), LOWER))
MODES = ("rotation", "random", "fisher")
OUT = Path("build/triangulation")


def center_trial(seed):
    tree = ET.parse(CONFIG)
    arena = tree.find("arena")
    corners = [arena.find(f"kheperaiv[@id='{name}']") for name in LOWER[:3]]

    center = arena.find("kheperaiv[@id='kh_6']")
    if center is None:
        center = deepcopy(corners[0])
        center.set("id", "kh_6")
        arena.append(center)

    xyz = [map(float, r.find("body").get("position").split(",")) for r in corners]
    position = ",".join(f"{sum(axis) / 3:.6f}" for axis in zip(*xyz))
    center.find("body").set("position", position)
    tree.find("framework/experiment").set("random_seed", str(seed))

    with TemporaryDirectory() as directory:
        path = Path(directory) / "center.argos"
        tree.write(path)
        return make_trial(path)


def pick(key, options):
    return options[random_ids(key, options, 1)[0]] if options else None


def replay(trial):
    # Tick 79 is the last frame used by the existing recovery metric.
    trial = {
        **trial,
        "steps": trial["steps"][:STOP - 1],
        "ground_truth": trial["ground_truth"][:STOP],
    }
    ids = trial["robot_ids"]
    upper = {i for i, name in enumerate(ids) if name in GROUP_A}
    seed_key = jax.random.key(trial["seed"])
    log = []

    def select(mode, tick, poses, pairs):
        key = jax.random.fold_in(seed_key, tick)

        # All three policies enter reconnection with the same estimate.
        if tick < RECONNECT:
            attempts = random_ids(key, pairs, 2)
            return delivered_ids(tick, pairs, attempts, upper, START, RECONNECT)

        names = [tuple(sorted((ids[i], ids[j]))) for i, j in pairs]
        index = {}
        for i, pair in enumerate(names):
            index.setdefault(pair, i)

        # The same seed and tick give every policy the same cross-group pair.
        cross_key, local_key = jax.random.split(key)
        cross = pick(cross_key, [index[p] for p in CROSS if p in index])
        attempts = [] if cross is None else [cross]

        offset = (tick - RECONNECT) % len(LOCAL)
        cycle = LOCAL[offset:] + LOCAL[:offset]
        local = [index[p] for p in cycle if p in index]

        if local:
            if mode == "rotation":
                attempts.append(local[0])
            elif mode == "random":
                attempts.append(pick(local_key, local))
            else:
                pool = attempts + local
                chosen = geometry_ids(
                    poses[:, :2],
                    [pairs[i] for i in pool],
                    len(attempts) + 1,
                    trial["range_std"],
                    1.0,
                    first=0 if attempts else None,
                )
                attempts = [pool[i] for i in chosen]

        delivered = delivered_ids(tick, pairs, attempts, upper, START, RECONNECT)
        log.append({
            "policy": mode,
            "tick": tick,
            "delivered": [names[i] for i in delivered],
            "unavailable": [p for p in CROSS + LOCAL if p not in index],
        })
        return delivered

    selectors = {mode: partial(select, mode) for mode in MODES}
    histories = run_baselines(trial, selectors)
    updates = {
        mode: recovery_update(metric_history(trial, histories[mode]))
        for mode in MODES
    }
    return updates, log


def plot_links(trial, log, path):
    ids = trial["robot_ids"]
    xy = {
        name: pose[:2]
        for name, pose in zip(ids, trial["ground_truth"][RECONNECT], strict=True)
    }
    fig, axes = plt.subplots(
        1, 3, figsize=(9, 5), sharex=True, sharey=True, layout="constrained"
    )

    for ax, mode in zip(axes, MODES, strict=True):
        counts = Counter(
            pair for row in log if row["policy"] == mode for pair in row["delivered"]
        )

        for (a, b), n in counts.items():
            xs, ys = zip(xy[a], xy[b])
            color = "tab:blue" if (a, b) in LOCAL else "0.55"
            ax.plot(xs, ys, color=color, lw=0.6 + n / 4)

        for name, (x, y) in xy.items():
            color = "tab:orange" if name == "kh_6" else "black"
            ax.plot(x, y, "o", color=color, ms=5)
            ax.annotate(name[3:], (x, y), xytext=(5, 2), textcoords="offset points")

        coverage = len(counts.keys() & set(LOCAL))
        ax.set(
            aspect="equal",
            title=f"{mode.title()} · {coverage}/6 local links",
            xlabel="x (m)",
        )
        ax.margins(x=0.30, y=0.10)

    axes[0].set_ylabel("y (m)")
    fig.suptitle(
        f"Seed {trial['seed']} · delivered ranges, ticks {RECONNECT}–{STOP - 1}\n"
        "Blue = lower triangle, gray = cross-group, width = packet count"
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run(output):
    recovered = Counter()
    full_coverage = Counter()
    seeds = range(42, 242)

    with (
        (output / "outcomes.csv").open("w", newline="") as results,
        (output / "links.jsonl").open("w") as links,
    ):
        writer = csv.writer(results)
        writer.writerow(["seed", "policy", "confirmation_update", "distinct_local_links"])

        for seed in seeds:
            trial = center_trial(seed)
            updates, log = replay(trial)
            used = {mode: set() for mode in MODES}

            for row in log:
                links.write(json.dumps({"seed": seed, **row}) + "\n")
                used[row["policy"]].update(p for p in row["delivered"] if p in LOCAL)

            for mode, update in updates.items():
                n = len(used[mode])
                writer.writerow([seed, mode, update, n])
                recovered[mode] += update is not None
                full_coverage[mode] += n == len(LOCAL)

            if seed == seeds.start:
                plot_links(trial, log, output / "seed-42.png")

    for mode in MODES:
        print(
            f"{mode}: recovered {recovered[mode]}/{len(seeds)}, "
            f"covered all six links in {full_coverage[mode]}/{len(seeds)}"
        )


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT) as tmp:
        staging = Path(tmp)
        run(staging)
        output = OUT / datetime.now().strftime("run-%Y%m%d-%H%M%S-%f")
        staging.rename(output)
    print(output.resolve())
