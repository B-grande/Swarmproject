"""Plot localization errors for the two baselines on one saved trial."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def frame_metrics(truth, estimate, group_a):
    """Return whole-swarm error E, between-group drift D, and within-group error W."""
    x = estimate - estimate.mean(axis=0)
    y = truth - truth.mean(axis=0)

    # Fit one rotation to all robots. Exclude mirror reflections.
    u, _, vt = np.linalg.svd(x.T @ y)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    error = x @ (u @ vt) - y

    mean_a = error[group_a].mean(axis=0)
    mean_b = error[~group_a].mean(axis=0)
    within = error - np.where(group_a[:, None], mean_a, mean_b)

    e = np.sqrt(np.mean(np.sum(error**2, axis=1)))
    d = np.linalg.norm(mean_a - mean_b)
    w = np.sqrt(np.mean(np.sum(within**2, axis=1)))
    return e, d, w


def plot_baselines(trial, estimates, group_a_ids, output):
    ids = trial["robot_ids"]
    if ids != estimates["robot_ids"]:
        raise ValueError("Trial and estimates must use the same robot IDs in the same order")
    if not group_a_ids or not group_a_ids < set(ids):
        raise ValueError("Group A must contain some, but not all, trial robots")

    group_a = np.array([robot in group_a_ids for robot in ids])
    truth = np.asarray(trial["ground_truth"], dtype=float)[:, :, :2]
    ticks = list(range(len(truth)))

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 6), layout="constrained")
    modes = [
        ("odometry_only", "Odometry only"),
        ("full_communication", "Full communication"),
    ]

    for mode, label in modes:
        rows = estimates[mode]
        if [row["step"] for row in rows] != ticks:
            raise ValueError(f"{mode} and ground truth cover different ticks")

        xy = np.asarray([row["poses"] for row in rows], dtype=float)[:, :, :2]
        if xy.shape != truth.shape:
            raise ValueError(f"{mode} and ground truth have different pose shapes")

        metrics = [frame_metrics(t, p, group_a) for t, p in zip(truth, xy)]
        _, drift, within = np.asarray(metrics).T
        axes[0].plot(ticks, drift, label=label)
        axes[1].plot(ticks, within, label=label)

    axes[0].set_ylabel("Between-group drift D (m)")
    axes[1].set_ylabel("Within-group error W (m)")
    axes[1].set_xlabel("Simulation tick")
    axes[0].legend()
    for ax in axes:
        ax.grid(alpha=0.25)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("estimates", type=Path)
    parser.add_argument("--group-a", nargs="+", default=["kh_0", "kh_1", "kh_2"])
    parser.add_argument("--output", type=Path, default=Path("build/drift_metrics.png"))
    args = parser.parse_args()

    plot_baselines(
        json.loads(args.trial.read_text()),
        json.loads(args.estimates.read_text()),
        set(args.group_a),
        args.output,
    )
    print(f"Saved {args.output}")
