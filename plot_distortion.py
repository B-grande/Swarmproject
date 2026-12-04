import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "build" / "log.txt"
OUTPUT = ROOT / "build" / "variance.png"

# Matches lines like:  BUZZ: robot:3, x:0, y:-1.47, z:0
# Any prefix (e.g. "[t=12]") is ignored, and non-matching lines ([INFO] ...) are skipped.
LINE_RE = re.compile(
    r"BUZZ:\s*robot:(\d+),\s*x:\s*(-?[\d.]+(?:[eE][-+]?\d+)?),"
    r"\s*y:\s*(-?[\d.]+(?:[eE][-+]?\d+)?),"
    r"\s*z:\s*(-?[\d.]+(?:[eE][-+]?\d+)?)"
)


def load_log(path):
    """Parse the ARGoS log into ids (sorted) and poses of shape (steps, robots, 3)."""
    per_robot = defaultdict(list)  # robot id -> list of (x, y, z), one per step
    for line in path.read_text().splitlines():
        m = LINE_RE.search(line)
        if m:
            rid = int(m.group(1))
            per_robot[rid].append((float(m.group(2)), float(m.group(3)), float(m.group(4))))

    if not per_robot:
        raise SystemExit(f"No 'BUZZ: robot:..., x:..., y:..., z:...' lines found in {path}")

    ids = sorted(per_robot)
    n_steps = min(len(per_robot[r]) for r in ids)  # drop any partial final step
    if any(len(per_robot[r]) != n_steps for r in ids):
        print(f"Warning: robots logged different numbers of lines; truncating to {n_steps} steps")

    poses = np.array([per_robot[r][:n_steps] for r in ids])  # (robots, steps, 3)
    return ids, poses.transpose(1, 0, 2)                      # (steps, robots, 3)


def pairwise_distance_rmse(xy):
    """Per-step RMS change in within-group XY distances from the first step."""
    steps, robots, _ = xy.shape

    # ignore any groups that have a single bot
    if robots < 2:
        return np.full(steps, np.nan)

    squared_error = np.zeros(steps)
    for i in range(robots - 1):
        offsets = xy[:, i + 1:, :] - xy[:, i:i + 1, :]
        distances = np.linalg.norm(offsets, axis=2)
        squared_error += np.sum((distances - distances[0]) ** 2, axis=1)
    pair_count = robots * (robots - 1) // 2
    return np.sqrt(squared_error / pair_count)


def main(input_path=INPUT, split=None, show=True):
    colors = plt.get_cmap("tab10").colors

    ids, poses = load_log(input_path)

    # Group A = robots with id < split, group B = the rest (default: first half vs second half)
    if split is None:
        split = ids[len(ids) // 2]
    is_a = np.array([rid < split for rid in ids])

    if not is_a.any() or is_a.all():
        raise SystemExit("Both groups need at least one robot. Check the IDs and --split.")

    # Per-step average x,y for each group -> shape (steps, 2)
    avg_a = poses[:, is_a, :2].mean(axis=1)
    avg_b = poses[:, ~is_a, :2].mean(axis=1)

    # distance between the groups (D_t)
    dist = np.linalg.norm(avg_a - avg_b, axis=1)
    steps = np.arange(len(dist))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17, 5))

    # left: trajectories with averages
    for i, rid in enumerate(ids):
        ax1.plot(poses[:, i, 0], poses[:, i, 1], '-o', ms=3,
                 color=colors[i % len(colors)], alpha=0.35, label=f"robot {rid}")
    ax1.plot(avg_a[:, 0], avg_a[:, 1], '-X', ms=10, lw=2.5, color='tab:blue', label='avg a')
    ax1.plot(avg_b[:, 0], avg_b[:, 1], '-X', ms=10, lw=2.5, color='tab:orange', label='avg b')
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.set_aspect('equal')
    ax1.set_title('Trajectories + group averages')
    ax1.legend()
    ax1.grid(alpha=0.3)

    # right: distance vs step
    ax2.plot(steps, dist, '-o', color='black', lw=2)
    ax2.set_xlabel('step')
    ax2.set_ylabel('distance between group averages')
    ax2.set_title('Inter-group distance per step')
    ax2.grid(alpha=0.3)

    for name, mask, color in [('A', is_a, 'tab:blue'), ('B', ~is_a, 'tab:orange')]:
        error = pairwise_distance_rmse(poses[:, mask, :2])
        label = f'Group {name}'
        if mask.sum() < 2:
            label += ' (no robot pairs)'
        ax3.plot(steps, error, color=color, label=label)
    ax3.set_xlabel('step')
    ax3.set_ylabel('Pairwise distance RMSE (position units)')
    ax3.set_title('Formation distortion from initial layout')
    ax3.legend()
    ax3.grid(alpha=0.3)

    plt.tight_layout()

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=150)
    print(f"Plot written to {OUTPUT}")

    if show:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot robot paths, inter-group distance, and formation distortion from an ARGoS log")
    parser.add_argument("log", nargs="?", type=Path, default=INPUT, help="ARGoS log file (default: log.txt)")
    parser.add_argument("--split", type=int, default=None,
                        help="robots with id < SPLIT are group a, the rest group b (default: half the robots)")
    parser.add_argument("--no-show", action="store_true", help="save the figure without opening a window")
    args = parser.parse_args()
    main(args.log, split=args.split, show=not args.no_show)



