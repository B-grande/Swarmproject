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


def main(input_path=INPUT, split=None, show=True):
    colors = plt.get_cmap("tab10").colors

    ids, poses = load_log(input_path)

    # Group A = robots with id < split, group B = the rest (default: first half vs second half)
    if split is None:
        split = len(ids) // 2
    is_a = np.array([rid < split for rid in ids])

    # Per-step average x,y for each group -> shape (steps, 2)
    avg_a = poses[:, is_a, :2].mean(axis=1)
    avg_b = poses[:, ~is_a, :2].mean(axis=1)

    # distance between the groups (D_t)
    dist = np.linalg.norm(avg_a - avg_b, axis=1)
    steps = np.arange(len(dist))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # left: trajectories with averages
    for i, rid in enumerate(ids):
        ax1.plot(poses[:, i, 0], poses[:, i, 1], '-o', ms=3,
                 color=colors[i % len(colors)], alpha=0.35, label=f"robot {rid}")
    ax1.plot(avg_a[:, 0], avg_a[:, 1], '-X', ms=10, lw=2.5, color='tab:blue', label='avg a')
    ax1.plot(avg_b[:, 0], avg_b[:, 1], '-X', ms=10, lw=2.5, color='tab:orange', label='avg b')
    ax1.set_xlabel('x'); ax1.set_ylabel('y')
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

    plt.tight_layout()

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=150)
    print(f"Plot written to {OUTPUT}")

    if show:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot robot paths and inter-group distance from an ARGoS log")
    parser.add_argument("log", nargs="?", type=Path, default=INPUT, help="ARGoS log file (default: log.txt)")
    parser.add_argument("--split", type=int, default=None,
                        help="robots with id < SPLIT are group a, the rest group b (default: half the robots)")
    parser.add_argument("--no-show", action="store_true", help="save the figure without opening a window")
    args = parser.parse_args()
    main(args.log, split=args.split, show=not args.no_show)