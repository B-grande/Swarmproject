import argparse
import json
import numpy as np
from math import hypot
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "estimates.json"
OUTPUT = ROOT / "build" / "variance.png"


def main(input_path=INPUT):
    data = json.loads(input_path.read_text())
    colors = plt.get_cmap("tab10").colors

    ids = data["robot_ids"]
    odom = data["odometry_only"]
    corrected = data["full_communication"]

    # need to measure average location of both groups
    poses = np.array([e["poses"] for e in corrected])   # (steps, robots, 3)
    is_a = np.array([rid.startswith('a') for rid in ids])

    # Per-step average x,y for each group -> shape (steps, 2)
    avg_a = poses[:, is_a, :2].mean(axis=1)
    avg_b = poses[:, ~is_a, :2].mean(axis=1)

    # calculate distance between the groups (D_t)
    dist = np.linalg.norm(avg_a - avg_b, axis=1)
    steps = np.arange(len(dist))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # left: trajectories with averages
    for i, rid in enumerate(ids):
        ax1.plot(poses[:, i, 0], poses[:, i, 1], '-o', ms=3,
                color=colors[i], alpha=0.35, label=rid)
    ax1.plot(avg_a[:, 0], avg_a[:, 1], '-X', ms=10, lw=2.5, color='tab:blue', label='avg a')
    ax1.plot(avg_b[:, 0], avg_b[:, 1], '-X', ms=10, lw=2.5, color='tab:orange', label='avg b')
    ax1.set_xlabel('x'); ax1.set_ylabel('y'); ax1.set_aspect('equal')
    ax1.set_title('Trajectories + group averages'); ax1.legend(); ax1.grid(alpha=0.3)

    # right: distance vs step
    ax2.plot(steps, dist, '-o', color='black', lw=2)
    ax2.set_xlabel('step'); ax2.set_ylabel('distance between group averages')
    ax2.set_title('Inter-group distance per step'); ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()

    # measure how distorted each layout has become (W_t)

    # plt.plot(x, y)
    # plt.show()

    # fig, (ax, gaps) = plt.subplots(1, 2, figsize=(9, 5.3), layout="constrained",
                                #    gridspec_kw={"width_ratios": [1.5, 1]})
    # fig.suptitle(f"Offline localization replay · {len(ids)} robots · "
                #  f"steps {odom[0]['step']}–{odom[-1]['step']}")

    # for i, robot_id in enumerate(ids):
    #     color = colors[i % len(colors)]

    #     for mode, line, marker in [
    #         ("odometry_only", "--", "o"),
    #         ("full_communication", "-", "x"),
    #     ]:
    #         # Pose rows follow robot_ids order; each pose is [x, y, heading].
    #         poses = [step["poses"][i] for step in data[mode]]
    #         xs = [pose[0] for pose in poses]
    #         ys = [pose[1] for pose in poses]

    #         ax.plot(
    #             xs, ys,
    #             color=color,
    #             linestyle=line,
    #             marker=marker,
    #             markerfacecolor="none",
    #             markersize=7,
    #             linewidth=1.5,
    #         )

    #     start = data["odometry_only"][0]["poses"][i]
    #     ax.annotate(
    #         robot_id,
    #         xy=(start[0], start[1]),
    #         xytext=(0, 9),
    #         textcoords="offset points",
    #         ha="center",
    #         color=color,
    #         fontweight="bold",
    #     )

    # ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=2, frameon=False, handles=[
    #     Line2D([], [], color="black", linestyle="--", marker="o",
    #            markerfacecolor="none", label="Odometry only"),
    #     Line2D([], [], color="black", linestyle="-", marker="x",
    #            label="With range correction"),
    # ])
    # ax.set_title("Estimated paths · labels mark starts")
    # ax.set_xlabel("x position (meters)")
    # ax.set_ylabel("y position (meters)")
    # ax.set_aspect("equal", adjustable="datalim")
    # ax.set_box_aspect(1)
    # ax.margins(0.12)
    # ax.grid(alpha=0.25)

    # # Separation between estimates, not error against ground truth.
    # distances = [100 * hypot(a[0] - b[0], a[1] - b[1])
    #              for a, b in zip(odom[-1]["poses"], corrected[-1]["poses"], strict=True)]
    # gaps.barh(range(len(ids)), distances,
    #           color=[colors[i % len(colors)] for i in range(len(ids))])
    # gaps.set_yticks(range(len(ids)), labels=ids)
    # gaps.invert_yaxis()
    # gaps.set_xlim(left=0)
    # gaps.set_title("Final position difference")
    # gaps.set_xlabel("Distance between estimates (cm)")
    # gaps.set_axisbelow(True)
    # gaps.grid(axis="x", alpha=0.25)

    # OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    # fig.savefig(OUTPUT, dpi=180)
    # plt.close(fig)
    print(f"Plot written to {OUTPUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot odometry-only and range-corrected robot paths")
    parser.add_argument("estimates", nargs="?", type=Path, default=INPUT, help="estimates JSON file")
    main(parser.parse_args().estimates)