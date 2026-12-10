"""Plot recovery after a communication outage using matched six-robot trials."""

import csv
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from baselines import run_baselines
from drift_metrics import frame_metrics
from export_trial import CONFIG, make_trial
from outage import apply_outage
from range_selection import compare


SEEDS = range(42, 82)
BUDGETS = (0, 1, 2, 4, 8)
PRIMARY = 2

START, RECONNECT, STOP = 30, 60, 80
E_LIMIT, D_LIMIT = 0.10, 0.10

GROUP_A = {"kh_0", "kh_1", "kh_2"}
POLICIES = {"random": "Random", "geometry_aware": "Geometry-aware"}
OUT = Path("build")


def first_recovery_update(passes):
    """Return the 1-based update that completes three consecutive passes."""
    streak = 0
    for update, passed in enumerate(passes, start=1):
        streak = streak + 1 if passed else 0
        if streak == 3:
            return update
    return None


def recovery_update(metrics):
    """Check ticks 60 through 79, counting the reconnect tick as update 1."""
    if len(metrics) < STOP:
        raise ValueError("Trial ends before the recovery window closes")

    return first_recovery_update(
        e <= E_LIMIT and d <= D_LIMIT
        for e, d, _ in metrics[RECONNECT:STOP]
    )


def seeded_trial(seed):
    config = ET.parse(CONFIG)
    config.find("framework/experiment").set("random_seed", str(seed))

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "trial.argos"
        config.write(path)
        return make_trial(path)


def metric_history(trial, history):
    truth = np.asarray(trial["ground_truth"])[:, :, :2]
    mask = np.array([name in GROUP_A for name in trial["robot_ids"]])
    metrics = []

    for tick, (actual, row) in enumerate(zip(truth, history, strict=True)):
        if row["step"] != tick:
            raise ValueError(f"Unexpected estimator step at tick {tick}")
        estimate = np.asarray(row["poses"])[:, :2]
        metrics.append(frame_metrics(actual, estimate, mask))

    return np.asarray(metrics)


def replays(trial):
    # Both reference baselines experience the same outage as the policies.
    filtered, _ = apply_outage(trial, GROUP_A, START, RECONNECT)
    baselines = run_baselines(filtered)
    for mode in ("odometry_only", "full_communication"):
        yield mode, None, baselines[mode]

    for budget in BUDGETS:
        estimates, _ = compare(
            trial, GROUP_A, START, RECONNECT, budget, seed=trial["seed"]
        )
        for mode in POLICIES:
            yield mode, budget, estimates[mode]


def plot_example(traces):
    fig, axes = plt.subplots(
        3, 1, sharex=True, figsize=(8, 7), layout="constrained"
    )
    labels = ("Whole-swarm E (m)", "Between-group D (m)", "Within-group W (m)")

    for col, (ax, label) in enumerate(zip(axes, labels)):
        ax.axvspan(START, RECONNECT, color="0.9")
        ax.axvline(RECONNECT, color="0.4", linestyle=":")

        for mode, metrics in traces.items():
            ax.plot(metrics[:, col], label=POLICIES[mode])

        ax.set_ylabel(label)

    axes[0].axhline(E_LIMIT, color="0.5", linestyle="--")
    axes[1].axhline(D_LIMIT, color="0.5", linestyle="--")
    axes[0].legend()
    axes[-1].set_xlabel("Simulation tick")
    fig.suptitle(f"Seed {SEEDS[0]}, budget {PRIMARY} | shaded interval = outage")
    fig.savefig(OUT / "recovery-example.png", dpi=180)
    plt.close(fig)


def plot_failures(results):
    def failures(mode, budget):
        return np.array(
            [results[seed, mode, budget] is None for seed in SEEDS],
            dtype=int,
        )

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")

    for mode, label in POLICIES.items():
        rates = [100 * failures(mode, budget).mean() for budget in BUDGETS]
        ax.plot(BUDGETS, rates, marker="o", label=label)

    for mode, label, style in (
        ("odometry_only", "Odometry only", "--"),
        ("full_communication", "Full communication", ":"),
    ):
        rate = 100 * failures(mode, None).mean()
        ax.axhline(rate, color="0.4", linestyle=style, label=label)

    ax.set(
        xlabel="Packet budget (attempts per tick)",
        ylabel="Failed trials (%)",
        xticks=BUDGETS,
        ylim=(-4, 104),
        title=f"Recovery failure across {len(SEEDS)} matched seeds",
    )
    ax.legend()
    fig.savefig(OUT / "recovery-failure.png", dpi=180)
    plt.close(fig)

    # One difference per seed keeps the two policies paired during resampling.
    paired = failures("random", PRIMARY) - failures("geometry_aware", PRIMARY)
    rng = np.random.default_rng(42)
    draws = rng.choice(paired, size=(20_000, len(paired)), replace=True)
    lo, hi = np.percentile(100 * draws.mean(axis=1), [2.5, 97.5])

    print(
        f"Budget {PRIMARY}, random minus geometry-aware: "
        f"{100 * paired.mean():.1f} percentage points "
        f"(paired 95% bootstrap interval {lo:.1f} to {hi:.1f})"
    )


def main():
    OUT.mkdir(exist_ok=True)
    results = {}
    traces = {}

    for seed in SEEDS:
        # Generate once so every budget and policy sees the exact same trial.
        trial = seeded_trial(seed)

        for mode, budget, history in replays(trial):
            metrics = metric_history(trial, history)
            results[seed, mode, budget] = recovery_update(metrics)

            if seed == SEEDS[0] and budget == PRIMARY:
                traces[mode] = metrics

        print(f"Finished seed {seed}", flush=True)

    with (OUT / "recovery-outcomes.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seed", "policy", "budget", "failed", "confirmation_update"])
        for (seed, mode, budget), update in results.items():
            writer.writerow([seed, mode, budget, int(update is None), update])

    plot_example(traces)
    plot_failures(results)


if __name__ == "__main__":
    main()
