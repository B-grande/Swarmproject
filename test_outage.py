import json
import unittest
from copy import deepcopy
from pathlib import Path
from random import Random

from baselines import run_baselines
from outage import apply_outage


EXAMPLE = Path(__file__).parent / "experiments" / "trail.json"
GROUP_A = {"a0", "a1", "a2"}


def four_tick_trial(seed=42):
    trial = json.loads(EXAMPLE.read_text())
    rng = Random(seed)
    steps = []

    for _ in range(4):
        step = deepcopy(trial["steps"][0])
        step["ranges"] = [
            ["a0", "a1", 0.40 + rng.gauss(0, 0.01)],
            ["a0", "b0", 1.60 + rng.gauss(0, 0.01)],
            ["b0", "b1", 0.40 + rng.gauss(0, 0.01)],
        ]
        steps.append(step)

    return {**trial, "steps": steps}


class OutageTests(unittest.TestCase):
    def test_drop_and_reconnect(self):
        trial = four_tick_trial()
        original = deepcopy(trial)
        filtered, log = apply_outage(trial, GROUP_A, start=2, reconnect=4)

        # Only the cross-group range on ticks 2 and 3 should disappear.
        expected = deepcopy(original)
        for tick in (2, 3):
            del expected["steps"][tick - 1]["ranges"][1]

        self.assertEqual([row["tick"] for row in log], [1, 2, 3, 4])
        self.assertEqual([row["attempted"] for row in log], [[0, 1, 2]] * 4)
        self.assertEqual(
            [row["delivered"] for row in log],
            [[0, 1, 2], [0, 2], [0, 2], [0, 1, 2]],
        )
        self.assertEqual(filtered, expected)
        self.assertEqual(trial, original)
        self.assertEqual(
            apply_outage(four_tick_trial(42), GROUP_A, 2, 4),
            (filtered, log),
        )

    def test_only_selected_samples_reach_estimator(self):
        trial = four_tick_trial()

        # Same robot pair as sample 1, but a separate measurement.
        trial["steps"][0]["ranges"].append(["a0", "b0", 1.55])

        def select(tick, pairs):
            if tick == 1:
                self.assertEqual(pairs[1], pairs[3])
                return [3]
            return []

        filtered, log = apply_outage(trial, GROUP_A, 2, 4, select)
        self.assertEqual(log[0]["delivered"], [3])
        self.assertEqual(filtered["steps"][0]["ranges"], [["a0", "b0", 1.55]])

        result = run_baselines(filtered)
        self.assertEqual(len(result["full_communication"]), 5)

        # With zero packet attempts, the estimator should match odometry alone.
        empty, _ = apply_outage(trial, GROUP_A, 2, 4, lambda tick, pairs: [])
        result = run_baselines(empty)
        self.assertEqual(result["full_communication"], result["odometry_only"])
