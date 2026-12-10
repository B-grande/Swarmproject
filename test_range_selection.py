import unittest

import jax.numpy as jnp

from baselines import run_baselines
from outage import apply_outage
from range_selection import compare, geometry_ids
from test_outage import GROUP_A, four_tick_trial


class RangeSelectionTests(unittest.TestCase):
    def test_zero_budget_matches_odometry_only(self):
        trial = four_tick_trial()
        expected = run_baselines(trial)["odometry_only"]
        empty_log = [
            {"tick": tick, "attempted": [], "delivered": []}
            for tick in range(1, len(trial["steps"]) + 1)
        ]

        estimates, logs = compare(trial, GROUP_A, start=2, reconnect=4, budget=0)
        for mode in ("random", "geometry_aware"):
            with self.subTest(mode=mode):
                self.assertEqual(logs[mode], empty_log)
                self.assertEqual(estimates[mode], expected)

    def test_full_budget_matches_full_communication_under_outage(self):
        trial = four_tick_trial()
        filtered, expected_log = apply_outage(trial, GROUP_A, start=2, reconnect=4)
        expected = run_baselines(filtered)["full_communication"]
        budget = max(len(step["ranges"]) for step in trial["steps"])

        estimates, logs = compare(trial, GROUP_A, start=2, reconnect=4, budget=budget)
        for mode in ("random", "geometry_aware"):
            with self.subTest(mode=mode):
                self.assertEqual(estimates[mode], expected)
                for row, ref in zip(logs[mode], expected_log, strict=True):
                    self.assertEqual(row["tick"], ref["tick"])
                    self.assertCountEqual(row["attempted"], ref["attempted"])
                    self.assertCountEqual(row["delivered"], ref["delivered"])

    def test_geometry_prefers_perpendicular_range_over_duplicate(self):
        xy = jnp.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        pairs = [(0, 1), (0, 1), (0, 2)]

        selected = geometry_ids(xy, pairs, budget=2, sigma=0.03, eta=1.0)
        self.assertEqual(selected, [0, 2])


if __name__ == "__main__":
    unittest.main()
