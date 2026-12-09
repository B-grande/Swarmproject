import json
import unittest
from pathlib import Path

import jax
import numpy as np

from baselines import correct_ranges, predict, run_baselines


EXAMPLE = Path(__file__).parent / "experiments" / "trail.json"


class BaselineTests(unittest.TestCase):
    def test_every_robot_at_every_step(self):
        trial = json.loads(EXAMPLE.read_text())
        result = run_baselines(trial)
        n = len(trial["robot_ids"])

        self.assertEqual(
            result["odometry_only"][0],
            result["full_communication"][0],
        )

        for mode in ("odometry_only", "full_communication"):
            history = result[mode]
            self.assertEqual(len(history), 1 + len(trial["steps"]))

            for step, row in enumerate(history):
                self.assertEqual(row["step"], step)
                self.assertEqual(np.shape(row["poses"]), (n, 3))
                self.assertEqual(np.shape(row["covariance"]), (3*n, 3*n))
                self.assertTrue(np.isfinite(row["poses"]).all())

    def test_empty_ranges_keep_prediction_exactly(self):
        poses = np.array([[0., 0., np.pi/2], [2., 0., 0.]])
        predicted, P = predict(
            poses, np.eye(6), [[1, 0, 0], [0, 0, 0]], [0.1]*3
        )

        # Facing 90 degrees, one meter forward is one meter along world y.
        np.testing.assert_allclose(predicted[0, :2], [0, 1], atol=1e-12)

        expected_poses, expected_P = predicted.copy(), P.copy()
        actual_poses, actual_P = correct_ranges(predicted, P, [], 0.03)

        np.testing.assert_array_equal(actual_poses, expected_poses)
        np.testing.assert_array_equal(actual_P, expected_P)

    def test_jax_range_update_matches_linear_solution(self):
        poses = np.array([[0., 0., 0.], [2., 0., 0.]])
        predicted, prior = predict(poses, np.eye(6), np.zeros_like(poses), [0.0]*3)
        result, covariance = correct_ranges(predicted, prior, [(0, 1, 1.0)], 1.0)
        for array in (predicted, prior, result, covariance):
            self.assertIsInstance(array, jax.Array)
            self.assertEqual(array.dtype, np.float64)
        # Equal unit priors and unit range variance give gains of -1/3 and +1/3.
        np.testing.assert_allclose(result[:, 0], [1/3, 5/3], atol=1e-12, rtol=0)
        expected = np.eye(6)
        expected[np.ix_([0, 3], [0, 3])] = [[2/3, 1/3], [1/3, 2/3]]
        np.testing.assert_allclose(covariance, expected, atol=1e-12, rtol=0)

    def test_both_available_ranges_correct_their_pairs(self):
        trial = json.loads(EXAMPLE.read_text())
        trial["steps"][0]["ranges"] = [
            ["a0", "a1", 0.40],
            ["b0", "b1", 0.41],
        ]
        result = run_baselines(trial)

        odom = np.array(result["odometry_only"][1]["poses"])
        full = np.array(result["full_communication"][1]["poses"])

        # Odometry predicts gaps of 0.42 m and 0.39 m. Each corrected
        # gap should move toward its own measurement, not necessarily equal it.
        for i, j, prediction, measured in [
            (0, 1, 0.42, 0.40),
            (3, 4, 0.39, 0.41),
        ]:
            before = np.linalg.norm(odom[i, :2] - odom[j, :2])
            after = np.linalg.norm(full[i, :2] - full[j, :2])

            self.assertAlmostEqual(before, prediction)
            self.assertLess(abs(after - measured), abs(before - measured))


if __name__ == "__main__":
    unittest.main()
