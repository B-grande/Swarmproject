import unittest

import numpy as np

from drift_metrics import frame_metrics


class DriftTests(unittest.TestCase):
    def setUp(self):
        triangle = np.array([[0., 0.], [1., 0.], [0., 1.]])
        self.truth = np.vstack([triangle, triangle + [3., 0.]])
        self.a = np.array([True, True, True, False, False, False])

    def test_opposite_shifts(self):
        estimate = self.truth.copy()
        estimate[self.a, 0] -= 0.5
        estimate[~self.a, 0] += 0.5

        np.testing.assert_allclose(
            frame_metrics(self.truth, estimate, self.a),
            [0.5, 1.0, 0.0],
            atol=1e-12,
        )

    def test_common_rotation_and_translation(self):
        rotation = np.array([[0., -1.], [1., 0.]])
        estimate = self.truth @ rotation + [4., -2.]

        np.testing.assert_allclose(
            frame_metrics(self.truth, estimate, self.a),
            [0., 0., 0.],
            atol=1e-12,
        )

    def test_internal_distortion(self):
        estimate = self.truth.copy()
        estimate[1, 0] += 0.3

        e, d, w = frame_metrics(self.truth, estimate, self.a)
        self.assertGreater(w, 0.)
        self.assertAlmostEqual(e**2, w**2 + d**2 / 4)
