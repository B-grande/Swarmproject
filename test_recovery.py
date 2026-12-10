import unittest

import numpy as np

from plot_recovery import (
    D_LIMIT,
    E_LIMIT,
    RECONNECT,
    STOP,
    first_recovery_update,
    recovery_update,
)


class RecoveryTests(unittest.TestCase):
    def test_three_consecutive_passes(self):
        self.assertEqual(first_recovery_update([True, True, True]), 3)

    def test_miss_resets_streak(self):
        passes = [True, True, False, True, True, True]
        self.assertEqual(first_recovery_update(passes), 6)
        self.assertIsNone(first_recovery_update(passes[:5]))

    def test_window_starts_at_reconnect_and_includes_threshold(self):
        metrics = np.full((100, 3), 1.0)

        # Passing before reconnection does not count.
        metrics[:RECONNECT, :2] = 0.0
        self.assertIsNone(recovery_update(metrics))

        # Exactly meeting both thresholds counts. W stays high.
        metrics[RECONNECT:RECONNECT + 3, :2] = [E_LIMIT, D_LIMIT]
        self.assertEqual(recovery_update(metrics), 3)

    def test_both_errors_must_pass(self):
        for bad_column in (0, 1):
            with self.subTest(column=bad_column):
                metrics = np.zeros((100, 3))
                metrics[:, bad_column] = 1.0
                self.assertIsNone(recovery_update(metrics))

    def test_window_ends_at_tick_79(self):
        metrics = np.ones((100, 3))

        # Passing ticks 78, 79, and 80 is too late.
        metrics[STOP - 2:, :2] = 0.0
        self.assertIsNone(recovery_update(metrics))

        # Passing ticks 77, 78, and 79 confirms on the final allowed update.
        metrics[STOP - 3, :2] = 0.0
        self.assertEqual(recovery_update(metrics), STOP - RECONNECT)


if __name__ == "__main__":
    unittest.main()
