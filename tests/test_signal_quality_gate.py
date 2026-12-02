import unittest

import numpy as np

from rppg.enhancement import compute_bvp_snr


class TestBvpSnr(unittest.TestCase):
    def test_short_window_is_not_marked_acceptable(self):
        snr, accepted = compute_bvp_snr(np.zeros(30 * 2), fps=30)
        self.assertIsNone(snr)
        self.assertFalse(accepted)

    def test_constant_signal_is_rejected(self):
        snr, accepted = compute_bvp_snr(np.ones(30 * 8), fps=30)
        self.assertLess(snr, 0)
        self.assertFalse(accepted)

    def test_threshold_is_configurable(self):
        fps = 30
        time = np.arange(fps * 20) / fps
        pulse = np.sin(2 * np.pi * 1.2 * time) + 0.08 * np.sin(2 * np.pi * 4.3 * time)
        measured_snr, _ = compute_bvp_snr(pulse, fps=fps)
        _, accepted_at_measured = compute_bvp_snr(
            pulse, fps=fps, min_snr_db=measured_snr
        )
        _, accepted_above_measured = compute_bvp_snr(
            pulse, fps=fps, min_snr_db=measured_snr + 0.5
        )
        self.assertTrue(accepted_at_measured)
        self.assertFalse(accepted_above_measured)


if __name__ == "__main__":
    unittest.main()
