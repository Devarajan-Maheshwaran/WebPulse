import unittest
import numpy as np

from rppg.hrv import (
    MAX_PLAUSIBLE_RESTING_RMSSD_MS,
    compute_rmssd,
    compute_rmssd_with_reason,
)


class TestHRVPlausibilityGate(unittest.TestCase):
    def test_clean_76_bpm_train_is_accepted_in_plausible_range(self):
        # 76 BPM -> period ~0.7895 s -> ~23.68 frames at 30 fps
        fps = 30.0
        period = (60.0 / 76.0) * fps
        peaks = np.round(np.arange(0, 12) * period).astype(int)
        rmssd, reason = compute_rmssd_with_reason(peaks, fps=fps)
        self.assertEqual(reason, "ok")
        self.assertIsNotNone(rmssd)
        # Clean periodic 76 BPM train at 30 fps has quantisation jitter only (0..30 ms)
        self.assertGreaterEqual(rmssd, 0.0)
        self.assertLessEqual(rmssd, 30.0)

    def test_76_bpm_with_missed_and_spurious_peak_is_rejected_with_reason(self):
        fps = 30.0
        period = (60.0 / 76.0) * fps
        base = list(np.round(np.arange(0, 10) * period).astype(int))
        # Inject one missed peak (drop index 4 -> ~1579 ms gap) and one spurious
        # half-beat peak (midway between index 6 and 7 -> ~395 ms / ~395 ms)
        corrupted = base[:4] + base[5:]
        mid = int((corrupted[5] + corrupted[6]) // 2)
        corrupted = sorted(corrupted + [mid])
        peaks = np.array(corrupted, dtype=int)

        rmssd, reason = compute_rmssd_with_reason(peaks, fps=fps)
        self.assertIsNone(rmssd)
        self.assertIsNone(compute_rmssd(peaks, fps=fps))
        self.assertNotEqual(reason, "ok")
        self.assertTrue(
            reason.startswith("rmssd_exceeds_plausible_ceiling_")
            or reason.startswith("rejected_rr_fraction_exceeds_"),
            f"unexpected rejection reason: {reason}",
        )

    def test_hud_implausible_rmssd_values_exceed_ceiling(self):
        # 165.7 ms and 179.6 ms (reported in historical HUD captures) exceed ceiling
        self.assertGreater(165.7, MAX_PLAUSIBLE_RESTING_RMSSD_MS)
        self.assertGreater(179.6, MAX_PLAUSIBLE_RESTING_RMSSD_MS)


if __name__ == "__main__":
    unittest.main()
