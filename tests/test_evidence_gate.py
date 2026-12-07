import unittest

from rppg.evidence_gate import classify_signal_evidence


class TestEvidenceGate(unittest.TestCase):
    def decide(self, **overrides):
        params = dict(
            sample_count=150,
            fps=30.0,
            roi_count=3,
            snr_db=2.0,
            face_detected=True,
        )
        params.update(overrides)
        return classify_signal_evidence(**params)

    def test_no_face_is_unavailable(self):
        self.assertEqual(self.decide(face_detected=False).status, "UNAVAILABLE")

    def test_no_rois_is_unavailable(self):
        self.assertEqual(self.decide(roi_count=0).status, "UNAVAILABLE")

    def test_short_history_is_calibrating_not_good(self):
        result = self.decide(sample_count=119)
        self.assertEqual(result.status, "CALIBRATING")
        self.assertEqual(result.reason, "insufficient_signal_history")

    def test_partial_roi_coverage_is_weak(self):
        self.assertEqual(self.decide(roi_count=2).status, "WEAK_SIGNAL")

    def test_missing_snr_is_weak(self):
        self.assertEqual(self.decide(snr_db=None).status, "WEAK_SIGNAL")

    def test_snr_below_threshold_is_weak(self):
        result = self.decide(snr_db=-5.01, minimum_snr_db=-5.0)
        self.assertEqual(result.status, "WEAK_SIGNAL")

    def test_snr_exactly_at_threshold_passes(self):
        result = self.decide(snr_db=-5.0, minimum_snr_db=-5.0)
        self.assertEqual(result.status, "GOOD")

    def test_threshold_is_configurable(self):
        self.assertEqual(self.decide(snr_db=2.99, minimum_snr_db=3.0).status, "WEAK_SIGNAL")
        self.assertEqual(self.decide(snr_db=3.0, minimum_snr_db=3.0).status, "GOOD")

    def test_non_finite_threshold_is_rejected(self):
        self.assertEqual(
            self.decide(minimum_snr_db=float("nan")).status, "WEAK_SIGNAL"
        )

    def test_nan_snr_is_weak(self):
        self.assertEqual(self.decide(snr_db=float("nan")).status, "WEAK_SIGNAL")

    def test_non_finite_or_malformed_inputs_fail_closed(self):
        self.assertEqual(self.decide(fps=float("nan")).status, "CALIBRATING")
        self.assertEqual(self.decide(fps=float("inf")).status, "CALIBRATING")
        self.assertEqual(self.decide(sample_count=None).status, "CALIBRATING")
        self.assertEqual(self.decide(roi_count=None).status, "UNAVAILABLE")
        self.assertEqual(self.decide(roi_count="bad").status, "UNAVAILABLE")
        self.assertEqual(self.decide(minimum_seconds=float("nan")).status, "CALIBRATING")


if __name__ == "__main__":
    unittest.main()
