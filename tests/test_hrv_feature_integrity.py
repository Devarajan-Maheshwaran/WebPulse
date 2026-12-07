import unittest
import numpy as np

from rppg.hrv import (
    ArousalSmoother,
    HRSmoother,
    compute_rmssd,
    compute_sdnn,
    estimate_heart_rate_fft,
)
from fusion.wesad_classifier import WESADHRVClassifier


class TestHrFeatureIntegrity(unittest.TestCase):
    def test_sdnn_is_computed_from_real_peak_intervals(self):
        peaks = np.array([0, 30, 61, 90, 120], dtype=int)
        value = compute_sdnn(peaks, fps=30.0)
        expected_rr_ms = np.diff(peaks) / 30.0 * 1000.0
        self.assertAlmostEqual(value, float(np.std(expected_rr_ms, ddof=0)))

    def test_sdnn_requires_multiple_valid_intervals(self):
        self.assertIsNone(compute_sdnn(np.array([0, 30]), fps=30.0))

    def test_rmssd_does_not_bridge_an_invalid_interval(self):
        # 800, 1600 (artifact), 800, 900 ms.
        peaks = np.array([0, 24, 72, 96, 123], dtype=int)
        self.assertAlmostEqual(compute_rmssd(peaks, fps=30.0), 100.0)

    def test_rmssd_matches_the_textbook_definition(self):
        # The disclosure in benchmark/experiment_runner.py says RMSSD here is
        # the standard definition; this pins the formula it refers to.
        # 1 sample == 1 ms at fps=1000, so peaks are exact cumulative IBIs.
        ibis = np.array([800.0, 850.0, 900.0, 820.0, 870.0])
        peaks = np.concatenate([[0], np.cumsum(ibis)]).astype(int)
        expected = float(np.sqrt(np.mean(np.square(np.diff(ibis)))))
        self.assertAlmostEqual(compute_rmssd(peaks, fps=1000.0), expected,
                               places=9)

    def test_rmssd_returns_none_when_no_adjacent_valid_intervals_exist(self):
        # 800, 1600, 800 ms: no pair of adjacent valid intervals.
        peaks = np.array([0, 24, 72, 96], dtype=int)
        self.assertIsNone(compute_rmssd(peaks, fps=30.0))

    def test_hr_and_arousal_smoothers_can_reset_between_segments(self):
        hr = HRSmoother()
        hr.update(80.0)
        hr.reset()
        self.assertIsNone(hr.last_smoothed)
        self.assertEqual(hr.history, [])

        arousal = ArousalSmoother()
        arousal.update(0.9)
        arousal.reset()
        self.assertEqual(arousal.last_arousal, 0.50)

    def test_default_fft_search_stops_at_120_bpm_but_can_be_widened(self):
        fps = 30.0
        time = np.arange(30 * 30) / fps
        signal = np.sin(2.0 * np.pi * 2.1 * time)  # 126 BPM synthetic pulse
        default_estimate = estimate_heart_rate_fft(signal, fps=fps)
        widened_estimate = estimate_heart_rate_fft(
            signal, fps=fps, max_bpm=150.0
        )
        self.assertLessEqual(default_estimate, 120.0)
        self.assertAlmostEqual(widened_estimate, 126.0, delta=1.0)

    def test_missing_sdnn_does_not_get_synthesized(self):
        classifier = WESADHRVClassifier(model_path="missing_model.pkl")
        result = classifier.predict(rmssd=35.0, heart_rate=72.0, sdnn=None)
        self.assertEqual(result["stress_state"], "UNAVAILABLE")
        self.assertEqual(result["source"], "missing_hrv_feature")
        self.assertIsNone(result["arousal_score"])

    def test_missing_heart_rate_does_not_get_defaulted(self):
        classifier = WESADHRVClassifier(model_path="missing_model.pkl")
        result = classifier.predict(rmssd=35.0, heart_rate=None, sdnn=40.0)
        self.assertEqual(result["stress_state"], "UNAVAILABLE")
        self.assertEqual(result["source"], "missing_hrv_feature")

    def test_valid_features_use_explicit_reference_fallback_when_no_model(self):
        classifier = WESADHRVClassifier(model_path="missing_model.pkl")
        result = classifier.predict(rmssd=15.0, heart_rate=89.0, sdnn=24.0)
        self.assertEqual(result["stress_state"], "STRESSED")
        self.assertEqual(result["source"], "rmssd_threshold_fallback")


if __name__ == "__main__":
    unittest.main()
