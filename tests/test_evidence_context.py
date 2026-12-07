import unittest

from agent.evidence_context import build_evidence_context


class TestEvidenceContext(unittest.TestCase):
    def base(self):
        return {
            "timestamp_unix": 100.0,
            "face_detected": True,
            "roi_count": 3,
            "quality_status": "GOOD",
            "heart_rate": 72.0,
            "hrv": 38.0,
            "arousal": 0.55,
            "stress_state": "NORMAL",
            "stress_classifier_source": "wesad_rf",
            "stress_classifier_confidence": 0.72,
            "stress_classifier_raw_label": "NORMAL",
        }

    def test_good_fresh_measurements_are_preserved(self):
        result = build_evidence_context(self.base(), now_unix=101.0)
        self.assertEqual(result["signal_quality"], "GOOD")
        self.assertEqual(result["heart_rate"], 72.0)
        self.assertEqual(result["rmssd"], 38.0)

    def test_stale_measurements_are_removed(self):
        result = build_evidence_context(self.base(), now_unix=104.0)
        self.assertEqual(result["signal_quality"], "UNAVAILABLE")
        self.assertIsNone(result["heart_rate"])
        self.assertIsNone(result["rmssd"])
        self.assertEqual(result["stress_state"], "UNAVAILABLE")

    def test_missing_timestamp_is_unavailable(self):
        state = self.base()
        del state["timestamp_unix"]
        result = build_evidence_context(state, now_unix=101.0)
        self.assertEqual(result["signal_quality"], "UNAVAILABLE")
        self.assertIsNone(result["heart_rate"])

    def test_calibrating_suppresses_values(self):
        state = self.base()
        state["quality_status"] = "CALIBRATING"
        result = build_evidence_context(state, now_unix=101.0)
        self.assertIsNone(result["heart_rate"])
        self.assertEqual(result["signal_quality"], "CALIBRATING")

    def test_partial_roi_never_passes_as_good(self):
        state = self.base()
        state["roi_count"] = 2
        result = build_evidence_context(state, now_unix=101.0)
        self.assertEqual(result["signal_quality"], "WEAK_SIGNAL")
        self.assertIsNone(result["heart_rate"])

    def test_future_timestamp_is_unavailable(self):
        result = build_evidence_context(self.base(), now_unix=99.0)
        self.assertEqual(result["signal_quality"], "UNAVAILABLE")
        self.assertIsNone(result["heart_rate"])

    def test_missing_hrv_keeps_hr_but_blocks_stress_claim(self):
        state = self.base()
        state["hrv"] = None
        result = build_evidence_context(state, now_unix=101.0)
        self.assertEqual(result["heart_rate"], 72.0)
        self.assertIsNone(result["rmssd"])
        self.assertEqual(result["stress_state"], "UNAVAILABLE")

    def test_evidence_provenance_is_preserved(self):
        state = self.base()
        state.update({
            "evidence_source": "recorded_sensor_replay",
            "evidence_fixture_id": "recorded_good_sample_1",
            "replay_source_session_id": "session_test",
            "replay_source_record_index": 2,
            "replay_source_capture_timestamp": "2026-11-30T10:00:00",
            "replay_source_backend": "efficientphys_onnx",
            "replay_source_execution_provider": "CPUExecutionProvider",
        })
        result = build_evidence_context(state, now_unix=101.0)
        self.assertEqual(result["evidence_source"], "recorded_sensor_replay")
        self.assertEqual(result["evidence_fixture_id"], "recorded_good_sample_1")
        self.assertEqual(result["replay_source_session_id"], "session_test")
        self.assertEqual(result["replay_source_record_index"], 2)
        self.assertEqual(result["replay_source_backend"], "efficientphys_onnx")
        self.assertEqual(
            result["replay_source_execution_provider"],
            "CPUExecutionProvider",
        )
        self.assertEqual(
            result["replay_source_capture_timestamp"],
            "2026-11-30T10:00:00",
        )

    def test_live_camera_source_is_the_default(self):
        result = build_evidence_context(self.base(), now_unix=101.0)
        self.assertEqual(result["evidence_source"], "camera_live")
        self.assertIsNone(result["evidence_fixture_id"])

    def test_good_stress_estimate_preserves_method_and_model_probability(self):
        result = build_evidence_context(self.base(), now_unix=101.0)
        self.assertEqual(result["stress_state"], "NORMAL")
        self.assertEqual(result["stress_classifier_source"], "wesad_rf")
        self.assertEqual(result["stress_classifier_confidence"], 0.72)
        self.assertEqual(result["stress_confidence_semantics"], "raw_classifier_probability")
        self.assertTrue(result["stress_estimate_available"])

    def test_threshold_fallback_has_no_claimed_model_confidence(self):
        state = self.base()
        state["stress_classifier_source"] = "rmssd_threshold_fallback"
        state["stress_classifier_confidence"] = 0.85
        result = build_evidence_context(state, now_unix=101.0)
        self.assertEqual(result["stress_state"], "NORMAL")
        self.assertEqual(result["stress_classifier_source"], "rmssd_threshold_fallback")
        self.assertIsNone(result["stress_classifier_confidence"])
        self.assertIsNone(result["stress_confidence_semantics"])

    def test_unattributed_stress_label_is_not_exposed(self):
        state = self.base()
        state.pop("stress_classifier_source")
        result = build_evidence_context(state, now_unix=101.0)
        self.assertEqual(result["stress_state"], "UNAVAILABLE")
        self.assertFalse(result["stress_estimate_available"])

    def test_fresh_voice_tone_is_independent_of_biometric_gate(self):
        state = self.base()
        state.update({
            "valence": -0.4,
            "voice_valence_available": True,
            "voice_valence_timestamp_unix": 100.5,
            "voice_valence_source": "heuristic_pitch_energy",
            "quality_status": "WEAK_SIGNAL",
        })
        result = build_evidence_context(state, now_unix=101.0)
        self.assertEqual(result["signal_quality"], "WEAK_SIGNAL")
        self.assertIsNone(result["heart_rate"])
        self.assertEqual(result["voice_valence"], -0.4)
        self.assertTrue(result["voice_valence_available"])
        self.assertEqual(result["voice_valence_source"], "heuristic_pitch_energy")

    def test_stale_voice_tone_is_not_reused(self):
        state = self.base()
        state.update({
            "valence": 0.8,
            "voice_valence_available": True,
            "voice_valence_timestamp_unix": 90.0,
        })
        result = build_evidence_context(state, now_unix=101.0)
        self.assertIsNone(result["voice_valence"])
        self.assertFalse(result["voice_valence_available"])

    def test_malformed_roi_count_fails_closed_to_unavailable(self):
        for bad_roi in ("bad", [], float("nan"), float("inf"), -1, True):
            state = self.base()
            state["roi_count"] = bad_roi
            result = build_evidence_context(state, now_unix=101.0)
            self.assertEqual(result["signal_quality"], "UNAVAILABLE")
            self.assertEqual(result["evidence_reason"], "invalid_roi_count")
            self.assertEqual(result["roi_count"], 0)
            self.assertIsNone(result["heart_rate"])
            self.assertFalse(result["stress_estimate_available"])

    def test_missing_heart_rate_downgrade_clears_all_stress_fields(self):
        state = self.base()
        state["heart_rate"] = None
        result = build_evidence_context(state, now_unix=101.0)
        self.assertEqual(result["signal_quality"], "WEAK_SIGNAL")
        self.assertEqual(result["evidence_reason"], "heart_rate_measurement_missing")
        self.assertEqual(result["stress_state"], "UNAVAILABLE")
        self.assertFalse(result["stress_estimate_available"])
        self.assertIsNone(result["stress_classifier_source"])
        self.assertIsNone(result["stress_classifier_confidence"])
        self.assertIsNone(result["stress_classifier_raw_label"])
        self.assertIsNone(result["stress_confidence_semantics"])


if __name__ == "__main__":
    unittest.main()
