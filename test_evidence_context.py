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


if __name__ == "__main__":
    unittest.main()
