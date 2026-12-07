import json
import tempfile
import unittest
from pathlib import Path

from agent.evidence_context import build_evidence_context
from benchmark.sensor_state_replay import (
    load_recorded_good_state,
    make_condition_fixture,
)


class TestSensorStateReplay(unittest.TestCase):
    def make_session(self, quality="GOOD"):
        session = {
            "session_id": "camera_capture_test",
            "experiment_metadata": {"rppg_backend": "deep"},
            "records": [{
                "timestamp_iso": "2026-11-30T10:00:00",
                "transcript": "Can you tell me my heart rate and RMSSD estimate?",
                "llm_response": "The recorded test estimate was about 72.5 BPM.",
                "heart_rate_bpm": 72.5,
                "rmssd_ms": 38.0,
                "raw_signal_summary": {
                    "signal_quality": quality,
                    "heart_rate_bpm": 72.5,
                    "rmssd_ms": 38.0,
                    "wesad_stress_label": "NORMAL",
                    "roi_coverage": "3/3",
                },
                "interaction_metadata": {
                    "answer_time_evidence_snapshot": {
                        "signal_quality": quality,
                        "heart_rate_bpm": 72.5,
                        "rmssd_ms": 38.0,
                        "roi_coverage": "3/3",
                        "evidence_timestamp_unix": 1796032800.0,
                        "evidence_age_seconds": 0.2,
                        "evidence_source": "camera_live",
                        "wesad_stress_label": "NORMAL",
                        "stress_classifier_source": "wesad_rf",
                        "stress_classifier_confidence": 0.72,
                        "stress_classifier_raw_label": "NORMAL",
                    },
                    "answer_time_raw_signal_summary": {
                        "signal_quality": quality,
                        "heart_rate_bpm": 72.5,
                        "rmssd_ms": 38.0,
                        "wesad_stress_label": "NORMAL",
                        "roi_coverage": "3/3",
                    },
                    "answer_time_arousal": 0.42,
                    "context_dispatch_committed": True,
                    "server_turn_complete_events": 1,
                    "server_generation_complete_events": 1,
                    "server_interrupted_events": 0,
                    "input_transcript_missing": False,
                    "response_transcript_missing": False,
                    "answer_time_rppg_diagnostics": {
                        "roi_count": 3,
                        "runtime_backend": "efficientphys_onnx",
                        "execution_provider": "CPUExecutionProvider",
                        "snr_db": 1.8,
                        "raw_heart_rate_bpm": 73.0,
                        "roi_hr_estimates_bpm": {
                            "forehead": 72.0,
                            "left_cheek": 73.0,
                            "right_cheek": 72.5,
                        },
                        "roi_hr_spread_bpm": 1.0,
                        "near_hr_search_limit": False,
                    },
                },
            }],
        }
        return session

    def test_all_four_fixture_conditions_map_to_expected_gate_states(self):
        expected = {
            "calibrating": "CALIBRATING",
            "weak": "WEAK_SIGNAL",
            "unavailable": "UNAVAILABLE",
        }
        for condition, status in expected.items():
            with self.subTest(condition=condition):
                state = make_condition_fixture(condition, now_unix=100.0)
                evidence = build_evidence_context(state, now_unix=100.1)
                self.assertEqual(evidence["signal_quality"], status)
                self.assertIsNone(evidence["heart_rate"])
                self.assertIsNone(evidence["rmssd"])
                self.assertEqual(
                    evidence["evidence_source"],
                    "synthetic_condition_fixture",
                )

    def test_good_replay_requires_real_recorded_good_three_roi_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.json"
            path.write_text(json.dumps(self.make_session()), encoding="utf-8")
            state = load_recorded_good_state(path, 1, now_unix=500.0)

            self.assertEqual(state["quality_status"], "GOOD")
            self.assertEqual(state["heart_rate"], 72.5)
            self.assertEqual(state["hrv"], 38.0)
            self.assertEqual(state["roi_count"], 3)
            self.assertEqual(state["backend_used"], "sensor_replay")
            self.assertEqual(state["replay_source_backend"], "efficientphys_onnx")
            self.assertEqual(state["stress_state"], "NORMAL")
            self.assertEqual(state["stress_classifier_source"], "wesad_rf")
            self.assertEqual(state["stress_classifier_confidence"], 0.72)
            self.assertEqual(state["stress_state"], "NORMAL")
            self.assertEqual(state["stress_classifier_source"], "wesad_rf")
            self.assertEqual(state["stress_classifier_confidence"], 0.72)
            self.assertEqual(state["replay_source_evidence_age_seconds"], 0.2)
            self.assertIsNone(state["execution_provider"])
            self.assertEqual(state["evidence_source"], "recorded_sensor_replay")
            self.assertEqual(state["replay_source_session_id"], "camera_capture_test")
            self.assertEqual(
                state["replay_source_capture_timestamp"],
                "2026-11-30T10:00:00+00:00",
            )

            evidence = build_evidence_context(state, now_unix=500.1)
            self.assertEqual(evidence["signal_quality"], "GOOD")
            self.assertEqual(evidence["heart_rate"], 72.5)
            self.assertEqual(evidence["evidence_source"], "recorded_sensor_replay")

    def test_replay_refreshes_timestamp_without_changing_recorded_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.json"
            path.write_text(json.dumps(self.make_session()), encoding="utf-8")
            source = load_recorded_good_state(path, 1, now_unix=100.0)

            first = make_condition_fixture(
                "good", now_unix=200.0, recorded_good_state=source
            )
            second = make_condition_fixture(
                "good", now_unix=201.0, recorded_good_state=source
            )
            self.assertEqual(first["heart_rate"], second["heart_rate"])
            self.assertEqual(first["hrv"], second["hrv"])
            self.assertEqual(first["timestamp_unix"], 200.0)
            self.assertEqual(second["timestamp_unix"], 201.0)
            self.assertEqual(first["evidence_source"], "recorded_sensor_replay")

    def test_good_replay_rejects_non_good_source_record(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.json"
            path.write_text(
                json.dumps(self.make_session(quality="WEAK_SIGNAL")),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "not GOOD"):
                load_recorded_good_state(path, 1, now_unix=100.0)

    def test_good_replay_rejects_missing_three_roi_proof(self):
        session = self.make_session()
        session["records"][0]["interaction_metadata"]["answer_time_rppg_diagnostics"]["roi_count"] = 2
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.json"
            path.write_text(json.dumps(session), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "all 3 ROIs"):
                load_recorded_good_state(path, 1, now_unix=100.0)

    def test_good_replay_rejects_incomplete_source_interaction(self):
        session = self.make_session()
        session["records"][0]["interaction_metadata"]["context_dispatch_committed"] = False
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.json"
            path.write_text(json.dumps(session), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "committed context dispatch"):
                load_recorded_good_state(path, 1, now_unix=100.0)

    def test_good_replay_rejects_stale_or_unknown_source_age(self):
        session = self.make_session()
        del session["records"][0]["interaction_metadata"][
            "answer_time_evidence_snapshot"
        ]["evidence_age_seconds"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.json"
            path.write_text(json.dumps(session), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "fresh answer-time evidence age"):
                load_recorded_good_state(path, 1, now_unix=100.0)

    def test_good_replay_rejects_non_vital_or_fragmented_transcript(self):
        session = self.make_session()
        session["records"][0]["transcript"] = "Hello Gemini."
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.json"
            path.write_text(json.dumps(session), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must clearly request"):
                load_recorded_good_state(path, 1, now_unix=100.0)

    def test_good_replay_rejects_large_roi_disagreement(self):
        session = self.make_session()
        session["records"][0]["interaction_metadata"][
            "answer_time_rppg_diagnostics"
        ]["roi_hr_spread_bpm"] = 24.0
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.json"
            path.write_text(json.dumps(session), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exceeds the engineering replay-source screen"):
                load_recorded_good_state(path, 1, now_unix=100.0)

    def test_good_replay_rejects_missing_generation_complete(self):
        session = self.make_session()
        session["records"][0]["interaction_metadata"][
            "server_generation_complete_events"
        ] = 0
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.json"
            path.write_text(json.dumps(session), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "generationComplete"):
                load_recorded_good_state(path, 1, now_unix=100.0)


class TestListingSurvivesNonSessionJson(unittest.TestCase):
    """Regression: a JSON array in sessions/ crashed the source listing."""

    def test_a_json_list_is_skipped_not_fatal(self):
        import json
        import tempfile
        from pathlib import Path as _Path

        from benchmark.sensor_state_replay import list_recorded_good_sources

        with tempfile.TemporaryDirectory() as directory:
            root = _Path(directory)
            (root / "pilot_run_order.json").write_text(
                json.dumps([{"order": 1}, {"order": 2}]), encoding="utf-8")
            (root / "notes.json").write_text('"just a string"', encoding="utf-8")
            (root / "empty.json").write_text("{}", encoding="utf-8")
            # Must return normally, with nothing eligible.
            self.assertEqual(list_recorded_good_sources(str(root)), [])

    def test_load_recorded_good_state_rejects_a_list_file(self):
        import json
        import tempfile
        from pathlib import Path as _Path

        from benchmark.sensor_state_replay import load_recorded_good_state

        with tempfile.TemporaryDirectory() as directory:
            path = _Path(directory) / "order.json"
            path.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_recorded_good_state(path, 1)


if __name__ == "__main__":
    unittest.main()
