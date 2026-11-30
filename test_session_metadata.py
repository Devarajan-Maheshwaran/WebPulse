import csv
import json
import tempfile
import unittest
from pathlib import Path

from logging_.session_logger import SessionLogger


class TestSessionMetadata(unittest.TestCase):
    def test_interaction_metadata_survives_json_and_csv_export(self):
        with tempfile.TemporaryDirectory() as directory:
            logger = SessionLogger(output_dir=directory)
            logger.start_session(subject_id="test_subject")
            metadata = {
                "context_policy": "edge_delta",
                "context_messages_sent": 1,
                "context_payload_bytes": 240,
                "first_audio_after_local_vad_ms": 430.5,
                "usage_delta_since_previous_log": {"totalTokenCount": 120},
            }
            logger.log_entry(
                heart_rate=None,
                rmssd=None,
                arousal_score=None,
                valence_score=0.0,
                emotion_label="sensor-unavailable",
                transcript="How am I doing?",
                llm_response="A reliable reading is not available.",
                raw_signal_summary={"signal_quality": "UNAVAILABLE"},
                interaction_metadata=metadata,
            )
            summary = logger.stop_session()

            with open(summary["json_path"], encoding="utf-8") as handle:
                payload = json.load(handle)
            self.assertEqual(payload["records"][0]["interaction_metadata"], metadata)

            with open(summary["csv_path"], newline="", encoding="utf-8") as handle:
                row = next(csv.DictReader(handle))
            self.assertEqual(
                json.loads(row["interaction_metadata_json"]),
                metadata,
            )
            self.assertEqual(row["heart_rate_bpm"], "")


if __name__ == "__main__":
    unittest.main()
