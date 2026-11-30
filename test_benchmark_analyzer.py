import json
import tempfile
import unittest
from pathlib import Path

from benchmark.analyze_ablation import collect_records, summarize


class TestAblationAnalyzer(unittest.TestCase):
    def test_scenario_pairing_backend_and_routing_metadata_are_exported(self):
        with tempfile.TemporaryDirectory() as directory:
            session_id = "session_test_subject"
            session = {
                "session_id": session_id,
                "experiment_metadata": {
                    "scenario_id": "hr_good",
                    "repetition": "2",
                    "run_order": "5",
                    "prompt_version": "wellness_prompt_v1",
                    "rppg_backend": "deep",
                },
                "records": [{
                    "transcript": "Can you tell me my heart rate?",
                    "interaction_metadata": {
                        "variant": "D",
                        "context_policy": "edge_delta",
                        "skill_mode": "validated",
                        "selected_skill": "context_aware_conversation",
                        "selected_skill_source": "offline_generated_candidate",
                        "intent_skill_update_missed": True,
                        "detected_skill_after_response_started": "physiology_explanation",
                        "rppg_backend_requested": "deep",
                        "rppg_backend_actual": "efficientphys_onnx",
                        "context_messages_sent": 2,
                        "context_payload_bytes": 1200,
                        "first_audio_after_local_vad_ms": 450.0,
                        "usage_delta_since_previous_log": {
                            "promptTokenCount": 100,
                            "responseTokenCount": 20,
                            "totalTokenCount": 120,
                            "cachedContentTokenCount": None,
                        },
                    },
                }],
            }
            session_path = Path(directory) / f"{session_id}.json"
            session_path.write_text(json.dumps(session), encoding="utf-8")

            rows = collect_records(directory)
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["scenario_id"], "hr_good")
            self.assertEqual(row["repetition"], "2")
            self.assertEqual(row["run_order"], "5")
            self.assertEqual(row["rppg_backend_requested"], "deep")
            self.assertEqual(row["rppg_backend_actual"], "efficientphys_onnx")
            self.assertTrue(row["intent_skill_update_missed"])
            self.assertEqual(
                row["detected_skill_after_response_started"],
                "physiology_explanation",
            )
            summary = summarize(rows)
            self.assertEqual(summary[0]["variant"], "D")
            self.assertEqual(summary[0]["interactions"], 1)


if __name__ == "__main__":
    unittest.main()
