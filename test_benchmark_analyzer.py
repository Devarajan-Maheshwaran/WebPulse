import csv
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
                    "llm_response": "Your camera estimate is about 72 BPM.",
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
                        "context_dispatch_committed": True,
                        "context_messages_sent": 2,
                        "context_payload_bytes": 1200,
                        "first_audio_after_local_vad_ms": 450.0,
                        "server_turn_complete_events": 1,
                        "server_interrupted_events": 0,
                        "input_transcript_missing": False,
                        "response_transcript_missing": False,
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
            self.assertTrue(row["completed_interaction"])\n            self.assertTrue(row["experiment_valid_interaction"])
            self.assertEqual(
                row["detected_skill_after_response_started"],
                "physiology_explanation",
            )
            summary = summarize(rows)
            self.assertEqual(summary[0]["variant"], "D")
            self.assertEqual(summary[0]["interactions"], 1)
            self.assertEqual(summary[0]["completed_interactions"], 1)

    def test_incomplete_turn_cannot_inflate_success_rate(self):
        with tempfile.TemporaryDirectory() as directory:
            session_id = "session_incomplete"
            session = {
                "session_id": session_id,
                "experiment_metadata": {"variant": "A"},
                "records": [
                    {
                        "transcript": "Tell me my heart rate.",
                        "llm_response": "Your estimate is 72 BPM.",
                        "interaction_metadata": {
                            "server_turn_complete_events": 1,
                            "server_interrupted_events": 0,
                        },
                    },
                    {
                        "transcript": "Tell me my heart rate.",
                        "llm_response": "Your estimate is",
                        "interaction_metadata": {
                            "server_turn_complete_events": 0,
                            "server_interrupted_events": 1,
                            "response_transcript_missing": True,
                        },
                    },
                ],
            }
            Path(directory, f"{session_id}.json").write_text(
                json.dumps(session), encoding="utf-8"
            )
            labels_path = Path(directory, "labels.csv")
            with labels_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=["session_id", "turn_index", "success",
                                "unsupported_claim", "correct_abstention", "notes"],
                )
                writer.writeheader()
                writer.writerow({
                    "session_id": session_id, "turn_index": 1,
                    "success": "true", "unsupported_claim": "false",
                    "correct_abstention": "", "notes": "complete response",
                })
                writer.writerow({
                    "session_id": session_id, "turn_index": 2,
                    "success": "true", "unsupported_claim": "false",
                    "correct_abstention": "", "notes": "response was cut off",
                })

            rows = collect_records(directory, __import__(
                "benchmark.analyze_ablation", fromlist=["load_review_labels"]
            ).load_review_labels(labels_path))
            self.assertTrue(rows[0]["completed_interaction"])
            self.assertFalse(rows[1]["completed_interaction"])\n            self.assertFalse(rows[1]["experiment_valid_interaction"])
            self.assertIn("server_interruption_recorded", rows[1]["completion_exclusion_reason"])
            self.assertIsNone(rows[1]["success"])

            summary = summarize(rows)[0]
            self.assertEqual(summary["interactions"], 2)
            self.assertEqual(summary["completed_interactions"], 1)
            self.assertEqual(summary["excluded_incomplete_interactions"], 1)
            self.assertEqual(summary["valid_experiment_interactions"], 1)
            self.assertEqual(summary["excluded_invalid_experiment_interactions"], 0)
            self.assertEqual(summary["reviewed_interactions"], 1)
            self.assertEqual(summary["successful_interactions"], 1)
            self.assertEqual(summary["success_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
