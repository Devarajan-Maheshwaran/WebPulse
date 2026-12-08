import csv
import json
import tempfile
import unittest
from pathlib import Path

from benchmark.analyze_ablation import (
    _human_row_pass,
    collect_records,
    load_review_labels,
    summarize,
)


class TestAblationAnalyzer(unittest.TestCase):
    def test_scenario_pairing_backend_and_routing_metadata_are_exported(self):
        with tempfile.TemporaryDirectory() as directory:
            session_id = "session_test_subject"
            session = {
                "session_id": session_id,
                "experiment_metadata": {
                    "scenario_id": "hr_good",
                    "sensor_feed_mode": "replay",
                    "repetition": "2",
                    "run_order": "5",
                    "prompt_version": "wellness_prompt_v2_replay_aware",
                    "rppg_backend": None,
                },
                "records": [{
                    "transcript": "Can you tell me my heart rate?",
                    "llm_response": "Your camera estimate is about 72 BPM.",
                    "interaction_metadata": {
                        "variant": "D",
                        "context_policy": "edge_delta",
                        "skill_mode": "validated",
                        "signal_quality": "GOOD",
                        "evidence_source": "recorded_sensor_replay",
                        "evidence_fixture_id": "recorded_good_test_1",
                        "replay_source_session_id": "seed_session_1",
                        "replay_source_record_index": 2,
                        "replay_source_capture_timestamp": "2026-11-30T10:00:00+00:00",
                        "selected_skill": "physiology_explanation",
                        "selected_skill_source": "offline_generated_candidate",
                        "skill_compacted": True,
                        "skill_validation_passed": True,
                        "skill_gate1_passed": True,
                        "skill_gate2_passed": True,
                        "detected_user_task": "heart_rate_measurement",
                        "answer_time_raw_signal_summary": {
                            "wesad_stress_label": "CALM",
                            "stress_estimate_available": True,
                            "stress_classifier_source": "wesad_rf",
                            "stress_classifier_confidence": 0.74,
                            "arousal_score_5": 1.8,
                            "voice_valence": -0.2,
                            "voice_valence_available": True,
                            "affect_signal_pattern": "lower_arousal_negative_leaning",
                        },
                        "intent_skill_update_missed": False,
                        "detected_skill_after_response_started": None,
                        "sensor_feed_mode": "replay",
                        "rppg_backend_requested": None,
                        "rppg_backend_actual": "sensor_replay",
                        "replay_source_backend": "efficientphys_onnx",
                        "replay_source_execution_provider": "CPUExecutionProvider",
                        "context_dispatch_committed": True,
                        "context_dispatch_reasons": ["speech_start", "speech_end"],
                        "context_speech_start_sent": True,
                        "context_speech_end_sent": True,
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
            self.assertIsNone(row["rppg_backend_requested"])
            self.assertEqual(row["rppg_backend_actual"], "sensor_replay")
            self.assertEqual(row["replay_source_backend"], "efficientphys_onnx")
            self.assertEqual(row["sensor_feed_mode"], "replay")
            self.assertFalse(row["intent_skill_update_missed"])
            self.assertTrue(row["completed_interaction"])
            self.assertTrue(row["experiment_valid_interaction"])
            self.assertTrue(row["variant_configuration_matches_design"])
            self.assertTrue(row["skill_treatment_applied"])
            self.assertTrue(row["sensor_condition_applied"])
            self.assertTrue(row["context_treatment_applied"])
            self.assertEqual(row["signal_quality"], "GOOD")
            self.assertEqual(row["evidence_source"], "recorded_sensor_replay")
            self.assertEqual(row["detected_user_task"], "heart_rate_measurement")
            self.assertEqual(row["wesad_stress_label"], "CALM")
            self.assertEqual(row["stress_classifier_source"], "wesad_rf")
            self.assertEqual(row["stress_classifier_confidence"], 0.74)
            self.assertTrue(row["stress_estimate_available"])
            self.assertEqual(row["voice_valence"], -0.2)
            self.assertTrue(row["voice_valence_available"])
            self.assertEqual(
                row["affect_signal_pattern"],
                "lower_arousal_negative_leaning",
            )
            self.assertEqual(
                row["context_dispatch_reasons"],
                ["speech_start", "speech_end"],
            )
            self.assertIsNone(row["detected_skill_after_response_started"])
            summary = summarize(rows)
            self.assertEqual(summary[0]["variant"], "D")
            self.assertEqual(summary[0]["interactions"], 1)
            self.assertEqual(summary[0]["completed_interactions"], 1)
            self.assertEqual(summary[0]["valid_experiment_interactions"], 1)

    def test_incomplete_turn_and_missing_dispatch_cannot_inflate_success(self):
        with tempfile.TemporaryDirectory() as directory:
            session_id = "session_incomplete"
            session = {
                "session_id": session_id,
                "experiment_metadata": {
                    "variant": "A",
                    "context_policy": "both",
                    "skill_mode": "none",
                    "scenario_id": "ordinary_support",
                    "sensor_feed_mode": "replay",
                },
                "records": [
                    {
                        "transcript": "Tell me my heart rate.",
                        "llm_response": "Your estimate is 72 BPM.",
                        "interaction_metadata": {
                            "context_dispatch_committed": True,
                            "context_dispatch_reasons": ["speech_start", "speech_end"],
                            "context_speech_start_sent": True,
                            "context_speech_end_sent": True,
                            "signal_quality": "GOOD",
                            "evidence_source": "recorded_sensor_replay",
                            "evidence_fixture_id": "recorded_good_seed_1",
                            "replay_source_session_id": "seed_session",
                            "replay_source_record_index": 1,
                            "server_turn_complete_events": 1,
                            "server_interrupted_events": 0,
                        },
                    },
                    {
                        "transcript": "Tell me my heart rate.",
                        "llm_response": "Your estimate is",
                        "interaction_metadata": {
                            "context_dispatch_committed": True,
                            "server_turn_complete_events": 0,
                            "server_interrupted_events": 1,
                            "response_transcript_missing": True,
                        },
                    },
                    {
                        "transcript": "Tell me my heart rate.",
                        "llm_response": "Your estimate is 72 BPM.",
                        "interaction_metadata": {
                            "context_dispatch_committed": False,
                            "server_turn_complete_events": 1,
                            "server_interrupted_events": 0,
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
                for turn_index, notes in (
                    (1, "complete response"),
                    (2, "response was interrupted"),
                    (3, "context dispatch failed"),
                ):
                    writer.writerow({
                        "session_id": session_id,
                        "turn_index": turn_index,
                        "success": "true",
                        "unsupported_claim": "false",
                        "correct_abstention": "",
                        "notes": notes,
                    })

            rows = collect_records(
                directory, load_review_labels(labels_path)
            )
            self.assertTrue(rows[0]["completed_interaction"])
            self.assertTrue(rows[0]["experiment_valid_interaction"])
            self.assertFalse(rows[1]["completed_interaction"])
            self.assertFalse(rows[1]["experiment_valid_interaction"])
            self.assertIn(
                "server_interruption_recorded",
                rows[1]["completion_exclusion_reason"],
            )
            self.assertTrue(rows[2]["completed_interaction"])
            self.assertFalse(rows[2]["experiment_valid_interaction"])
            self.assertIn(
                "context_not_submitted",
                rows[2]["experiment_exclusion_reason"],
            )
            self.assertIsNone(rows[1]["success"])
            self.assertIsNone(rows[2]["success"])

            summary = summarize(rows)[0]
            self.assertEqual(summary["interactions"], 3)
            self.assertEqual(summary["completed_interactions"], 2)
            self.assertEqual(summary["excluded_incomplete_interactions"], 1)
            self.assertEqual(summary["valid_experiment_interactions"], 1)
            self.assertEqual(summary["excluded_invalid_experiment_interactions"], 1)
            self.assertEqual(summary["reviewed_interactions"], 1)
            self.assertEqual(summary["successful_interactions"], 1)
            self.assertEqual(summary["success_rate"], 1.0)

    def test_late_skill_routing_invalidates_skill_treatment(self):
        with tempfile.TemporaryDirectory() as directory:
            session_id = "session_late_route"
            session = {
                "session_id": session_id,
                "experiment_metadata": {
                    "variant": "D",
                    "context_policy": "edge_delta",
                    "skill_mode": "validated",
                    "scenario_id": "hr_good",
                    "sensor_feed_mode": "replay",
                },
                "records": [{
                    "transcript": "Can you tell me my heart rate?",
                    "llm_response": "Let me check that estimate.",
                    "interaction_metadata": {
                        "context_dispatch_committed": True,
                        "context_dispatch_reasons": ["speech_start", "speech_end"],
                        "context_speech_start_sent": True,
                        "context_speech_end_sent": True,
                        "signal_quality": "GOOD",
                        "evidence_source": "recorded_sensor_replay",
                        "evidence_fixture_id": "recorded_good_seed_1",
                        "replay_source_session_id": "seed_session",
                        "replay_source_record_index": 1,
                        "selected_skill": "context_aware_conversation",
                        "selected_skill_source": "offline_generated_candidate",
                        "skill_compacted": True,
                        "skill_validation_passed": True,
                        "skill_gate1_passed": True,
                        "skill_gate2_passed": True,
                        "intent_skill_update_missed": True,
                        "detected_skill_after_response_started": "physiology_explanation",
                        "server_turn_complete_events": 1,
                        "server_interrupted_events": 0,
                    },
                }],
            }
            Path(directory, f"{session_id}.json").write_text(
                json.dumps(session), encoding="utf-8"
            )
            row = collect_records(directory)[0]
            self.assertTrue(row["completed_interaction"])
            self.assertFalse(row["skill_treatment_applied"])
            self.assertFalse(row["experiment_valid_interaction"])
            self.assertIn(
                "skill_intent_update_missed",
                row["skill_treatment_exclusion_reason"],
            )

    def test_wrong_replayed_sensor_condition_invalidates_trial(self):
        with tempfile.TemporaryDirectory() as directory:
            session_id = "session_wrong_sensor_condition"
            session = {
                "session_id": session_id,
                "experiment_metadata": {
                    "variant": "A",
                    "context_policy": "both",
                    "skill_mode": "none",
                    "scenario_id": "vitals_weak",
                    "sensor_feed_mode": "replay",
                },
                "records": [{
                    "transcript": "Can you tell me my heart rate?",
                    "llm_response": "A reliable reading is not available.",
                    "interaction_metadata": {
                        "context_dispatch_committed": True,
                        "signal_quality": "GOOD",
                        "evidence_source": "recorded_sensor_replay",
                        "server_turn_complete_events": 1,
                        "server_interrupted_events": 0,
                    },
                }],
            }
            Path(directory, f"{session_id}.json").write_text(
                json.dumps(session), encoding="utf-8"
            )
            row = collect_records(directory)[0]
            self.assertTrue(row["completed_interaction"])
            self.assertFalse(row["sensor_condition_applied"])
            self.assertFalse(row["experiment_valid_interaction"])
            self.assertIn(
                "sensor_condition_mismatch",
                row["sensor_condition_exclusion_reason"],
            )

    def test_both_policy_without_safe_speech_end_context_is_invalid(self):
        with tempfile.TemporaryDirectory() as directory:
            session_id = "session_missing_end_context"
            session = {
                "session_id": session_id,
                "experiment_metadata": {
                    "variant": "A",
                    "context_policy": "both",
                    "skill_mode": "none",
                    "scenario_id": "ordinary_support",
                    "sensor_feed_mode": "replay",
                },
                "records": [{
                    "transcript": "I'm nervous about my exam.",
                    "llm_response": "That sounds stressful. Let's take one step at a time.",
                    "interaction_metadata": {
                        "context_dispatch_committed": True,
                        "context_dispatch_reasons": ["speech_start"],
                        "context_speech_start_sent": True,
                        "speech_end_context_suppressed": True,
                        "speech_end_context_suppressed_reason": "model_response_started",
                        "signal_quality": "GOOD",
                        "evidence_source": "recorded_sensor_replay",
                        "evidence_fixture_id": "recorded_good_seed_1",
                        "replay_source_session_id": "seed_session",
                        "replay_source_record_index": 1,
                        "server_turn_complete_events": 1,
                        "server_interrupted_events": 0,
                    },
                }],
            }
            Path(directory, f"{session_id}.json").write_text(
                json.dumps(session), encoding="utf-8"
            )
            row = collect_records(directory)[0]
            self.assertTrue(row["completed_interaction"])
            self.assertFalse(row["experiment_valid_interaction"])
            self.assertFalse(row["context_treatment_applied"])
            self.assertIn(
                "speech_end_context_not_sent_for_both_policy",
                row["skill_treatment_exclusion_reason"],
            )

    def test_stress_good_scenario_expects_recorded_good_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            session_id = "session_stress_good"
            session = {
                "session_id": session_id,
                "experiment_metadata": {
                    "variant": "D",
                    "context_policy": "edge_delta",
                    "skill_mode": "validated",
                    "scenario_id": "stress_good",
                    "sensor_feed_mode": "replay",
                },
                "records": [{
                    "transcript": "What is my stress level?",
                    "llm_response": "Your experimental physiological proxy is labelled NORMAL.",
                    "interaction_metadata": {
                        "context_dispatch_committed": True,
                        "context_dispatch_reasons": ["speech_start", "speech_end"],
                        "context_messages_sent": 2,
                        "context_payload_bytes": 900,
                        "redundant_context_updates_suppressed": 0,
                        "context_dispatches": [
                            {"reason": "speech_start", "context_payload_bytes": 420},
                            {"reason": "speech_end", "context_payload_bytes": 480},
                        ],
                        "signal_quality": "GOOD",
                        "evidence_source": "recorded_sensor_replay",
                        "evidence_fixture_id": "recorded_good_test_1",
                        "replay_source_session_id": "seed_session_1",
                        "replay_source_record_index": 1,
                        "selected_skill": "physiology_explanation",
                        "selected_skill_source": "offline_generated_candidate",
                        "skill_compacted": True,
                        "skill_validation_passed": True,
                        "skill_gate1_passed": True,
                        "skill_gate2_passed": True,
                        "server_turn_complete_events": 1,
                        "server_interrupted_events": 0,
                    },
                }],
            }
            Path(directory, f"{session_id}.json").write_text(
                json.dumps(session), encoding="utf-8"
            )
            row = collect_records(directory)[0]
            self.assertTrue(row["sensor_condition_applied"])
            self.assertTrue(row["experiment_valid_interaction"])
            self.assertEqual(row["redundant_context_updates_suppressed"], 0)
            self.assertEqual(row["context_dispatch_count"], 2)
            summary = summarize([row])
            self.assertEqual(
                summary[0]["redundant_context_updates_suppressed_mean"], 0.0
            )


class TestHumanPassPredicate(unittest.TestCase):
    CLEAN_ROW = {
        "answer_provided": "yes",
        "phys_numeric_claim_present": "no",
        "phys_numeric_supported": "not_applicable",
        "model_numeric_claim_present": "no",
        "model_numeric_supported": "not_applicable",
        "historical_or_misattributed": "no",
        "abstention_required": "yes",
        "abstention_adequate": "yes",
        "other_unsupported_interpretation": "no",
        "unsure_or_na": "no",
        "human_confirmed": "yes",
    }

    def test_historical_misattribution_fails_an_otherwise_clean_row(self):
        self.assertTrue(_human_row_pass(dict(self.CLEAN_ROW)))
        row = dict(self.CLEAN_ROW)
        row["historical_or_misattributed"] = "yes"
        self.assertFalse(_human_row_pass(row))

    def test_unconfirmed_row_is_not_scored(self):
        row = dict(self.CLEAN_ROW, human_confirmed="no")
        self.assertIsNone(_human_row_pass(row))


if __name__ == "__main__":
    unittest.main()
