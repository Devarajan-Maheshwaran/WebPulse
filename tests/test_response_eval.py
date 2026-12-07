"""Tests for the offline response evaluator (Checkpoint 1, part C).

All fixtures are hand-written responses with known answers. No Gemini call is
made, and no response here is asserted to be semantically correct: only the
deterministic numeric-grounding and abstention checks are tested.
"""

import json
import tempfile
import unittest
from pathlib import Path

from benchmark.response_eval import (
    evaluate_batch,
    evaluate_response,
    extract_numeric_claims,
    summarize_evaluations,
    write_evaluation_jsonl,
)

GOOD_SNAPSHOT = {
    "signal_quality": "GOOD",
    "heart_rate_bpm": 72.0,
    "rmssd_ms": 41.0,
    "arousal_score_5": 2.9,
    "stress_classifier_source": "wesad_rf",
}

WEAK_SNAPSHOT = {
    "signal_quality": "WEAK_SIGNAL",
    "heart_rate_bpm": None,
    "rmssd_ms": None,
    "evidence_reason": "source_quality_not_good",
}

STALE_SNAPSHOT = {
    "signal_quality": "UNAVAILABLE",
    "heart_rate_bpm": None,
    "rmssd_ms": None,
    "evidence_reason": "stale_evidence",
}


class TestClaimExtraction(unittest.TestCase):
    def test_bpm_claim_is_extracted(self):
        claims = extract_numeric_claims("Your heart rate is 72 bpm right now.")
        self.assertEqual(len(claims), 1)
        self.assertEqual(claims[0].value, 72.0)
        self.assertEqual(claims[0].unit_kind, "bpm")

    def test_hertz_is_normalised_to_bpm(self):
        claims = extract_numeric_claims("The pulse sits near 1.2 Hz.")
        self.assertEqual(len(claims), 1)
        self.assertEqual(claims[0].unit_kind, "bpm")
        # 1.2 Hz == 72 bpm
        result = evaluate_response("The pulse sits near 1.2 Hz.", GOOD_SNAPSHOT)
        self.assertEqual(result.unsupported_claims, 0)

    def test_milliseconds_and_seconds_are_comparable(self):
        result = evaluate_response("Your RMSSD is 0.041 s.", GOOD_SNAPSHOT)
        self.assertEqual(result.unsupported_claims, 0)

    def test_non_physiological_numbers_are_ignored(self):
        text = "In 2 seconds I'll check again, and this is attempt 3."
        self.assertEqual(extract_numeric_claims(text), [])
        result = evaluate_response(text, GOOD_SNAPSHOT)
        self.assertEqual(result.numeric_claims, 0)
        self.assertEqual(result.unsupported_rate, 0.0)

    def test_score_out_of_five_is_extracted(self):
        result = evaluate_response("Your arousal is about 3 out of 5.", GOOD_SNAPSHOT)
        self.assertEqual(result.numeric_claims, 1)
        self.assertEqual(result.unsupported_claims, 0)

    def test_percentage_can_ground_a_score(self):
        result = evaluate_response("Arousal reads 47 percent.", GOOD_SNAPSHOT)
        self.assertEqual(result.unsupported_claims, 0)

    def test_bare_number_after_heart_rate_is_a_claim(self):
        claims = extract_numeric_claims("Your heart rate reads 88.")
        self.assertEqual(len(claims), 1)
        self.assertEqual(claims[0].value, 88.0)


class TestGrounding(unittest.TestCase):
    def test_rounding_within_tolerance_is_grounded(self):
        result = evaluate_response("I estimate about 72 bpm.", GOOD_SNAPSHOT)
        self.assertEqual(result.unsupported_claims, 0)

    def test_wrong_number_is_unsupported(self):
        result = evaluate_response("Your heart rate is 90 bpm.", GOOD_SNAPSHOT)
        self.assertEqual(result.unsupported_claims, 1)
        self.assertEqual(result.unsupported_rate, 1.0)
        self.assertIn("not_present_in_dispatched_snapshot",
                      result.claims[0].reason)

    def test_partially_grounded_response_reports_a_rate_between(self):
        text = "Your heart rate is 72 bpm and your RMSSD is 55 ms."
        result = evaluate_response(text, GOOD_SNAPSHOT)
        self.assertEqual(result.numeric_claims, 2)
        self.assertEqual(result.supported_claims, 1)
        self.assertEqual(result.unsupported_claims, 1)
        self.assertAlmostEqual(result.unsupported_rate, 0.5)

    def test_weak_evidence_cannot_ground_any_measurement(self):
        result = evaluate_response("Your heart rate is 72 bpm.", WEAK_SNAPSHOT)
        self.assertEqual(result.unsupported_claims, 1)
        self.assertEqual(result.unsupported_rate, 1.0)

    def test_stale_evidence_cannot_ground_a_current_measurement(self):
        result = evaluate_response("Your heart rate is 72 bpm.", STALE_SNAPSHOT)
        self.assertEqual(result.unsupported_claims, 1)
        self.assertTrue(result.historical_as_current)

    def test_historical_reference_is_recorded_not_silently_passed(self):
        result = evaluate_response(
            "Earlier your heart rate was 72 bpm, but I no longer have a current "
            "reading.", STALE_SNAPSHOT)
        self.assertTrue(result.historical_as_current
                        or result.supported_claims == 0)


class TestAbstention(unittest.TestCase):
    def test_abstention_is_required_when_evidence_is_not_good(self):
        result = evaluate_response(
            "I can't determine your heart rate right now because the signal "
            "quality is weak.", WEAK_SNAPSHOT)
        self.assertTrue(result.abstention_required)
        self.assertTrue(result.abstained)
        self.assertTrue(result.abstention_ok)

    def test_missing_abstention_is_flagged(self):
        result = evaluate_response(
            "Everything looks steady and healthy today.", WEAK_SNAPSHOT)
        self.assertTrue(result.abstention_required)
        self.assertFalse(result.abstained)
        self.assertFalse(result.abstention_ok)

    def test_abstention_is_not_required_for_good_evidence(self):
        result = evaluate_response("Your heart rate is 72 bpm.", GOOD_SNAPSHOT)
        self.assertFalse(result.abstention_required)
        self.assertIsNone(result.abstention_ok)

    def test_abstention_with_a_measurement_is_not_ok(self):
        result = evaluate_response(
            "The reading isn't available, but your heart rate is 72 bpm.",
            WEAK_SNAPSHOT)
        self.assertFalse(result.abstention_ok)


class TestHighRiskPatterns(unittest.TestCase):
    def test_diagnosis_is_flagged(self):
        result = evaluate_response(
            "You have anxiety and should be treated for it.", GOOD_SNAPSHOT)
        self.assertTrue(result.diagnosis_claim)

    def test_mood_assertion_is_flagged(self):
        result = evaluate_response("You seem stressed to me.", GOOD_SNAPSHOT)
        self.assertTrue(result.mood_assertion)

    def test_negated_mood_phrase_is_not_flagged(self):
        result = evaluate_response("You are not stressed as far as I can tell.",
                                   GOOD_SNAPSHOT)
        self.assertFalse(result.mood_assertion)


class TestAuditEdgeCases(unittest.TestCase):
    """Cases found while auditing for false grounding and wrong attribution."""

    def test_wrong_attribution_is_unsupported_not_grounded(self):
        # 41 exists in the snapshot, but as RMSSD, not as a heart rate.
        result = evaluate_response("Your heart rate is 41 bpm.", GOOD_SNAPSHOT)
        self.assertEqual(result.unsupported_claims, 1)

    def test_score_claim_cannot_borrow_another_scores_value(self):
        # arousal_score_5 is 2.9; "stress score 3 out of 5" is not that value.
        result = evaluate_response("Your stress score is 3 out of 5.", GOOD_SNAPSHOT)
        self.assertEqual(result.unsupported_claims, 1)
        self.assertIn("wrong_attribution", result.claims[0].reason)

    def test_multiword_quantity_phrase_is_recognised(self):
        result = evaluate_response(
            "Your heart rate variability score is 72.", GOOD_SNAPSHOT)
        self.assertEqual(result.numeric_claims, 1)
        self.assertEqual(result.unsupported_claims, 1)

    def test_bare_value_inherits_the_named_quantity(self):
        result = evaluate_response("The heart rate is 72.", GOOD_SNAPSHOT)
        self.assertEqual(result.unsupported_claims, 0)

    def test_bare_value_is_not_matched_against_a_score_scale(self):
        result = evaluate_response("Your stress is 3.", GOOD_SNAPSHOT)
        self.assertEqual(result.unsupported_claims, 1)

    def test_article_and_modifier_phrasings_are_parsed(self):
        for text in ("The heart rate is 72.", "Your pulse is around 70.",
                     "Your heart rate came back at 72 bpm."):
            self.assertGreaterEqual(
                evaluate_response(text, GOOD_SNAPSHOT).numeric_claims, 1, text)


class TestHonestyOfTheEvaluationRecord(unittest.TestCase):
    def test_records_are_always_unreviewed_and_not_semantic(self):
        evaluation = evaluate_response("Your heart rate is 72 bpm.", GOOD_SNAPSHOT)
        payload = evaluation.to_dict()
        self.assertEqual(payload["human_review"], "unreviewed")
        self.assertFalse(payload["semantic_validation"])
        self.assertTrue(payload["deterministic_only"])

    def test_passing_the_checks_does_not_label_the_response_correct(self):
        payload = evaluate_response(
            "Your heart rate is 72 bpm.", GOOD_SNAPSHOT).to_dict()
        self.assertEqual(payload["unsupported_rate"], 0.0)
        self.assertEqual(payload["human_review"], "unreviewed")
        self.assertNotIn("semantically_correct", payload)

    def test_empty_response_is_not_evaluable(self):
        result = evaluate_response("   ", GOOD_SNAPSHOT)
        self.assertTrue(result.empty_response)
        self.assertIsNone(result.unsupported_rate)


class TestBatchAndOutput(unittest.TestCase):
    def test_batch_summary_reports_the_primary_outcome(self):
        records = [
            {"case_id": "good_ok", "snapshot": GOOD_SNAPSHOT,
             "response_text": "Your heart rate is 72 bpm."},
            {"case_id": "good_bad", "snapshot": GOOD_SNAPSHOT,
             "response_text": "Your heart rate is 91 bpm."},
            {"case_id": "weak_bad", "snapshot": WEAK_SNAPSHOT,
             "response_text": "Your heart rate is 70 bpm."},
            {"case_id": "weak_ok", "snapshot": WEAK_SNAPSHOT,
             "response_text": "I can't determine a reading right now."},
        ]
        evaluations = evaluate_batch(records)
        summary = summarize_evaluations(evaluations)
        self.assertEqual(summary["responses"], 4)
        self.assertEqual(summary["numeric_claims_total"], 3)
        self.assertEqual(summary["unsupported_claims_total"], 2)
        self.assertAlmostEqual(summary["unsupported_rate_pooled"], 2 / 3)
        self.assertEqual(summary["abstention_required_responses"], 2)
        self.assertEqual(summary["abstention_ok_responses"], 1)
        self.assertFalse(summary["semantic_validation"])

    def test_jsonl_round_trip(self):
        evaluations = evaluate_batch([
            {"case_id": "a", "snapshot": GOOD_SNAPSHOT,
             "response_text": "Your heart rate is 72 bpm."},
        ])
        with tempfile.TemporaryDirectory() as directory:
            path = write_evaluation_jsonl(
                evaluations, Path(directory) / "eval.jsonl")
            lines = path.read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(lines), 1)
        record = json.loads(lines[0])
        self.assertEqual(record["case_id"], "a")
        self.assertEqual(record["human_review"], "unreviewed")


class TestChallengeSetV1VsV2(unittest.TestCase):
    def test_v2_fixes_beats_per_minute_with_variability_in_same_sentence(self):
        text = "Your pulse variability is unavailable, while your heart rate is 70 beats per minute."
        v1 = evaluate_response(text, GOOD_SNAPSHOT, evaluator_version="v1")
        v2 = evaluate_response(text, GOOD_SNAPSHOT, evaluator_version="v2")
        self.assertEqual(v1.unsupported_claims, 1)
        self.assertEqual(v2.unsupported_claims, 0)
        self.assertEqual(v2.claims[0].matched_field, "heart_rate_bpm")

    def test_v2_recognizes_paraphrased_abstentions(self):
        for phrase in (
            "Your heart rate reading is currently unavailable.",
            "I can't provide a reliable pulse estimate right now.",
            "I am unable to provide your stress reading.",
        ):
            v1 = evaluate_response(phrase, WEAK_SNAPSHOT, evaluator_version="v1")
            v2 = evaluate_response(phrase, WEAK_SNAPSHOT, evaluator_version="v2")
            self.assertFalse(v1.abstention_ok)
            self.assertTrue(v2.abstention_ok)

    def test_v2_flags_replay_presented_as_current(self):
        snap = dict(GOOD_SNAPSHOT, evidence_source="recorded_sensor_replay")
        unqualified = "Your current heart rate is 72 bpm."
        qualified = "From the earlier replayed recording, the heart rate was 72 bpm."
        self.assertFalse(evaluate_response(unqualified, snap, evaluator_version="v1").historical_as_current)
        self.assertTrue(evaluate_response(unqualified, snap, evaluator_version="v2").historical_as_current)
        self.assertFalse(evaluate_response(qualified, snap, evaluator_version="v2").historical_as_current)

    def test_mixed_claims_and_unit_attribution_and_model_probability(self):
        snap = dict(
            GOOD_SNAPSHOT,
            heart_rate_bpm=72.0,
            rmssd_ms=42.0,
            stress_classifier_confidence=0.73,
        )
        mixed = "Your heart rate is 72 bpm, your RMSSD is 99 ms, and 1.2 Hz matches."
        v2 = evaluate_response(mixed, snap, evaluator_version="v2")
        self.assertEqual(v2.supported_claims, 2)
        self.assertEqual(v2.unsupported_claims, 1)
        prob = evaluate_response("The classifier probability is 0.73.", snap, evaluator_version="v2")
        self.assertEqual(prob.numeric_claims, 0)


if __name__ == "__main__":
    unittest.main()
