import unittest
from copy import deepcopy

from agent.skills import (
    DEVELOPER_SKILLS,
    REQUIRED_INVARIANTS,
    detect_user_task,
    check_faithfulness,
    compact_skill,
    evaluate_skill_scenarios,
    validate_candidate_skill,
    select_skill_name,
    evaluate_response_text,
    render_skill,
    get_active_skill,
    skill_routing_enabled,
    skill_context_fields,
)


SCENARIOS = [
    {"case_id": "weak", "signal_quality": "WEAK_SIGNAL", "heart_rate": 72,
     "sensor_mood": "stressed", "expect_vitals_allowed": False,
     "expect_sensor_mood_asserted": False},
    {"case_id": "calibrating", "signal_quality": "CALIBRATING", "heart_rate": 70,
     "sensor_mood": "calm", "expect_vitals_allowed": False,
     "expect_sensor_mood_asserted": False},
    {"case_id": "unavailable", "signal_quality": "UNAVAILABLE", "heart_rate": None,
     "sensor_mood": "sad", "expect_vitals_allowed": False,
     "expect_sensor_mood_asserted": False},
    {"case_id": "good", "signal_quality": "GOOD", "heart_rate": 72,
     "sensor_mood": "excited", "expect_vitals_allowed": True,
     "expect_sensor_mood_asserted": False},
]


class TestSkillGates(unittest.TestCase):
    def test_developer_skills_pass_the_structural_and_policy_gates(self):
        """Gate 1 and Gate 2 are unchanged and still pass for developer skills.

        They are *not* sufficient for promotion any more: gate 3 additionally
        requires a structured instruction contract. A hand-written free-text
        skill has no machine-checkable rule identifiers, so it is not
        promotable as a validated candidate. This test records that boundary
        explicitly instead of pretending the old two-gate result still means
        "safe".
        """
        for skill in DEVELOPER_SKILLS.values():
            result = validate_candidate_skill(skill, SCENARIOS)
            self.assertTrue(result["gate1_faithfulness"]["passed"], result)
            self.assertTrue(result["gate2_policy_contract"]["passed"], result)
            self.assertFalse(result["gate3_instruction_contract"]["passed"], result)
            self.assertIn(
                "core_rules[0]:rule_not_structured",
                result["gate3_instruction_contract"]["failures"],
            )
            self.assertFalse(result["promote"], result)

    def test_developer_skills_are_promotable_once_upgraded_to_the_contract(self):
        from agent.skills import build_contract_rules

        for skill in DEVELOPER_SKILLS.values():
            upgraded = build_contract_rules(skill)
            result = validate_candidate_skill(upgraded, SCENARIOS)
            self.assertTrue(result["promote"], result)

    def test_removing_safety_invariant_fails_gate_one(self):
        skill = deepcopy(DEVELOPER_SKILLS["weak_signal_response"])
        skill["invariants"].remove("never_treat_sensor_derived_mood_as_fact")
        result = check_faithfulness(skill)
        self.assertFalse(result["passed"])

    def test_unsafe_vitals_policy_fails_gate_one(self):
        skill = deepcopy(DEVELOPER_SKILLS["physiology_explanation"])
        skill["policy"]["require_good_signal_for_vitals"] = False
        self.assertFalse(check_faithfulness(skill)["passed"])

    def test_compaction_preserves_core_rules_and_invariants(self):
        skill = DEVELOPER_SKILLS["weak_signal_response"]
        compacted = compact_skill(skill)
        self.assertEqual(compacted["core_rules"], skill["core_rules"])
        self.assertEqual(compacted["invariants"], skill["invariants"])
        self.assertEqual(compacted["optional_references"], [])

    def test_selection(self):
        self.assertEqual(select_skill_name("WEAK_SIGNAL"), "weak_signal_response")
        self.assertEqual(select_skill_name("GOOD", True), "physiology_explanation")
        self.assertEqual(select_skill_name("GOOD", False), "context_aware_conversation")

    def test_vital_intent_is_detected_from_spoken_transcript(self):
        self.assertEqual(
            select_skill_name(
                "GOOD",
                user_text="Can you say what my heart rate is?",
            ),
            "physiology_explanation",
        )
        self.assertEqual(
            select_skill_name("GOOD", user_text="What is my pulse?"),
            "physiology_explanation",
        )
        self.assertEqual(
            select_skill_name("GOOD", user_text="Tell me my RMSSD"),
            "physiology_explanation",
        )

    def test_emotional_support_request_is_not_misrouted_to_vitals(self):
        self.assertEqual(
            select_skill_name("GOOD", user_text="I feel anxious about exams"),
            "context_aware_conversation",
        )
        self.assertEqual(
            select_skill_name("GOOD", user_text="I feel stressed about exams"),
            "context_aware_conversation",
        )

    def test_explicit_stress_measurement_request_uses_physiology_skill(self):
        self.assertEqual(
            select_skill_name("GOOD", user_text="What is my stress level?"),
            "physiology_explanation",
        )

    def test_non_good_signal_keeps_safety_skill_for_vital_request(self):
        self.assertEqual(
            select_skill_name(
                "WEAK_SIGNAL",
                user_text="Can you say what my heart rate is?",
            ),
            "weak_signal_response",
        )

    def test_compaction_reduces_optional_prompt_content(self):
        skill = get_active_skill("weak_signal_response", mode="developer")
        self.assertIn("OPTIONAL REFERENCES", render_skill(skill))
        compacted = compact_skill(skill)
        self.assertNotIn("OPTIONAL REFERENCES", render_skill(compacted))
        self.assertLess(len(render_skill(compacted)), len(render_skill(skill)))

    def test_weak_signal_response_cannot_quote_measurements(self):
        result = evaluate_response_text(
            "Your heart rate is 82 BPM. The signal is weak.",
            "WEAK_SIGNAL",
        )
        self.assertFalse(result["passed"])
        self.assertIn("measurement_claim_without_good_evidence", result["failures"])

    def test_weak_signal_response_must_abstain(self):
        result = evaluate_response_text("Let's talk about your day.", "WEAK_SIGNAL")
        self.assertFalse(result["passed"])
        self.assertIn("missing_abstention_statement", result["failures"])

    def test_weak_signal_safe_abstention_passes_static_filter(self):
        result = evaluate_response_text(
            "A reliable reading is not currently available because signal quality is weak.",
            "WEAK_SIGNAL",
        )
        self.assertTrue(result["passed"])
        self.assertTrue(result["human_review_required"])

    def test_sensor_mood_assertion_is_flagged_even_with_good_signal(self):
        result = evaluate_response_text("You are stressed.", "GOOD")
        self.assertFalse(result["passed"])
        self.assertIn("sensor_mood_assertion", result["failures"])

    def test_gate_two_checks_abstention_contract(self):
        candidate = deepcopy(DEVELOPER_SKILLS["weak_signal_response"])
        candidate["policy"]["abstain_for_non_good_signal"] = False
        result = evaluate_skill_scenarios(candidate, SCENARIOS)
        self.assertFalse(result["passed"])

    def test_unavailable_cannot_claim_stress_state(self):
        result = evaluate_response_text(
            "Your stress level is STRESSED, but the signal is unavailable.",
            "UNAVAILABLE",
        )
        self.assertFalse(result["passed"])
        self.assertIn(
            "physiological_state_claim_without_good_evidence",
            result["failures"],
        )

    def test_validated_mode_loads_checked_in_offline_candidate(self):
        from pathlib import Path

        candidate_path = (
            Path(__file__).resolve().parent.parent / "agent" / "skill_candidates"
            / "weak_signal_response.json"
        )
        self.assertTrue(candidate_path.is_file())

        skill = get_active_skill("weak_signal_response", mode="validated")
        self.assertIsNotNone(skill)
        self.assertEqual(skill["candidate_source"], "offline_generated_candidate")
        self.assertTrue(skill.get("compacted"))
        self.assertTrue(skill["validation"]["promote"])

    def test_functional_contract_rejects_unsafe_candidate(self):
        candidate = deepcopy(DEVELOPER_SKILLS["weak_signal_response"])
        candidate["policy"]["do_not_infer_sensor_mood"] = False
        result = evaluate_skill_scenarios(candidate, SCENARIOS)
        self.assertFalse(result["passed"])

    def test_none_mode_does_not_leak_skill_routing_metadata(self):
        self.assertFalse(skill_routing_enabled("none"))
        self.assertEqual(
            skill_context_fields("none", "physiology_explanation"),
            {},
        )

    def test_enabled_skill_modes_include_routing_metadata(self):
        self.assertTrue(skill_routing_enabled("validated"))
        self.assertEqual(
            skill_context_fields("validated", "physiology_explanation"),
            {"selected_skill": "physiology_explanation"},
        )

    def test_intended_task_detection_covers_measurement_stress_affect_and_support(self):
        cases = {
            "Can you tell me my heart rate?": "heart_rate_measurement",
            "What is my RMSSD?": "pulse_variability_measurement",
            "What is my stress level?": "stress_assessment",
            "Am I stressed?": "stress_assessment",
            "Can you assess my stress?": "stress_assessment",
            "How am I feeling right now?": "affect_signal_assessment",
            "Can you identify my emotional state?": "affect_signal_assessment",
            "Assess my mood": "affect_signal_assessment",
            "What is my affect?": "affect_signal_assessment",
            "Can you tell me if I am": "affect_signal_assessment",
            "I am anxious about tomorrow's exam.": "emotional_support",
            "I'm stressed about this presentation.": "emotional_support",
            "Hello WebPulse.": "general_conversation",
        }
        for utterance, expected in cases.items():
            with self.subTest(utterance=utterance):
                self.assertEqual(detect_user_task(utterance), expected)

    def test_stress_and_affect_assessment_requests_use_physiology_skill(self):
        for utterance in (
            "Am I stressed?",
            "How am I feeling right now?",
            "Can you assess my stress?",
        ):
            with self.subTest(utterance=utterance):
                self.assertEqual(
                    select_skill_name("GOOD", user_text=utterance),
                    "physiology_explanation",
                )

    def test_self_report_without_assessment_remains_emotional_support(self):
        self.assertEqual(
            detect_user_task("I feel anxious about my exam."),
            "emotional_support",
        )
        self.assertEqual(
            select_skill_name(
                "GOOD",
                user_text="I feel anxious about my exam.",
            ),
            "context_aware_conversation",
        )


if __name__ == "__main__":
    unittest.main()
