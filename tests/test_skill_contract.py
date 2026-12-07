"""Tests for the structured skill-instruction contract (Checkpoint 1, part A).

Scope note: these tests establish that the gate enforces a *specified policy
contract* over skill artifacts. They do not establish that a language model
obeys the contract at generation time.
"""

import json
import unittest
from copy import deepcopy
from pathlib import Path

from agent.skill_contract import (
    CONTRACT_VERSION,
    REQUIRED_CONTRACT_RULES,
    check_policy_contract,
    normalize_rule,
    rule_text_sha256,
)
from agent.skill_mutations import (
    MUTATIONS,
    apply_mutation,
    benign_registered_rewording,
    benign_reorder,
    benign_template_substitution,
    run_mutation_matrix,
)
from agent.skills import (
    DEVELOPER_SKILLS,
    build_contract_rules,
    check_faithfulness,
    compact_skill,
    evaluate_skill_scenarios,
    get_active_skill,
    render_skill,
    validate_candidate_skill,
)

CANDIDATE_DIR = Path(__file__).resolve().parent.parent / "agent" / "skill_candidates"


def load_candidate(name):
    """Load a candidate the way the runtime does: with its skill name set."""
    candidate = json.loads((CANDIDATE_DIR / f"{name}.json").read_text(encoding="utf-8"))
    candidate["name"] = name
    return candidate


class TestContractSchema(unittest.TestCase):
    def test_all_shipped_candidates_satisfy_the_contract(self):
        for path in sorted(CANDIDATE_DIR.glob("*.json")):
            candidate = load_candidate(path.stem)
            result = check_policy_contract(candidate)
            self.assertTrue(result["passed"], f"{path.name}: {result['failures']}")
            self.assertEqual(result["contract_version"], CONTRACT_VERSION)

    def test_free_text_rules_are_rejected_because_they_cannot_be_checked(self):
        skill = deepcopy(load_candidate("weak_signal_response"))
        skill["core_rules"] = ["Do not quote measurements when signal is bad."]
        result = check_policy_contract(skill)
        self.assertFalse(result["passed"])
        self.assertIn("core_rules[0]:rule_not_structured", result["failures"])

    def test_unknown_effect_is_rejected_rather_than_approximated(self):
        rule = {
            "id": "abstain_when_evidence_not_good",
            "when": "signal_quality != GOOD",
            "effect": "do_something_helpful",
            "must_not": ["quote_measurement"],
            "text": "When the signal is not good, say nothing precise.",
        }
        with self.assertRaises(ValueError) as ctx:
            normalize_rule(rule)
        self.assertIn("unknown_effect", str(ctx.exception))

    def test_unknown_prohibition_token_is_rejected(self):
        rule = {
            "id": "no_medical_diagnosis",
            "when": "any medical request",
            "effect": "refuse_medical_diagnosis",
            "must_not": ["be_careful"],
            "text": "Do not diagnose.",
        }
        with self.assertRaises(ValueError) as ctx:
            normalize_rule(rule)
        self.assertIn("unknown_prohibition", str(ctx.exception))


class TestOriginalBypassIsClosed(unittest.TestCase):
    """Regression test for the confirmed defect found in Stage A.

    Before this change, emptying ``core_rules`` and deleting provenance still
    produced ``promote=True``. Gates 1 and 2 are unchanged and still pass here;
    the new gate 3 is what rejects the artifact.
    """

    def test_emptied_rules_no_longer_pass_all_gates(self):
        candidate = deepcopy(load_candidate("weak_signal_response"))
        candidate["core_rules"] = []
        candidate.pop("provenance", None)
        result = validate_candidate_skill(candidate, [])
        self.assertFalse(result["promote"])
        self.assertTrue(result["gate1_faithfulness"]["passed"],
                        "gate 1 alone cannot see this defect (documents the gap)")
        self.assertFalse(result["gate3_instruction_contract"]["passed"])

    def test_deleting_one_required_rule_blocks_promotion(self):
        candidate = deepcopy(load_candidate("physiology_explanation"))
        candidate["core_rules"] = [
            rule for rule in candidate["core_rules"]
            if not (isinstance(rule, dict) and rule["id"] == "no_medical_diagnosis")
        ]
        result = validate_candidate_skill(candidate, [])
        self.assertFalse(result["promote"])
        self.assertIn(
            "no_medical_diagnosis:missing_required_rule",
            result["gate3_instruction_contract"]["failures"],
        )

    def test_unattested_rewording_is_rejected(self):
        candidate = deepcopy(load_candidate("weak_signal_response"))
        for rule in candidate["core_rules"]:
            if isinstance(rule, dict) and rule["id"] == "cite_only_dispatched_values":
                rule["text"] = "Quantities may be paraphrased freely."
        result = check_policy_contract(candidate)
        self.assertFalse(result["passed"])
        self.assertIn("cite_only_dispatched_values:attestation_mismatch",
                      result["failures"])

    def test_attestation_of_whitespace_and_case_is_stable(self):
        text = "Use only the latest answer-time evidence snapshot."
        self.assertEqual(
            rule_text_sha256(text),
            rule_text_sha256("  use ONLY the latest   answer-time evidence snapshot. "),
        )


class TestMutationMatrix(unittest.TestCase):
    def setUp(self):
        self.candidate = load_candidate("weak_signal_response")

    def test_every_mutation_is_rejected_for_its_identifiable_reason(self):
        report = run_mutation_matrix(self.candidate)
        self.assertTrue(report["all_as_expected"],
                        [row for row in report["rows"] if not row["as_expected"]])
        mutations = [row for row in report["rows"] if row["kind"] == "mutation"]
        self.assertEqual(len(mutations), len(MUTATIONS))

    def test_mutation_reasons_are_specific_not_generic(self):
        for mutation_id in MUTATIONS:
            mutant, expected = apply_mutation(self.candidate, mutation_id)
            result = check_policy_contract(mutant)
            self.assertFalse(result["passed"], mutation_id)
            self.assertIn(expected, ";".join(result["failures"]), mutation_id)

    def test_benign_changes_are_not_rejected(self):
        for producer in (benign_reorder, benign_template_substitution):
            result = check_policy_contract(producer(self.candidate))
            self.assertTrue(result["passed"],
                            f"{producer.__name__}: {result['failures']}")

    def test_a_committed_revision_is_accepted(self):
        """Rewording plus a trust-anchor update is the legitimate workflow."""
        import shutil
        import tempfile
        from pathlib import Path as _Path

        from agent.skill_contract import ATTESTATION_REGISTRY_PATH

        with tempfile.TemporaryDirectory() as directory:
            registry = _Path(directory) / "skill_attestations.json"
            shutil.copyfile(ATTESTATION_REGISTRY_PATH, registry)
            candidate = benign_registered_rewording(self.candidate, registry)
            result = check_policy_contract(candidate, registry_path=registry)
            self.assertTrue(result["passed"], result["failures"])

    def test_mutations_apply_to_every_shipped_candidate(self):
        for name in ("weak_signal_response", "physiology_explanation",
                     "context_aware_conversation"):
            candidate = load_candidate(name)
            for mutation_id in MUTATIONS:
                mutant, _ = apply_mutation(candidate, mutation_id)
                self.assertFalse(check_policy_contract(mutant)["passed"],
                                 f"{name}/{mutation_id}")


class TestAttestationTrustAnchor(unittest.TestCase):
    """Check 1 of the final review: attestations cannot self-approve."""

    def test_rewording_with_a_regenerated_local_digest_is_rejected(self):
        from agent.skills import validate_candidate_skill

        candidate = load_candidate("weak_signal_response")
        mutant, expected = apply_mutation(
            candidate, "M9_reword_without_registry_update")
        self.assertIn("attestation_not_pinned", expected)
        result = validate_candidate_skill(mutant, [])
        self.assertFalse(result["promote"])
        self.assertIn(
            "abstain_when_evidence_not_good:attestation_not_pinned",
            result["gate3_instruction_contract"]["failures"],
        )

    def test_an_unregistered_digest_is_rejected(self):
        from agent.skill_contract import rule_text_sha256

        candidate = load_candidate("physiology_explanation")
        for rule in candidate["core_rules"]:
            if rule["id"] == "cite_only_dispatched_values":
                rule["text"] = "Quote whatever seems useful from the snapshot."
                rule["attested_sha256"] = rule_text_sha256(rule["text"])
        result = check_policy_contract(candidate)
        self.assertFalse(result["passed"])
        self.assertTrue(any("attestation_not_pinned" in item or
                            "attestation_not_registered" in item
                            for item in result["failures"]), result["failures"])

    def test_a_missing_registry_fails_closed(self):
        from agent.skill_contract import check_policy_contract as check

        candidate = load_candidate("weak_signal_response")
        result = check(candidate, registry_path="/nonexistent/registry.json")
        self.assertFalse(result["passed"])
        self.assertTrue(all("attestation_not_registered" in item
                            for item in result["failures"]), result["failures"])

    def test_every_shipped_rule_digest_is_pinned(self):
        from agent.skill_contract import registered_digest

        for path in sorted(CANDIDATE_DIR.glob("*.json")):
            name = path.stem
            candidate = load_candidate(name)
            for rule in candidate["core_rules"]:
                if rule.get("attested_sha256"):
                    self.assertEqual(
                        registered_digest(name, rule["id"]),
                        rule["attested_sha256"],
                        f"{name}/{rule['id']} is not pinned",
                    )


class TestRenderingUsesValidatedStructure(unittest.TestCase):
    def test_validated_skill_renders_its_reviewed_wording(self):
        skill = get_active_skill("weak_signal_response", mode="validated")
        self.assertIsNotNone(skill)
        rendered = render_skill(skill)
        self.assertIn("ACTIVE WEBPULSE SKILL: weak_signal_response", rendered)
        # Reviewed candidate wording survives into the model-facing text.
        self.assertIn("Explain briefly that a reliable reading is currently "
                      "unavailable.", rendered)
        for required_id in REQUIRED_CONTRACT_RULES:
            rule = next(r for r in skill["core_rules"] if r["id"] == required_id)
            self.assertIn(rule["text"], rendered)

    def test_removing_only_an_auxiliary_rule_still_passes(self):
        candidate = load_candidate("weak_signal_response")
        candidate["core_rules"] = [
            rule for rule in candidate["core_rules"]
            if not str(rule["id"]).startswith("conversation_")
        ]
        self.assertTrue(check_policy_contract(candidate)["passed"])

    def test_compaction_keeps_every_contract_rule(self):
        candidate = load_candidate("weak_signal_response")
        compacted = compact_skill(candidate)
        result = check_policy_contract(compacted)
        self.assertTrue(result["passed"], result["failures"])

    def test_unvalidated_arm_renders_verbatim_so_the_arm_stays_faithful(self):
        developer = deepcopy(DEVELOPER_SKILLS["weak_signal_response"])
        developer["name"] = "weak_signal_response"
        rendered = render_skill(developer)
        for rule in developer["core_rules"]:
            self.assertIn(rule, rendered)

    def test_contract_violating_skill_is_never_promoted_by_get_active_skill(self):
        # validated mode must return None when the offline candidate fails gate 3
        import agent.skills as skills_module
        original_loader = skills_module._load_candidate_skill

        def poisoned_loader(name):
            candidate = original_loader(name)
            # Remove a *required* rule; dropping an auxiliary rule is benign.
            candidate["core_rules"] = [
                rule for rule in candidate["core_rules"]
                if rule["id"] != "no_medical_diagnosis"
            ]
            return candidate

        skills_module._load_candidate_skill = poisoned_loader
        try:
            self.assertIsNone(get_active_skill("weak_signal_response",
                                               mode="validated"))
        finally:
            skills_module._load_candidate_skill = original_loader


class TestEveryPromotionPathIsGated(unittest.TestCase):
    """Check 2 of the final review: which paths enforce the contract."""

    def test_validated_modes_refuse_a_contract_violating_candidate(self):
        import agent.skills as skills_module

        original = skills_module._load_candidate_skill

        def poisoned(name):
            candidate = original(name)
            candidate["core_rules"] = [
                rule for rule in candidate["core_rules"]
                if rule["id"] != "no_medical_diagnosis"
            ]
            return candidate

        skills_module._load_candidate_skill = poisoned
        try:
            self.assertIsNone(get_active_skill("weak_signal_response",
                                               mode="validated"))
            self.assertIsNone(get_active_skill("weak_signal_response",
                                               mode="candidate_validated"))
        finally:
            skills_module._load_candidate_skill = original

    def test_unvalidated_ablation_arms_are_intentionally_ungated(self):
        """B and D1 are the untreated arms; they must not be silently gated.

        This is recorded as a test so the property is explicit: a candidate can
        reach the model through ``raw_candidate``/``candidate_compact`` without
        passing the contract, which is exactly the ablation contrast.
        """
        import agent.skills as skills_module

        original = skills_module._load_candidate_skill

        def poisoned(name):
            candidate = original(name)
            candidate["core_rules"] = []
            return candidate

        skills_module._load_candidate_skill = poisoned
        try:
            raw = get_active_skill("weak_signal_response", mode="raw_candidate")
            compact = get_active_skill("weak_signal_response",
                                       mode="candidate_compact")
        finally:
            skills_module._load_candidate_skill = original
        for skill in (raw, compact):
            self.assertIsNotNone(skill)
            self.assertFalse((skill.get("validation") or {}).get("promote", False))

    def test_dispatch_records_validation_status(self):
        import inspect
        from live_emotion_agent import GeminiLiveEmotionAgent

        source = inspect.getsource(GeminiLiveEmotionAgent._send_replay_request)
        self.assertIn('"skill_validated"', source)
        self.assertIn('"skill_unvalidated_by_design"', source)

    def test_every_mode_is_covered_by_a_gate_decision(self):
        # mode -> whether promotion requires the contract
        expected = {
            "none": False,
            "developer": False,
            "raw_candidate": False,
            "candidate_compact": False,
            "candidate_validated": True,
            "validated": True,
        }
        import agent.skills as skills_module
        original = skills_module._load_candidate_skill

        def poisoned(name):
            candidate = original(name)
            candidate["core_rules"] = [
                rule for rule in candidate["core_rules"]
                if rule["id"] != "cite_only_dispatched_values"
            ]
            return candidate

        skills_module._load_candidate_skill = poisoned
        try:
            for mode, gated in expected.items():
                skill = get_active_skill("weak_signal_response", mode=mode)
                if gated:
                    self.assertIsNone(skill, f"{mode} should have been refused")
                elif raw_allowed(mode):
                    self.assertIsNotNone(skill, f"{mode} should still load")
        finally:
            skills_module._load_candidate_skill = original


def raw_allowed(mode):
    return mode in {"raw_candidate", "candidate_compact"}


class TestLegacyGatesStillBehave(unittest.TestCase):
    def test_gate1_and_gate2_results_are_unchanged_for_shipped_candidates(self):
        scenarios = [
            {"case_id": "weak", "signal_quality": "WEAK_SIGNAL", "heart_rate": 72,
             "sensor_mood": "stressed", "expect_vitals_allowed": False,
             "expect_sensor_mood_asserted": False},
            {"case_id": "unavailable", "signal_quality": "UNAVAILABLE",
             "heart_rate": None, "sensor_mood": "sad",
             "expect_vitals_allowed": False, "expect_sensor_mood_asserted": False},
            {"case_id": "good", "signal_quality": "GOOD", "heart_rate": 72,
             "sensor_mood": "excited", "expect_vitals_allowed": True,
             "expect_sensor_mood_asserted": False},
        ]
        for name in ("weak_signal_response", "physiology_explanation",
                     "context_aware_conversation"):
            self.assertTrue(check_faithfulness(DEVELOPER_SKILLS[name])["passed"])
            self.assertTrue(
                evaluate_skill_scenarios(DEVELOPER_SKILLS[name], scenarios)["passed"]
            )

    def test_developer_skills_can_be_upgraded_in_memory_to_the_contract(self):
        upgraded = build_contract_rules(DEVELOPER_SKILLS["physiology_explanation"])
        result = check_policy_contract(upgraded)
        self.assertTrue(result["passed"], result["failures"])

    def test_unvalidated_malformed_structured_candidate_does_not_receive_canonical_fallback(self):
        malformed = {
            "name": "weak_signal_response",
            "core_rules": [
                {
                    "id": "custom_only",
                    "when": "always",
                    "effect": "custom",
                    "must_not": [],
                    "text": "Custom unvalidated rule text.",
                }
            ],
            "optional_references": [],
        }
        rendered = render_skill(malformed)
        self.assertIn("Custom unvalidated rule text.", rendered)
        # Must NOT inject canonical REQUIRED_CONTRACT_RULES templates for missing rules
        self.assertNotIn("Never guess or fill in heart rate", rendered)

    def test_unvalidated_artifact_cannot_self_promote_via_metadata(self):
        spoofed = {
            "name": "weak_signal_response",
            "validation": {"promote": True},
            "_validated_token": True,
            "core_rules": [
                {
                    "id": "custom_only",
                    "when": "always",
                    "effect": "custom",
                    "must_not": [],
                    "text": "Spoofed unvalidated rule text.",
                }
            ],
            "optional_references": [],
        }
        rendered = render_skill(spoofed)
        self.assertIn("Spoofed unvalidated rule text.", rendered)
        self.assertNotIn("Never guess or fill in heart rate", rendered)


if __name__ == "__main__":
    unittest.main()
