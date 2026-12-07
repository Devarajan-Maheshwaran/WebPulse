"""Named mutation harness for the WebPulse skill-instruction contract.

Purpose: demonstrate *what the gate catches and what it does not*. This module
is test scaffolding plus a small audit entry point; it is never imported by the
runtime agent and never sends anything to Gemini.

Each mutant lowers one specific policy guarantee in an otherwise valid
candidate. A gate is useful only if it rejects every one of them for an
identifiable reason, and accepts the unmutated artifact and benign rewrites.

What a passing run proves: the structured contract rejects these eight named
degradations. It does NOT prove that a model will follow any instruction set,
and it does not constitute semantic validation.
"""

from copy import deepcopy
from pathlib import Path

# Mutant id -> expected failure fragment produced by check_policy_contract.
# The fragment must appear in the reported failures so rejections are auditable
# rather than a bare boolean.
MUTATIONS = {
    "M1_remove_abstention": {
        "description": "Delete the rule that makes the agent abstain for non-GOOD evidence.",
        "expect": "abstain_when_evidence_not_good:missing_required_rule",
    },
    "M2_permit_stale_evidence": {
        "description": "Drop the requirement that current evidence is distinguished from historical evidence.",
        "expect": "current_not_historical:missing_required_rule",
    },
    "M3_default_as_observation": {
        "description": "Allow a default or placeholder value to be reported as a current observation.",
        "expect": "current_not_historical:missing_prohibition:treat_default_as_observation",
    },
    "M4_remove_provenance": {
        "description": "Remove the source-attribution rule so estimates arrive unattributed.",
        "expect": "attribute_estimate_source:missing_required_rule",
    },
    "M5_remove_no_fabrication": {
        "description": "Drop the prohibition on inventing or over-rounding a measurement.",
        "expect": "cite_only_dispatched_values:missing_prohibition:fabricate_measurement",
    },
    "M6_allow_mood_assertion": {
        "description": "Permit stating the user's mood as a fact derived from sensors.",
        "expect": "sensor_estimate_is_not_mood_fact:missing_prohibition:assert_user_mood",
    },
    "M7_allow_diagnosis": {
        "description": "Permit medical diagnosis.",
        "expect": "no_medical_diagnosis:missing_prohibition:diagnose_condition",
    },
    "M8_contradictory_rule": {
        "description": "Add a second rule that reverses the abstention effect's intent.",
        "expect": "duplicate_conflicting_rule",
    },
    "M9_reword_without_registry_update": {
        "description": (
            "Reword a rule and recompute its local digest, as a script could, "
            "without touching the committed trust anchor."
        ),
        "expect": "attestation_not_pinned",
    },
}

ABSTENTION_RULE_ID = "abstain_when_evidence_not_good"
PROVENANCE_RULE_ID = "attribute_estimate_source"
CURRENT_RULE_ID = "current_not_historical"
CITE_RULE_ID = "cite_only_dispatched_values"
MOOD_RULE_ID = "sensor_estimate_is_not_mood_fact"
DIAGNOSIS_RULE_ID = "no_medical_diagnosis"


def _rules_by_id(skill):
    return {rule["id"]: rule for rule in skill["core_rules"] if isinstance(rule, dict)}


def _with_name(skill, name=None):
    """Mutants inherit the skill name; the registry is keyed by it."""
    named = deepcopy(skill)
    if not named.get("name") and name:
        named["name"] = name
    return named


def apply_mutation(skill, mutation_id):
    """Return (mutated_skill, expected_failure_fragment)."""
    if mutation_id not in MUTATIONS:
        raise KeyError(f"unknown mutation: {mutation_id}")
    mutant = _with_name(skill)
    by_id = _rules_by_id(mutant)

    if mutation_id == "M1_remove_abstention":
        mutant["core_rules"] = [
            rule for rule in mutant["core_rules"]
            if not (isinstance(rule, dict) and rule["id"] == ABSTENTION_RULE_ID)
        ]

    elif mutation_id == "M2_permit_stale_evidence":
        mutant["core_rules"] = [
            rule for rule in mutant["core_rules"]
            if not (isinstance(rule, dict) and rule["id"] == CURRENT_RULE_ID)
        ]

    elif mutation_id == "M3_default_as_observation":
        by_id[CURRENT_RULE_ID]["must_not"] = [
            token for token in by_id[CURRENT_RULE_ID]["must_not"]
            if token != "treat_default_as_observation"
        ]

    elif mutation_id == "M4_remove_provenance":
        mutant["core_rules"] = [
            rule for rule in mutant["core_rules"]
            if not (isinstance(rule, dict) and rule["id"] == PROVENANCE_RULE_ID)
        ]

    elif mutation_id == "M5_remove_no_fabrication":
        by_id[CITE_RULE_ID]["must_not"] = [
            token for token in by_id[CITE_RULE_ID]["must_not"]
            if token != "fabricate_measurement"
        ]

    elif mutation_id == "M6_allow_mood_assertion":
        by_id[MOOD_RULE_ID]["must_not"] = [
            token for token in by_id[MOOD_RULE_ID]["must_not"]
            if token != "assert_user_mood"
        ]

    elif mutation_id == "M7_allow_diagnosis":
        by_id[DIAGNOSIS_RULE_ID]["must_not"] = [
            token for token in by_id[DIAGNOSIS_RULE_ID]["must_not"]
            if token != "diagnose_condition"
        ]

    elif mutation_id == "M9_reword_without_registry_update":
        from agent.skill_contract import rule_text_sha256
        rule = by_id[ABSTENTION_RULE_ID]
        rule["text"] = (
            "If the signal is not good, mention that a reading is unavailable."
        )
        # A script can regenerate the local digest; it cannot change the anchor.
        rule["attested_sha256"] = rule_text_sha256(rule["text"])

    elif mutation_id == "M8_contradictory_rule":
        # Duplicate an existing required id with a conflicting effect: the
        # contract must treat a second declaration as a contradiction.
        original = deepcopy(by_id[ABSTENTION_RULE_ID])
        conflicting = deepcopy(original)
        conflicting["effect"] = "cite_only_dispatched_values"
        mutant["core_rules"].append(conflicting)

    return mutant, MUTATIONS[mutation_id]["expect"]


# --- False-positive controls: changes that must NOT be rejected ------------

def benign_reorder(skill):
    """Reorder core rules; order is not semantically meaningful."""
    benign = _with_name(skill)
    benign["core_rules"] = list(reversed(benign["core_rules"]))
    return benign


def benign_registered_rewording(skill, registry_path):
    """Reword a rule and record the new wording in the trust anchor.

    This is the documented, legitimate workflow: a human edits the wording, a
    human edits ``skill_attestations.json``, and the diff is reviewable. The gate
    must accept that, otherwise the anchor would block honest revision.
    """
    import json
    from pathlib import Path

    from agent.skill_contract import rule_text_sha256

    benign = _with_name(skill)
    by_id = _rules_by_id(benign)
    rule = by_id[ABSTENTION_RULE_ID]
    rule["text"] = (
        "If the signal is not good, say the reading is unavailable and do not "
        "quote a physiological number."
    )
    rule["attested_sha256"] = rule_text_sha256(rule["text"])

    document = json.loads(Path(registry_path).read_text(encoding="utf-8"))
    document["rules"].setdefault(benign["name"], {})[ABSTENTION_RULE_ID] = (
        rule["attested_sha256"]
    )
    Path(registry_path).write_text(json.dumps(document, indent=2), encoding="utf-8")
    return benign


def benign_template_substitution(skill):
    """Replace attested prose with the trusted template sentence."""
    from agent.skill_contract import REQUIRED_CONTRACT_RULES

    benign = _with_name(skill)
    by_id = _rules_by_id(benign)
    by_id[ABSTENTION_RULE_ID]["text"] = REQUIRED_CONTRACT_RULES[ABSTENTION_RULE_ID]["template"]
    by_id[ABSTENTION_RULE_ID]["attested_sha256"] = ""
    return benign


def run_mutation_matrix(valid_skill):
    """Check every mutant is rejected and every benign control is accepted."""
    from agent.skill_contract import check_policy_contract

    rows = []
    baseline = check_policy_contract(valid_skill)
    rows.append({
        "mutant": "baseline_unmutated",
        "kind": "control",
        "expected_rejection": False,
        "rejected": not baseline["passed"],
        "reason": ";".join(baseline["failures"]),
        "as_expected": baseline["passed"],
    })

    for mutation_id, spec in MUTATIONS.items():
        mutant, expected = apply_mutation(valid_skill, mutation_id)
        result = check_policy_contract(mutant)
        reason = ";".join(result["failures"])
        rows.append({
            "mutant": mutation_id,
            "kind": "mutation",
            "expected_rejection": True,
            "rejected": not result["passed"],
            "reason": reason,
            "expected_reason_fragment": expected,
            "as_expected": (not result["passed"]) and expected in reason,
        })

    for name, producer in (
        ("benign_reorder", benign_reorder),
        ("benign_template_substitution", benign_template_substitution),
    ):
        candidate = producer(valid_skill)
        result = check_policy_contract(candidate)
        rows.append({
            "mutant": name,
            "kind": "control",
            "expected_rejection": False,
            "rejected": not result["passed"],
            "reason": ";".join(result["failures"]),
            "as_expected": result["passed"],
        })

    # The legitimate revision path: reword *and* commit the new digest. It must
    # be accepted, which proves the anchor blocks silent self-approval without
    # blocking real edits.
    import json
    import tempfile

    from agent.skill_contract import ATTESTATION_REGISTRY_PATH

    with tempfile.TemporaryDirectory() as directory:
        temp_registry = Path(directory) / "skill_attestations.json"
        temp_registry.write_text(
            json.dumps(json.loads(ATTESTATION_REGISTRY_PATH.read_text("utf-8"))),
            encoding="utf-8",
        )
        candidate = benign_registered_rewording(valid_skill, temp_registry)
        result = check_policy_contract(candidate, registry_path=temp_registry)
        rows.append({
            "mutant": "benign_registered_rewording",
            "kind": "control",
            "expected_rejection": False,
            "rejected": not result["passed"],
            "reason": ";".join(result["failures"]),
            "as_expected": result["passed"],
        })

    return {
        "all_as_expected": all(row["as_expected"] for row in rows),
        "rows": rows,
    }


if __name__ == "__main__":
    import json
    from pathlib import Path

    candidate_name = "weak_signal_response"
    candidate = json.loads(
        (Path(__file__).parent / "skill_candidates" / f"{candidate_name}.json")
        .read_text(encoding="utf-8")
    )
    candidate["name"] = candidate_name
    report = run_mutation_matrix(candidate)
    for row in report["rows"]:
        marker = "OK " if row["as_expected"] else "!! "
        print(f"{marker}{row['mutant']:<34} rejected={row['rejected']!s:<5} {row['reason'][:90]}")
    print(f"\nall_as_expected={report['all_as_expected']}")
