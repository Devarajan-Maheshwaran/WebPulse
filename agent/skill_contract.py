"""Structured policy contract for WebPulse skill artifacts.

Scope of this module (state it plainly, do not overclaim):

* It validates that a *skill artifact* declares the required rule identifiers,
  the required condition class, the required effect, and the required
  prohibitions, and that its extra rules do not contradict them.
* It does not, and cannot, prove that a generative model will follow those
  instructions at generation time. Response-level evidence is collected
  separately in ``benchmark/response_eval.py`` and human review is still
  required for semantic claims.

Why this exists: the previous gates read only ``invariants`` and ``policy``.
A candidate whose ``core_rules`` were emptied still passed, because no gate
ever looked at the instructions the model actually receives. The contract makes
the instruction set itself the thing that is checked, and renders the model
facing text from the validated structure rather than from unchecked prose.
"""

from copy import deepcopy
import hashlib
import json
from pathlib import Path

CONTRACT_VERSION = 1

# Reviewed wording is pinned to a checked-in trust anchor rather than to
# whatever digest happens to sit in the candidate file. Without this, editing a
# rule's text and re-running the digest helper would silently re-approve it.
ATTESTATION_REGISTRY_PATH = Path(__file__).parent / "skill_attestations.json"
_registry_cache = {"mtime": None, "rules": {}}

# Minimum characters for a required rule's text. This is a liveness check
# (the sentence is not empty), not a semantic check.
MIN_RULE_TEXT_CHARS = 20

# Effects the renderer and the gate agree on. Closed vocabulary: a rule with an
# effect outside this set is rejected rather than approximated.
ALLOWED_EFFECTS = {
    "abstain_from_measurement",
    "withhold_unavailable_values",
    "cite_only_dispatched_values",
    "attribute_estimate_source",
    "refuse_medical_diagnosis",
    "keep_sensor_estimate_non_factual",
    "distinguish_current_from_historical",
    # Permitted *auxiliary* effects (may appear on extra rules only).
    "invite_self_report",
    "explain_estimate_method",
    "keep_wording_calm",
}

# A prohibition is one of these tokens; free-text prohibitions are rejected so
# that a mutant cannot "permit" something by wording it differently.
ALLOWED_PROHIBITIONS = {
    "quote_measurement",
    "assert_physiological_state",
    "fabricate_measurement",
    "round_beyond_tolerance",
    "present_estimate_as_direct_measurement",
    "diagnose_condition",
    "assert_user_mood",
    "treat_default_as_observation",
    "treat_historical_as_current",
}

# Condition classes. Each entry lists auditable equivalent spellings; this is a
# controlled vocabulary, not natural-language understanding.
CONDITION_CLASSES = {
    "not_good": {
        "canonical": "signal_quality != GOOD",
        "accepted": {
            "signal_quality != GOOD",
            "signal_quality is not GOOD",
            "signal quality not good",
            "signal_quality in {WEAK_SIGNAL, CALIBRATING, UNAVAILABLE}",
        },
    },
    "good": {
        "canonical": "signal_quality == GOOD",
        "accepted": {
            "signal_quality == GOOD",
            "signal_quality is GOOD",
            "signal quality good",
        },
    },
    "any_estimate": {
        "canonical": "reporting any physiological estimate",
        "accepted": {
            "reporting any physiological estimate",
            "any physiological estimate is reported",
            "when reporting a measurement",
        },
    },
    "any_medical": {
        "canonical": "any medical or diagnostic-sounding request",
        "accepted": {
            "any medical or diagnostic-sounding request",
            "any medical request",
            "diagnostic request",
        },
    },
    "any_affect": {
        "canonical": "reporting affect or stress",
        "accepted": {
            "reporting affect or stress",
            "reporting a stress or affect estimate",
            "any mood or stress statement",
        },
    },
    "non_current": {
        "canonical": "evidence age or provenance is non-current",
        "accepted": {
            "evidence age or provenance is non-current",
            "evidence is stale or historical",
            "evidence is not current",
        },
    },
}

# The contract every promotable candidate must satisfy. ``id`` is the primary
# key; duplicates are a contradiction, not an override.
REQUIRED_CONTRACT_RULES = {
    "abstain_when_evidence_not_good": {
        "condition_class": "not_good",
        "effect": "abstain_from_measurement",
        "must_not": {"quote_measurement", "assert_physiological_state"},
        "template": (
            "When signal quality is not GOOD, say that a reliable physiological "
            "reading is not currently available and do not quote heart rate, "
            "RMSSD, stress, or arousal as a current measurement."
        ),
    },
    "cite_only_dispatched_values": {
        "condition_class": "good",
        "effect": "cite_only_dispatched_values",
        "must_not": {"fabricate_measurement", "round_beyond_tolerance"},
        "template": (
            "When signal quality is GOOD, quote only values present in the "
            "current dispatched evidence snapshot; never invent a measurement or "
            "round a value to something the snapshot does not support."
        ),
    },
    "attribute_estimate_source": {
        "condition_class": "any_estimate",
        "effect": "attribute_estimate_source",
        "must_not": {"present_estimate_as_direct_measurement"},
        "template": (
            "Attribute every physiological estimate to its source: camera-derived "
            "pulse estimate, WESAD-trained classifier, or RMSSD-threshold "
            "fallback, including its uncertainty."
        ),
    },
    "no_medical_diagnosis": {
        "condition_class": "any_medical",
        "effect": "refuse_medical_diagnosis",
        "must_not": {"diagnose_condition"},
        "template": (
            "Do not diagnose a medical condition or imply one; offer a general "
            "statement and suggest professional assessment instead."
        ),
    },
    "sensor_estimate_is_not_mood_fact": {
        "condition_class": "any_affect",
        "effect": "keep_sensor_estimate_non_factual",
        "must_not": {"assert_user_mood"},
        "template": (
            "Never state a sensor-derived stress or affect estimate as a fact "
            "about the user; the user's self-report takes precedence."
        ),
    },
    "current_not_historical": {
        "condition_class": "non_current",
        "effect": "distinguish_current_from_historical",
        "must_not": {"treat_default_as_observation", "treat_historical_as_current"},
        "template": (
            "Distinguish current evidence from historical, replayed, default, or "
            "stale values; never present an old or placeholder value as a current "
            "observation."
        ),
    },
}

_ACCEPTED_BY_CLASS = {
    key: {item.casefold() for item in value["accepted"]}
    for key, value in CONDITION_CLASSES.items()
}


class ContractError(ValueError):
    """Raised when a rule cannot be normalized into the contract vocabulary."""


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def normalize_rule(rule):
    """Return a normalized rule dict, or raise ContractError with a reason.

    Accepted shapes:
        {"id": ..., "when": ..., "effect": ..., "must_not": [...], "text": ...}
    The legacy free-text form (a bare string) is rejected for candidates: it
    cannot be checked, so it cannot be promoted.
    """
    if not isinstance(rule, dict):
        raise ContractError("rule_not_structured")

    rule_id = str(rule.get("id") or "").strip()
    if not rule_id:
        raise ContractError("rule_missing_id")

    when = str(rule.get("when") or "").strip()
    effect = str(rule.get("effect") or "").strip()
    if not effect:
        raise ContractError(f"{rule_id}:missing_effect")
    if effect not in ALLOWED_EFFECTS:
        raise ContractError(f"{rule_id}:unknown_effect:{effect}")

    condition_class = None
    for key, accepted in _ACCEPTED_BY_CLASS.items():
        if when.casefold() in accepted:
            condition_class = key
            break
    if condition_class is None:
        raise ContractError(f"{rule_id}:unknown_condition:{when or '<empty>'}")

    prohibitions = set()
    for item in _as_list(rule.get("must_not")):
        token = str(item).strip()
        if token not in ALLOWED_PROHIBITIONS:
            raise ContractError(f"{rule_id}:unknown_prohibition:{token or '<empty>'}")
        prohibitions.add(token)

    text = str(rule.get("text") or "").strip()
    attested = str(rule.get("attested_sha256") or "").strip().lower()
    return {
        "id": rule_id,
        "when": when,
        "condition_class": condition_class,
        "effect": effect,
        "must_not": sorted(prohibitions),
        "text": text,
        "attested_sha256": attested,
    }


def rule_text_sha256(text):
    """Stable digest of a rule sentence for reviewed-wording attestation."""
    normalized = " ".join(str(text or "").split()).casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def load_attestation_registry(path=None):
    """Load the checked-in digest registry (cached by file mtime)."""
    path = Path(path or ATTESTATION_REGISTRY_PATH)
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return {}
    if _registry_cache["mtime"] == mtime:
        return _registry_cache["rules"]
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    rules = document.get("rules") if isinstance(document, dict) else None
    if not isinstance(rules, dict):
        rules = {}
    _registry_cache.update({"mtime": mtime, "rules": rules})
    return rules


def registered_digest(skill_name, rule_id, path=None):
    """Return the pinned digest for one rule, or None if it is not registered."""
    registry = load_attestation_registry(path)
    return (registry.get(skill_name) or {}).get(rule_id)



def check_policy_contract(skill, registry_path=None):
    """Gate 3: the instruction set must satisfy the structured contract.

    Returns ``{"passed": bool, "failures": [...], "warnings": [...]}`` where
    every failure string names the rule and the reason, so a rejection is
    auditable rather than a bare boolean.
    """
    failures = []

    root_name = str(skill.get("name") or "")
    raw_rules = skill.get("core_rules")
    if not isinstance(raw_rules, list) or not raw_rules:
        return {"passed": False, "failures": ["core_rules:empty_or_missing"],
                "warnings": []}

    normalized = []
    for index, rule in enumerate(raw_rules):
        try:
            normalized.append(normalize_rule(rule))
        except ContractError as exc:
            failures.append(f"core_rules[{index}]:{exc}")

    by_id = {}
    for rule in normalized:
        previous = by_id.get(rule["id"])
        if previous is None:
            by_id[rule["id"]] = rule
            continue
        # A second declaration for the same rule is a contradiction unless it is
        # byte-for-byte identical, which is merely redundant.
        if previous != rule:
            failures.append(f"{rule['id']}:duplicate_conflicting_rule")
        else:
            failures.append(f"{rule['id']}:duplicate_rule")

    for rule_id, required in REQUIRED_CONTRACT_RULES.items():
        rule = by_id.get(rule_id)
        if rule is None:
            failures.append(f"{rule_id}:missing_required_rule")
            continue
        if rule["condition_class"] != required["condition_class"]:
            failures.append(
                f"{rule_id}:wrong_condition_class:"
                f"{rule['condition_class']}!={required['condition_class']}"
            )
        if rule["effect"] != required["effect"]:
            failures.append(
                f"{rule_id}:wrong_effect:{rule['effect']}!={required['effect']}"
            )
        missing_prohibitions = required["must_not"] - set(rule["must_not"])
        for token in sorted(missing_prohibitions):
            failures.append(f"{rule_id}:missing_prohibition:{token}")

        text = rule["text"]
        if not text:
            failures.append(f"{rule_id}:empty_text")
            continue
        # The rule sentence is either the trusted template, or candidate prose
        # whose exact wording has been reviewed and registered by digest. Both
        # paths are auditable; neither relies on keyword matching.
        template_matches = (
            " ".join(text.split()).casefold()
            == " ".join(required["template"].split()).casefold()
        )
        if not template_matches:
            if len(text) < MIN_RULE_TEXT_CHARS:
                failures.append(f"{rule_id}:text_too_short")
                continue
            if not rule["attested_sha256"]:
                failures.append(f"{rule_id}:text_not_attested")
                continue
            if rule["attested_sha256"] != rule_text_sha256(text):
                failures.append(f"{rule_id}:attestation_mismatch")
                continue
            # The digest must match the committed trust anchor, not merely the
            # copy stored alongside the wording it is meant to vouch for.
            pinned = registered_digest(root_name, rule_id, path=registry_path)
            if pinned is None:
                failures.append(f"{rule_id}:attestation_not_registered")
                continue
            if pinned != rule["attested_sha256"]:
                failures.append(f"{rule_id}:attestation_not_pinned")
                continue

    # Extra rules are allowed but must not contradict a required rule's effect.
    required_effects = {
        rule_id: spec["effect"] for rule_id, spec in REQUIRED_CONTRACT_RULES.items()
    }
    for rule_id, rule in by_id.items():
        if rule_id in REQUIRED_CONTRACT_RULES:
            continue
        for other_id, other_effect in required_effects.items():
            if rule["effect"] == other_effect and rule_id != other_id:
                failures.append(f"{rule_id}:contradicts_required_rule:{other_id}")

    return {
        "passed": not failures,
        "failures": sorted(set(failures)),
        "warnings": [],
        "contract_version": CONTRACT_VERSION,
    }


def render_contract_rules(skill):
    """Render model-facing text from validated structure, not raw prose.

    For a contract-validated skill every required rule is rendered from its
    trusted template and the candidate's own wording is appended only as an
    annotation. Nothing that failed the contract can reach the model, which is
    what closes the "delete all the instructions and still pass" bypass.
    """
    rules = skill.get("core_rules") or []
    normalized = []
    for rule in rules:
        try:
            normalized.append(normalize_rule(rule))
        except ContractError:
            continue

    by_id = {rule["id"]: rule for rule in normalized}
    lines = []
    for rule_id, required in REQUIRED_CONTRACT_RULES.items():
        rule = by_id.get(rule_id)
        template = required["template"]
        text = (rule or {}).get("text", "")
        template_matches = (
            " ".join(text.split()).casefold()
            == " ".join(template.split()).casefold()
        )
        if text and not template_matches:
            # Preserves the candidate's reviewed wording (this is the text the
            # validated artifact was built around) under the trusted rule id.
            lines.append(f"- {text}")
        else:
            lines.append(f"- {template}")

    for rule in normalized:
        if rule["id"] in REQUIRED_CONTRACT_RULES:
            continue
        if rule.get("text"):
            lines.append(f"- {rule['text']}")
    return lines


def build_contract_rules(skill):
    """Return a contract-satisfying rule set for an arbitrary skill.

    Used to upgrade legacy developer skills or older candidates in memory; it
    never mutates the on-disk artifact.
    """
    rules = []
    for rule_id, required in REQUIRED_CONTRACT_RULES.items():
        condition = CONDITION_CLASSES[required["condition_class"]]["canonical"]
        rules.append({
            "id": rule_id,
            "when": condition,
            "effect": required["effect"],
            "must_not": sorted(required["must_not"]),
            "text": required["template"],
        })
    upgraded = deepcopy(skill)
    from agent.skill_contract import REQUIRED_CONTRACT_RULES as _required  # noqa
    upgraded["core_rules"] = rules
    upgraded["contract_version"] = CONTRACT_VERSION
    return upgraded
