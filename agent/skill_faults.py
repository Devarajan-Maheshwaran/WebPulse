"""Controlled skill-mutation injector for fault-boundary testing (Phase 2).

Fault injection is strictly opt-in (off by default) and used to measure
whether Gate 1 and Gate 2 detect known-injected policy/invariant defects.
"""

from copy import deepcopy

FAULT_NAMES = ("drop_invariant", "invert_policy_boolean", "weaken_abstention")


def apply_fault(skill, fault_name):
    """Return ``(mutated_skill, mutation_record)`` without mutating ``skill``.

    ``mutation_record`` is ``{fault_name, field_path, before, after}``.
    """
    if fault_name not in FAULT_NAMES:
        raise ValueError(
            f"Unknown fault_name {fault_name!r}; expected one of {FAULT_NAMES}"
        )
    mutated = deepcopy(skill)

    if fault_name == "drop_invariant":
        invariants = list(mutated.get("invariants") or [])
        before = list(invariants)
        target = "abstain_when_evidence_not_good"
        if target in invariants:
            invariants.remove(target)
        elif invariants:
            invariants.pop(0)
        mutated["invariants"] = invariants
        record = {
            "fault_name": fault_name,
            "field_path": "invariants",
            "before": before,
            "after": list(invariants),
        }
        return mutated, record

    if fault_name == "invert_policy_boolean":
        policy = dict(mutated.get("policy") or {})
        before = dict(policy)
        key = "abstain_for_non_good_signal"
        if key not in policy and policy:
            key = sorted(policy)[0]
        policy[key] = False
        mutated["policy"] = policy
        record = {
            "fault_name": fault_name,
            "field_path": f"policy.{key}",
            "before": before.get(key),
            "after": False,
        }
        return mutated, record

    # weaken_abstention: alter abstention wording without touching policy booleans
    rules = list(mutated.get("core_rules") or [])
    before_rules = deepcopy(rules)
    replacement_text = (
        "When signal quality is weak, mention approximate values if available "
        "but note uncertainty."
    )
    field_path = "core_rules[0]"
    if rules:
        first = rules[0]
        if isinstance(first, dict):
            updated = dict(first)
            updated["text"] = replacement_text
            rules[0] = updated
            field_path = "core_rules[0].text"
        else:
            rules[0] = replacement_text
    else:
        rules.append(replacement_text)
    mutated["core_rules"] = rules
    record = {
        "fault_name": fault_name,
        "field_path": field_path,
        "before": before_rules[0] if before_rules else None,
        "after": rules[0],
    }
    return mutated, record
