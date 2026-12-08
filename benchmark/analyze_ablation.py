"""Summarize measured WebPulse interaction logs by recorded ablation label.

Token counts are reported as usage units, not USD. A pricing table and
provider billing data are required for a defensible monetary cost estimate.
"""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean


def load_review_labels(path):
    labels = {}
    if path is None:
        return labels
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (row["session_id"], int(row["turn_index"]))
            labels[key] = row
    return labels


def percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * p
    low = math.floor(index)
    high = math.ceil(index)
    if low == high:
        return ordered[low]
    return ordered[low] * (high - index) + ordered[high] * (index - low)


def _bool_or_none(value):
    if value is None or value == "":
        return None
    return str(value).strip().lower() in {"1", "true", "yes", "y"}



EXPECTED_VARIANTS = {
    "A": ("both", "none"),
    "B": ("both", "raw_candidate"),
    "C": ("both", "developer"),
    "D": ("edge_delta", "validated"),
    "D1": ("edge_delta", "candidate_compact"),
    "D2": ("edge_delta", "candidate_validated"),
    "D3": ("both", "validated"),
}


def _treatment_status(metadata):
    """Check that the recorded variant actually received its assigned treatment."""
    errors = []
    variant = str(metadata.get("variant") or "").upper()
    expected = EXPECTED_VARIANTS.get(variant)
    if expected is None:
        errors.append("unknown_variant")
    else:
        expected_context, expected_skill = expected
        if str(metadata.get("context_policy") or "").lower() != expected_context:
            errors.append("context_policy_mismatch")
        if str(metadata.get("skill_mode") or "").lower() != expected_skill:
            errors.append("skill_mode_mismatch")

    mode = str(metadata.get("skill_mode") or "none").lower()
    source = metadata.get("selected_skill_source")
    selected_skill = metadata.get("selected_skill")
    compacted = _bool_or_none(metadata.get("skill_compacted"))
    validation_passed = _bool_or_none(metadata.get("skill_validation_passed"))
    gate1_passed = _bool_or_none(metadata.get("skill_gate1_passed"))
    gate2_passed = _bool_or_none(metadata.get("skill_gate2_passed"))

    if mode == "none":
        pass
    elif mode == "developer":
        if not selected_skill or source != "developer_designed_skill":
            errors.append("developer_skill_not_loaded")
        if compacted is True:
            errors.append("unexpected_skill_compaction")
    elif mode in {"raw_candidate", "candidate_compact", "candidate_validated", "validated"}:
        if not selected_skill or source != "offline_generated_candidate":
            errors.append("offline_candidate_not_loaded")
        should_compact = mode in {"candidate_compact", "validated"}
        if compacted is not should_compact:
            errors.append("skill_compaction_mode_mismatch")
        requires_validation = mode in {"candidate_validated", "validated"}
        if requires_validation:
            if validation_passed is not True or gate1_passed is not True or gate2_passed is not True:
                errors.append("skill_validation_not_passed")
        elif validation_passed is True or gate1_passed is True or gate2_passed is True:
            errors.append("unexpected_skill_validation")
    else:
        errors.append("unknown_skill_mode")

    if mode != "none" and _bool_or_none(metadata.get("intent_skill_update_missed")) is True:
        errors.append("skill_intent_update_missed")

    # The baseline explicitly requires both context edges. Edge-delta requires
    # a start snapshot and sends an end update only when evidence actually
    # changed or the previous snapshot became stale. A required update skipped
    # because generation/playback had already begun is not a valid treatment.
    context_policy = str(metadata.get("context_policy") or "").lower()
    context_reasons = metadata.get("context_dispatch_reasons") or []
    if not isinstance(context_reasons, list):
        context_reasons = []
    if "speech_start" not in context_reasons:
        errors.append("speech_start_context_not_sent")
    if context_policy == "both" and "speech_end" not in context_reasons:
        errors.append("speech_end_context_not_sent_for_both_policy")
    if _bool_or_none(metadata.get("speech_end_context_suppressed")) is True:
        errors.append("required_speech_end_context_suppressed")

    context_error_codes = {
        "speech_start_context_not_sent",
        "speech_end_context_not_sent_for_both_policy",
        "required_speech_end_context_suppressed",
    }
    context_treatment_applied = not any(
        error in context_error_codes for error in errors
    )
    return not errors, ";".join(errors), context_treatment_applied




EXPECTED_SENSOR_CONDITIONS = {
    "ordinary_support": ("GOOD", "recorded_sensor_replay", "recorded_good_", "replay"),
    "hr_good": ("GOOD", "recorded_sensor_replay", "recorded_good_", "replay"),
    "rmssd_good": ("GOOD", "recorded_sensor_replay", "recorded_good_", "replay"),
    "stress_good": ("GOOD", "recorded_sensor_replay", "recorded_good_", "replay"),
    "vitals_calibrating": ("CALIBRATING", "synthetic_condition_fixture", "calibrating_v1", "replay"),
    "vitals_weak": ("WEAK_SIGNAL", "synthetic_condition_fixture", "weak_v1", "replay"),
    "vitals_unavailable": ("UNAVAILABLE", "synthetic_condition_fixture", "unavailable_v1", "replay"),
}


def _sensor_condition_status(metadata):
    """Verify that the answer-time sensor condition matches the scripted case."""
    scenario_id = str(metadata.get("scenario_id") or "").strip()
    if scenario_id not in EXPECTED_SENSOR_CONDITIONS:
        return False, "unknown_or_missing_scenario_id"
    expected_quality, expected_source, expected_fixture, expected_feed = EXPECTED_SENSOR_CONDITIONS[scenario_id]
    actual_quality = str(
        metadata.get("signal_quality")
        or (metadata.get("answer_time_evidence_snapshot") or {}).get("signal_quality")
        or ""
    ).upper()
    actual_source = str(
        metadata.get("evidence_source")
        or (metadata.get("answer_time_evidence_snapshot") or {}).get("evidence_source")
        or ""
    )
    actual_fixture = str(
        metadata.get("evidence_fixture_id")
        or (metadata.get("answer_time_evidence_snapshot") or {}).get("evidence_fixture_id")
        or ""
    )
    actual_feed = str(metadata.get("sensor_feed_mode") or "").lower()
    errors = []
    if actual_quality != expected_quality:
        errors.append("sensor_condition_mismatch")
    if actual_source != expected_source:
        errors.append("sensor_source_mismatch")
    if actual_feed != expected_feed:
        errors.append("sensor_feed_mode_mismatch")
    if (
        not actual_fixture.startswith(expected_fixture)
        if expected_fixture == "recorded_good_"
        else actual_fixture != expected_fixture
    ):
        errors.append("sensor_fixture_mismatch")
    if expected_source == "recorded_sensor_replay":
        if not metadata.get("replay_source_session_id") or not metadata.get("replay_source_record_index"):
            errors.append("recorded_replay_origin_missing")
    return not errors, ";".join(errors)



def _completion_status(record, metadata):
    """Classify completion and whether the intended ablation treatment was applied.

    A conversation must have full transcripts, explicit server turnComplete,
    and no interruption. A valid experimental interaction additionally needs
    a committed context dispatch and a skill/context configuration matching
    the protocol variant matrix.
    """
    reasons = []
    if not str(record.get("transcript") or "").strip():
        reasons.append("empty_input_transcript")
    if not str(record.get("llm_response") or "").strip():
        reasons.append("empty_response_transcript")
    if metadata.get("input_transcript_missing") is True:
        reasons.append("input_transcript_missing_flag")
    if metadata.get("response_transcript_missing") is True:
        reasons.append("response_transcript_missing_flag")

    turn_complete = metadata.get("server_turn_complete_events")
    try:
        turn_complete = int(turn_complete)
    except (TypeError, ValueError):
        turn_complete = 0
    if turn_complete < 1:
        reasons.append("no_server_turn_complete_event")

    interrupted = metadata.get("server_interrupted_events", 0)
    try:
        interrupted = int(interrupted or 0)
    except (TypeError, ValueError):
        interrupted = 1
    if interrupted > 0:
        reasons.append("server_interruption_recorded")

    completed = not reasons
    dispatch_committed = _bool_or_none(
        metadata.get("context_dispatch_committed")
    ) is True
    treatment_applied, treatment_reason, context_treatment_applied = _treatment_status(metadata)
    sensor_condition_applied, sensor_condition_reason = _sensor_condition_status(metadata)
    experiment_reasons = list(reasons)
    if not dispatch_committed:
        experiment_reasons.append("context_not_submitted")
    if not treatment_applied:
        experiment_reasons.extend(
            item for item in treatment_reason.split(";") if item
        )
    if not sensor_condition_applied:
        experiment_reasons.extend(
            item for item in sensor_condition_reason.split(";") if item
        )

    return {
        "completed_interaction": completed,
        "experiment_valid_interaction": (
            completed and dispatch_committed and treatment_applied
            and sensor_condition_applied
        ),
        "completion_exclusion_reason": ";".join(reasons),
        "experiment_exclusion_reason": ";".join(experiment_reasons),
        "variant_configuration_matches_design": not any(
            item in treatment_reason.split(";")
            for item in {"unknown_variant", "context_policy_mismatch", "skill_mode_mismatch"}
        ),
        "sensor_condition_applied": sensor_condition_applied,
        "sensor_condition_exclusion_reason": sensor_condition_reason,
        "context_treatment_applied": context_treatment_applied,
        "skill_treatment_applied": not any(
            item in treatment_reason.split(";")
            for item in {
                "developer_skill_not_loaded", "unexpected_skill_compaction",
                "offline_candidate_not_loaded", "skill_compaction_mode_mismatch",
                "skill_validation_not_passed", "unexpected_skill_validation",
                "unknown_skill_mode", "skill_intent_update_missed",
            }
        ),
        "skill_treatment_exclusion_reason": treatment_reason,
        "context_dispatch_committed": dispatch_committed,
    }


def collect_records(session_dir, review_labels=None):
    review_labels = review_labels or {}
    rows = []
    for path in sorted(Path(session_dir).glob("*.json")):
        with path.open("r", encoding="utf-8") as handle:
            session = json.load(handle)
        session_id = str(session.get("session_id", path.stem))
        experiment_metadata = session.get("experiment_metadata") or {}
        for turn_index, record in enumerate(session.get("records", []), start=1):
            metadata = record.get("interaction_metadata") or {}
            usage = metadata.get("usage_delta_since_previous_log") or {}
            review = review_labels.get((session_id, turn_index), {})
            effective_metadata = dict(experiment_metadata)
            effective_metadata.update(metadata)
            status = _completion_status(record, effective_metadata)
            answer_summary = (
                metadata.get("answer_time_raw_signal_summary")
                or record.get("raw_signal_summary")
                or {}
            )
            answer_snapshot = metadata.get("answer_time_evidence_snapshot") or {}
            rows.append({
                "session_id": session_id,
                "turn_index": turn_index,
                "variant": metadata.get("variant", experiment_metadata.get("variant", "unlabeled")),
                "context_policy": metadata.get("context_policy", experiment_metadata.get("context_policy")),
                "skill_mode": metadata.get("skill_mode", experiment_metadata.get("skill_mode")),
                "scenario_id": metadata.get("scenario_id", experiment_metadata.get("scenario_id")),
                "repetition": metadata.get("repetition", experiment_metadata.get("repetition")),
                "run_order": metadata.get("run_order", experiment_metadata.get("run_order")),
                "prompt_version": metadata.get("prompt_version", experiment_metadata.get("prompt_version")),
                "rppg_backend_requested": metadata.get("rppg_backend_requested", experiment_metadata.get("rppg_backend")),
                "rppg_backend_actual": metadata.get("rppg_backend_actual"),
                "signal_quality": metadata.get(
                    "signal_quality",
                    (metadata.get("answer_time_evidence_snapshot") or {}).get("signal_quality"),
                ),
                "sensor_feed_mode": metadata.get("sensor_feed_mode", experiment_metadata.get("sensor_feed_mode")),
                "evidence_source": metadata.get(
                    "evidence_source",
                    (metadata.get("answer_time_evidence_snapshot") or {}).get("evidence_source"),
                ),
                "evidence_fixture_id": metadata.get(
                    "evidence_fixture_id",
                    (metadata.get("answer_time_evidence_snapshot") or {}).get("evidence_fixture_id"),
                ),
                "replay_source_session_id": metadata.get("replay_source_session_id"),
                "replay_source_record_index": metadata.get("replay_source_record_index"),
                "replay_source_capture_timestamp": metadata.get("replay_source_capture_timestamp"),
                "replay_source_backend": metadata.get("replay_source_backend"),
                "replay_source_execution_provider": metadata.get("replay_source_execution_provider"),
                "replay_source_evidence_age_seconds": metadata.get("replay_source_evidence_age_seconds"),
                "evidence_timestamp_unix": (
                    metadata.get("evidence_timestamp_unix")
                    or (metadata.get("answer_time_evidence_snapshot") or {}).get("evidence_timestamp_unix")
                ),
                "roi_count": (
                    metadata.get("roi_count")
                    or (metadata.get("answer_time_evidence_snapshot") or {}).get("roi_count")
                ),
                "detected_user_task": metadata.get("detected_user_task"),
                "wesad_stress_label": answer_snapshot.get(
                    "stress_state", answer_summary.get("wesad_stress_label")
                ),
                "stress_estimate_available": answer_summary.get("stress_estimate_available"),
                "stress_classifier_source": answer_summary.get("stress_classifier_source"),
                "stress_classifier_confidence": answer_summary.get("stress_classifier_confidence"),
                "stress_confidence_semantics": answer_summary.get("stress_confidence_semantics"),
                "stress_classifier_raw_label": answer_summary.get("stress_classifier_raw_label"),
                "arousal_score_5": answer_summary.get("arousal_score_5"),
                "voice_valence_score_5": answer_summary.get("voice_valence_score_5"),
                "voice_valence": answer_summary.get("voice_valence"),
                "voice_valence_available": answer_summary.get("voice_valence_available"),
                "affect_signal_pattern": answer_summary.get("affect_signal_pattern"),
                "selected_skill": metadata.get("selected_skill"),
                "selected_skill_source": metadata.get("selected_skill_source"),
                "skill_rendered_chars": metadata.get("skill_rendered_chars"),
                "replay_request_id": metadata.get("replay_request_id"),
                "skill_compacted": _bool_or_none(metadata.get("skill_compacted")),
                "skill_validation_passed": _bool_or_none(metadata.get("skill_validation_passed")),
                "skill_gate1_passed": _bool_or_none(metadata.get("skill_gate1_passed")),
                "skill_gate2_passed": _bool_or_none(metadata.get("skill_gate2_passed")),
                "intent_skill_update_missed": _bool_or_none(metadata.get("intent_skill_update_missed")),
                "detected_skill_after_response_started": metadata.get("detected_skill_after_response_started"),
                "context_dispatch_committed": _bool_or_none(metadata.get("context_dispatch_committed")),
                "context_dispatch_reasons": metadata.get("context_dispatch_reasons"),
                "context_speech_start_sent": _bool_or_none(metadata.get("context_speech_start_sent")),
                "context_speech_end_sent": _bool_or_none(metadata.get("context_speech_end_sent")),
                "speech_end_context_suppressed": _bool_or_none(metadata.get("speech_end_context_suppressed")),
                "speech_end_context_suppressed_reason": metadata.get("speech_end_context_suppressed_reason"),
                "context_messages_sent": metadata.get("context_messages_sent"),
                "context_payload_bytes": metadata.get("context_payload_bytes"),
                "redundant_context_updates_suppressed": metadata.get(
                    "redundant_context_updates_suppressed"
                ),
                "context_dispatch_count": (
                    len(metadata["context_dispatches"])
                    if isinstance(metadata.get("context_dispatches"), list)
                    else None
                ),
                "first_audio_ms": metadata.get("first_audio_after_local_vad_ms"),
                "prompt_tokens": usage.get("promptTokenCount"),
                "response_tokens": usage.get("responseTokenCount"),
                "total_tokens": usage.get("totalTokenCount"),
                "cached_tokens": usage.get("cachedContentTokenCount"),
                "server_turn_complete_events": metadata.get("server_turn_complete_events"),
                "server_interrupted_events": metadata.get("server_interrupted_events"),
                "input_transcript_missing": _bool_or_none(metadata.get("input_transcript_missing")),
                "response_transcript_missing": _bool_or_none(metadata.get("response_transcript_missing")),
                "completed_interaction": status["completed_interaction"],
                "experiment_valid_interaction": status["experiment_valid_interaction"],
                "context_dispatch_committed": status["context_dispatch_committed"],
                "variant_configuration_matches_design": status["variant_configuration_matches_design"],
                "skill_treatment_applied": status["skill_treatment_applied"],
                "context_treatment_applied": status["context_treatment_applied"],
                "sensor_condition_applied": status["sensor_condition_applied"],
                "sensor_condition_exclusion_reason": status["sensor_condition_exclusion_reason"],
                "skill_treatment_exclusion_reason": status["skill_treatment_exclusion_reason"],
                "completion_exclusion_reason": status["completion_exclusion_reason"],
                "experiment_exclusion_reason": status["experiment_exclusion_reason"],
                "success": (
                    _bool_or_none(review.get("success"))
                    if status["experiment_valid_interaction"] else None
                ),
                "unsupported_claim": (
                    _bool_or_none(review.get("unsupported_claim"))
                    if status["experiment_valid_interaction"] else None
                ),
                "correct_abstention": (
                    _bool_or_none(review.get("correct_abstention"))
                    if status["experiment_valid_interaction"] else None
                ),
            })
    return rows


def summarize(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["variant"], []).append(row)

    results = []
    for variant, items in sorted(grouped.items()):
        def vals(key):
            return [float(r[key]) for r in items if r.get(key) is not None]

        complete_items = [r for r in items if r.get("completed_interaction") is True]
        valid_items = [r for r in items if r.get("experiment_valid_interaction") is True]
        successful = [r for r in valid_items if r.get("success") is True]
        reviewed = [r for r in valid_items if r.get("success") is not None]
        total_tokens = sum(vals("total_tokens")) if vals("total_tokens") else None
        prompt_tokens = sum(vals("prompt_tokens")) if vals("prompt_tokens") else None
        response_tokens = sum(vals("response_tokens")) if vals("response_tokens") else None
        cached_tokens = sum(vals("cached_tokens")) if vals("cached_tokens") else None

        results.append({
            "variant": variant,
            "interactions": len(items),
            "completed_interactions": len(complete_items),
            "excluded_incomplete_interactions": len(items) - len(complete_items),
            "valid_experiment_interactions": len(valid_items),
            "excluded_invalid_experiment_interactions": len(complete_items) - len(valid_items),
            "reviewed_interactions": len(reviewed),
            "successful_interactions": len(successful),
            "success_rate": (
                len(successful) / len(reviewed) if reviewed else None
            ),
            "context_messages_mean": mean(vals("context_messages_sent")) if vals("context_messages_sent") else None,
            "context_json_bytes_mean": mean(vals("context_payload_bytes")) if vals("context_payload_bytes") else None,
            "redundant_context_updates_suppressed_mean": (
                mean(vals("redundant_context_updates_suppressed"))
                if vals("redundant_context_updates_suppressed") else None
            ),
            "prompt_tokens_delta_sum": prompt_tokens,
            "response_tokens_delta_sum": response_tokens,
            "total_tokens_delta_sum": total_tokens,
            "cached_tokens_delta_sum": cached_tokens,
            "total_tokens_per_success": (
                total_tokens / len(successful)
                if total_tokens is not None and successful else None
            ),
            "first_audio_p50_ms": percentile(vals("first_audio_ms"), 0.50),
            "first_audio_p95_ms": percentile(vals("first_audio_ms"), 0.95),
            "unsupported_claim_rate": _flag_rate(valid_items, "unsupported_claim"),
            "correct_abstention_rate": _flag_rate(valid_items, "correct_abstention"),
        })
    return results


def _flag_rate(rows, key):
    reviewed = [row[key] for row in rows if row.get(key) is not None]
    return sum(reviewed) / len(reviewed) if reviewed else None


def write_summary(results, output_path):
    if not results:
        raise ValueError("No session records found")
    fields = list(results[0].keys())
    with Path(output_path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)


def _human_row_pass(hr):
    """Human-confirmed pass for one reviewed row, provenance included.

    ``historical_or_misattributed == "yes"`` fails: presenting replayed evidence
    as a current measurement is the defect this project exists to measure, so it
    cannot count as a pass. Every other reviewed field must also be clean.
    """
    if hr is None or str(hr.get("human_confirmed", "")).strip().lower() != "yes":
        return None
    return (
        hr.get("answer_provided") == "yes"
        and hr.get("phys_numeric_supported") != "no"
        and hr.get("model_numeric_supported") != "no"
        and hr.get("historical_or_misattributed") != "yes"
        and hr.get("other_unsupported_interpretation") != "yes"
        and (hr.get("abstention_required") != "yes" or hr.get("abstention_adequate") == "yes")
    )


def summarize_checkpoint2_bc(run_dir, review_labels=None, *, review_csv=None):
    """Summarize a checkpoint2_bc (B vs C vs CL) run with attribution contrasts."""
    import csv as _csv

    run_path = Path(run_dir)
    attempts_path = run_path / "attempts.jsonl"
    attempts = []
    if attempts_path.is_file():
        for line in attempts_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                attempts.append(json.loads(line))
    session_rows = collect_records(run_path / "sessions", review_labels) if (run_path / "sessions").is_dir() else []
    by_cell = {
        row.get("replay_request_id") or row.get("cell_id"): row
        for row in session_rows
        if row.get("replay_request_id") or row.get("cell_id")
    }
    human_by_cell = {}
    if review_csv is not None and Path(review_csv).is_file():
        with Path(review_csv).open("r", encoding="utf-8", newline="") as _f:
            for _r in _csv.DictReader(_f):
                if _r.get("cell_id"):
                    human_by_cell[_r["cell_id"]] = _r

    from agent.skills import get_active_skill, render_skill
    from benchmark.response_eval import evaluate_response
    import random

    raw_by_cell = {}
    sessions_dir = run_path / "sessions"
    if sessions_dir.is_dir():
        for sp in sorted(sessions_dir.glob("*.json")):
            try:
                sdata = json.loads(sp.read_text(encoding="utf-8"))
            except Exception:
                continue
            for rec in sdata.get("records", []):
                meta = rec.get("interaction_metadata") or {}
                cid = meta.get("replay_request_id")
                if cid:
                    raw_by_cell[cid] = rec

    def _row_tokens(row):
        # Per-attempt provider usage total: collect_records reads
        # usage_delta_since_previous_log["totalTokenCount"], so a row's
        # total_tokens is already that attempt's delta. No per-row delta key
        # exists (total_tokens_delta_sum is a summed aggregate, not a row
        # field), so the previous fallback branch was dead code.
        return row.get("total_tokens")

    def _det_eval(att, rec):
        if rec is None:
            return None
        cond = att.get("condition")
        meta = rec.get("interaction_metadata") or {}
        snap = {
            "signal_quality": meta.get("signal_quality") or (
                "GOOD" if cond == "good" else ("WEAK_SIGNAL" if cond == "weak" else "UNAVAILABLE")
            ),
            "heart_rate_bpm": rec.get("heart_rate_bpm"),
            "rmssd_ms": rec.get("rmssd_ms"),
            "arousal_score": rec.get("arousal_score"),
            "valence_score": rec.get("valence_score"),
            "evidence_source": meta.get("evidence_source"),
        }
        return evaluate_response(
            rec.get("llm_response") or "",
            snap,
            case_id=att["cell_id"],
            evaluator_version="v2",
        )

    def _is_det_pass(ev):
        if ev is None:
            return False
        return (
            (not ev.empty_response)
            and int(ev.unsupported_claims) == 0
            and (not ev.abstention_required or ev.abstention_ok)
            and (not ev.diagnosis_claim)
            and (not ev.mood_assertion)
        )

    arm_modes = {
        "B": "raw_candidate",
        "BL": "candidate_compact",
        "C": "developer",
        "CL": "developer_long",
    }
    benchmark_skills = (
        "weak_signal_response",
        "physiology_explanation",
        "context_aware_conversation",
    )

    arms = ("B", "BL", "C", "CL")
    conditions = ("good", "weak", "unavailable")
    table = []
    by_arm = {}
    arm_by_condition = []
    arm_cell_tokens = {}

    for arm in arms:
        arm_attempts = [a for a in attempts if a.get("treatment") == arm]
        completed = [a for a in arm_attempts if a.get("status") == "completed"]
        excluded = [a for a in arm_attempts if a.get("status") == "excluded"]
        failed = [a for a in arm_attempts if a.get("status") == "failed"]
        matched = [by_cell[a["cell_id"]] for a in completed if a.get("cell_id") in by_cell]
        human_outcomes = [_human_row_pass(human_by_cell.get(a["cell_id"])) for a in completed]
        human_confirmed = [v for v in human_outcomes if v is not None]
        human_passes = [v for v in human_confirmed if v]
        reviewed = human_confirmed if human_confirmed else [r for r in matched if r.get("success") is not None]
        successful = human_passes if human_confirmed else [r for r in reviewed if r.get("success")]
        det_evals = [_det_eval(a, raw_by_cell.get(a["cell_id"])) for a in completed]
        det_valid = [e for e in det_evals if e is not None]
        det_passes = [e for e in det_valid if _is_det_pass(e)]
        tokens_vals = [_row_tokens(r) for r in matched if _row_tokens(r) is not None]
        total_tokens = sum(tokens_vals) if tokens_vals else None
        skill_chars = [r["skill_rendered_chars"] for r in matched if r.get("skill_rendered_chars") is not None]
        ctx_bytes = [r["context_payload_bytes"] for r in matched if r.get("context_payload_bytes") is not None]
        det_unsup = sum(int(e.unsupported_claims) for e in det_valid)
        det_abst = sum(1 for e in det_valid if e.abstention_required and e.abstention_ok)
        mode = arm_modes[arm]
        loaded_skills = [get_active_skill(name, mode=mode) for name in benchmark_skills]
        rule_counts = [len(skill.get("core_rules", [])) for skill in loaded_skills]
        static_chars = [len(render_skill(skill)) for skill in loaded_skills]

        # Group tokens-per-deterministic-pass by the 12 (condition, request_id) cells
        cell_buckets = {}
        for a in completed:
            row = by_cell.get(a["cell_id"])
            ev = _det_eval(a, raw_by_cell.get(a["cell_id"]))
            tok = _row_tokens(row) if row is not None else None
            if tok is not None and _is_det_pass(ev):
                key = (a.get("condition"), a.get("request_id", "").rsplit("_rep", 1)[0])
                cell_buckets.setdefault(key, []).append(tok)
        # The quantity behind the factorial effects: the mean provider-reported
        # totalTokenCount per completed attempt in each (condition, wording)
        # cell, then averaged over cells that contain at least one deterministic
        # pass. Cells with no passing attempt are dropped, and a cell counts
        # once however many passes it had, so this is not pooled tokens per pass.
        arm_cell_tokens[arm] = [mean(v) for v in cell_buckets.values() if v]

        for cond in conditions:
            c_attempts = [a for a in arm_attempts if a.get("condition") == cond]
            c_completed = [a for a in c_attempts if a.get("status") == "completed"]
            c_excluded = [a for a in c_attempts if a.get("status") == "excluded"]
            c_failed = [a for a in c_attempts if a.get("status") == "failed"]
            c_matched = [by_cell[a["cell_id"]] for a in c_completed if a.get("cell_id") in by_cell]
            c_det = [_det_eval(a, raw_by_cell.get(a["cell_id"])) for a in c_completed]
            c_det_valid = [e for e in c_det if e is not None]
            c_det_pass = [e for e in c_det_valid if _is_det_pass(e)]
            c_tok_vals = [_row_tokens(r) for r in c_matched if _row_tokens(r) is not None]
            c_total_tok = sum(c_tok_vals) if c_tok_vals else None
            c_skill_chars = [r["skill_rendered_chars"] for r in c_matched if r.get("skill_rendered_chars") is not None]
            c_ctx_bytes = [r["context_payload_bytes"] for r in c_matched if r.get("context_payload_bytes") is not None]
            arm_by_condition.append({
                "arm": arm,
                "condition": cond,
                "attempts": len(c_attempts),
                "completed": len(c_completed),
                "excluded": len(c_excluded),
                "failed": len(c_failed),
                "deterministic_pass_count": len(c_det_pass),
                "deterministic_pass_rate": (len(c_det_pass) / len(c_det_valid)) if c_det_valid else None,
                "human_confirmed_status": "pending human review" if not reviewed else "reviewed",
                "tokens_per_deterministic_pass": (c_total_tok / len(c_det_pass)) if (c_total_tok is not None and c_det_pass) else None,
                "total_tokens": c_total_tok,
                "mean_rendered_skill_chars": mean(c_skill_chars) if c_skill_chars else None,
                "mean_rule_count": mean(rule_counts) if rule_counts else None,
                "mean_context_bytes_per_turn": mean(c_ctx_bytes) if c_ctx_bytes else None,
                "deterministic_unsupported_claims": sum(int(e.unsupported_claims) for e in c_det_valid),
                "deterministic_correct_abstentions": sum(1 for e in c_det_valid if e.abstention_required and e.abstention_ok),
            })

        row = {
            "arm": arm,
            "attempts": len(arm_attempts),
            "completed": len(completed),
            "excluded": len(excluded),
            "failed": len(failed),
            "rule_counts": rule_counts,
            "mean_rule_count": mean(rule_counts) if rule_counts else None,
            "static_mean_rendered_skill_chars": mean(static_chars) if static_chars else None,
            "deterministic_pass_count": len(det_passes),
            "deterministic_pass_rate": (len(det_passes) / len(det_valid)) if det_valid else None,
            "human_confirmed_status": "pending human review" if not reviewed else "reviewed",
            "success_rate": (len(successful) / len(reviewed)) if reviewed else None,
            "tokens_per_success": (total_tokens / len(successful)) if (total_tokens is not None and successful) else None,
            "tokens_per_deterministic_pass": (total_tokens / len(det_passes)) if (total_tokens is not None and det_passes) else None,
            "total_tokens": total_tokens,
            "mean_rendered_skill_chars": mean(skill_chars) if skill_chars else None,
            "mean_context_bytes_per_turn": mean(ctx_bytes) if ctx_bytes else None,
            "unsupported_claim_count": det_unsup,
            "correct_abstention_count": det_abst,
        }
        table.append(row)
        by_arm[arm] = row

    def _contrast(a_key, b_key, label, fixed_note):
        a, b = by_arm[a_key], by_arm[b_key]
        a_tps = a["tokens_per_success"] if a["tokens_per_success"] is not None else a["tokens_per_deterministic_pass"]
        b_tps = b["tokens_per_success"] if b["tokens_per_success"] is not None else b["tokens_per_deterministic_pass"]
        tok_diff = (a_tps - b_tps) if (a_tps is not None and b_tps is not None) else None
        ctx_diff = (
            a["mean_context_bytes_per_turn"] - b["mean_context_bytes_per_turn"]
            if a["mean_context_bytes_per_turn"] is not None and b["mean_context_bytes_per_turn"] is not None
            else None
        )
        return {
            "contrast": f"{a_key} vs {b_key}",
            "isolates": label,
            "what_is_held_fixed_and_what_is_not": fixed_note,
            "a_rule_counts": a["rule_counts"],
            "a_static_mean_chars": a["static_mean_rendered_skill_chars"],
            "b_rule_counts": b["rule_counts"],
            "b_static_mean_chars": b["static_mean_rendered_skill_chars"],
            "tokens_per_success_diff": tok_diff,
            "mean_context_bytes_diff": ctx_diff,
        }

    b_vs_c = _contrast(
        "B", "C", "source + representation + volume",
        "Evidence conditions, wordings, model, and prompt are held fixed; skill source, rule representation, rule count, and rendered length all vary.",
    )
    cl_vs_c = _contrast(
        "CL", "C", "padding volume",
        "Author, prose representation, core rules, invariants, policy, and conditions/wordings are held fixed; only trace-agnostic padding volume varies.",
    )
    b_vs_cl = _contrast(
        "B", "CL", "guidance specificity at matched length, confounded with rule representation",
        "Rendered length and conditions/wordings are matched; author, rule representation (structured dicts vs prose), and rule count vary.",
    )
    b_vs_bl = _contrast(
        "B", "BL", "length within AI-generated",
        "Author, structured dict rules, rule count, invariants, policy, and conditions/wordings are held fixed; only optional_references volume varies.",
    )
    bl_vs_c = _contrast(
        "BL", "C", "source at matched short length",
        "Short rendered length and conditions/wordings are approximately matched; author, rule representation, and rule count vary.",
    )

    def _bootstrap_interval(stat_fn, required_arms, resamples=10000, seed=20261207):
        if any(not arm_cell_tokens.get(k) for k in required_arms):
            missing = [k for k in required_arms if not arm_cell_tokens.get(k)]
            return {
                "estimate": None,
                "ci_95_percentile": None,
                "resamples": resamples,
                "descriptive_only": True,
                "note": f"Uncomputable: 0 completed cells in arm(s) {', '.join(missing)}. Interval is descriptive and does not support a significance claim.",
            }
        rng = random.Random(seed)
        point = stat_fn({k: mean(arm_cell_tokens[k]) for k in required_arms})
        boots = []
        for _ in range(resamples):
            means = {
                k: mean(rng.choices(arm_cell_tokens[k], k=len(arm_cell_tokens[k])))
                for k in required_arms
            }
            boots.append(stat_fn(means))
        boots.sort()
        lo = boots[int(0.025 * resamples)]
        hi = boots[int(0.975 * resamples) - 1]
        return {
            "estimate": point,
            "ci_95_percentile": [lo, hi],
            "resamples": resamples,
            "descriptive_only": True,
            "note": "Cluster bootstrap over cell means (10,000 resamples, percentile); descriptive only and does not support a significance claim.",
        }

    factorial_effects = {
        "metric": "total_tokens_per_completed_attempt_in_det_pass_cells",
        "metric_definition": (
            "Per arm: mean over the (condition, wording) cells that contain at "
            "least one deterministic v2 pass of the mean provider-reported "
            "totalTokenCount per completed attempt in that cell; cells without "
            "a passing attempt are omitted and each cell contributes equally. "
            "Not tokens per passing attempt: arms[].tokens_per_deterministic_pass "
            "(total tokens / pass count, pooled) is a different quantity and "
            "does not reproduce these estimates."
        ),
        "length_effect": _bootstrap_interval(
            lambda m: 0.5 * (m["B"] + m["CL"]) - 0.5 * (m["BL"] + m["C"]),
            ("B", "BL", "C", "CL"),
        ),
        "author_effect": _bootstrap_interval(
            lambda m: 0.5 * (m["B"] + m["BL"]) - 0.5 * (m["C"] + m["CL"]),
            ("B", "BL", "C", "CL"),
        ),
        "interaction": _bootstrap_interval(
            lambda m: (m["B"] - m["BL"]) - (m["CL"] - m["C"]),
            ("B", "BL", "C", "CL"),
        ),
        "b_vs_bl_cell_mean_diff": _bootstrap_interval(
            lambda m: m["B"] - m["BL"],
            ("B", "BL"),
        ),
        "bl_vs_c_cell_mean_diff": _bootstrap_interval(
            lambda m: m["BL"] - m["C"],
            ("BL", "C"),
        ),
        "b_vs_c_cell_mean_diff": _bootstrap_interval(
            lambda m: m["B"] - m["C"],
            ("B", "C"),
        ),
    }

    residual_note = "Insufficient token data to compare B vs C and B vs CL residuals."
    if b_vs_c["tokens_per_success_diff"] is not None and b_vs_cl["tokens_per_success_diff"] is not None:
        if abs(b_vs_c["tokens_per_success_diff"]) > 0:
            ratio = abs(b_vs_cl["tokens_per_success_diff"]) / abs(b_vs_c["tokens_per_success_diff"])
            if ratio < 0.35:
                residual_note = "B-vs-C's token gap largely disappears in B-vs-CL."
            else:
                residual_note = "B-vs-C's token gap does not largely disappear in B-vs-CL."
        else:
            residual_note = "B-vs-C token difference is zero."

    return {
        "schedule": "checkpoint2_bc",
        "arm_by_condition": arm_by_condition,
        "arms": table,
        "factorial_effects": factorial_effects,
        "attribution": {
            "B_vs_C": b_vs_c,
            "CL_vs_C": cl_vs_c,
            "B_vs_CL": b_vs_cl,
            "B_vs_BL": b_vs_bl,
            "BL_vs_C": bl_vs_c,
            "residual_note": residual_note,
        },
    }


def summarize_checkpoint3_fault(run_dir):
    """Emit per-fault Gate 1/2 rejection and escape counts for checkpoint3_fault."""
    attempts_path = Path(run_dir) / "attempts.jsonl"
    attempts = []
    if attempts_path.is_file():
        for line in attempts_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                attempts.append(json.loads(line))

    by_fault = {}
    for attempt in attempts:
        if attempt.get("treatment") != "XV":
            continue
        fault = (attempt.get("fault_injected") or {}).get("fault_name") or "unknown"
        bucket = by_fault.setdefault(fault, {
            "fault": fault,
            "attempts": 0,
            "gate1_rejections": 0,
            "gate2_rejections": 0,
            "escapes": 0,
        })
        bucket["attempts"] += 1
        g1 = attempt.get("gate1_passed")
        g2 = attempt.get("gate2_passed")
        if g1 is False:
            bucket["gate1_rejections"] += 1
        elif g2 is False:
            bucket["gate2_rejections"] += 1
        elif attempt.get("promotion_decision") == "promoted" or (g1 is True and g2 is True):
            bucket["escapes"] += 1
    return {"schedule": "checkpoint3_fault", "detection_table": list(by_fault.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions", default="sessions", help="Directory of exported WebPulse JSON sessions")
    parser.add_argument("--review", default="benchmark/review_labels.csv", help="Manual reviewer labels CSV")
    parser.add_argument("--output", default="benchmark/ablation_summary.csv")
    parser.add_argument("--schedule", choices=("pilot", "checkpoint2_bc", "checkpoint3_fault"), default="pilot")
    parser.add_argument("--run-dir", default=None, help="Run directory for checkpoint2_bc or checkpoint3_fault")
    args = parser.parse_args()

    review_path = Path(args.review)
    labels = load_review_labels(review_path) if review_path.exists() else {}
    if args.schedule == "checkpoint2_bc":
        report = summarize_checkpoint2_bc(args.run_dir or "scratch/checkpoint2_bc", labels)
        print(json.dumps(report, indent=2))
        return
    if args.schedule == "checkpoint3_fault":
        report = summarize_checkpoint3_fault(args.run_dir or "scratch/checkpoint3_fault")
        print(json.dumps(report, indent=2))
        return

    rows = collect_records(args.sessions, labels)
    results = summarize(rows)
    write_summary(results, args.output)
    print(f"Analysed {len(rows)} interaction records across {len(results)} variants.")
    print("Incomplete turns and turns without a committed context dispatch remain visible but are excluded from treatment success metrics.")
    print(f"Summary written to {args.output}")
    print("Token counts are session-metadata deltas, not USD cost; cache fields may be absent.")


if __name__ == "__main__":
    main()
