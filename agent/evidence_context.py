"""Freshness-aware sanitization of WebPulse physiology evidence."""

import math
import time


def _safe_nonneg_int(value):
    """Parse a non-negative integer ROI count; return None on malformed inputs."""
    if value is None:
        return 0
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer() or value < 0:
            return None
        return int(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return 0
        try:
            parsed = float(stripped)
        except ValueError:
            return None
        if not math.isfinite(parsed) or not parsed.is_integer() or parsed < 0:
            return None
        return int(parsed)
    return None


def build_evidence_context(state, *, now_unix=None, max_age_seconds=3.0):
    """Return a safe, explicit snapshot; never invent fallback measurements."""
    state = dict(state or {})
    try:
        now_unix = time.time() if now_unix is None else float(now_unix)
    except (TypeError, ValueError):
        now_unix = float("nan")
    timestamp = state.get("timestamp_unix")
    roi_count = _safe_nonneg_int(state.get("roi_count"))

    try:
        timestamp = float(timestamp)
    except (TypeError, ValueError):
        timestamp = None

    if not math.isfinite(now_unix):
        quality, reason, age = "UNAVAILABLE", "invalid_reference_timestamp", None
    elif timestamp is None or not math.isfinite(timestamp):
        quality, reason, age = "UNAVAILABLE", "missing_evidence_timestamp", None
    else:
        age = max(0.0, now_unix - timestamp)
        if timestamp > now_unix + 0.5:
            quality, reason = "UNAVAILABLE", "future_evidence_timestamp"
        elif age > max_age_seconds:
            quality, reason = "UNAVAILABLE", "stale_evidence"
        elif roi_count is None:
            quality, reason = "UNAVAILABLE", "invalid_roi_count"
        elif not state.get("face_detected", False) or roi_count == 0:
            quality, reason = "UNAVAILABLE", "face_or_roi_unavailable"
        elif roi_count < 3:
            quality, reason = "WEAK_SIGNAL", "insufficient_roi_coverage"
        else:
            source_quality = str(state.get("quality_status", "UNAVAILABLE")).upper()
            if source_quality == "POOR_LIGHTING":
                source_quality = "WEAK_SIGNAL"
            quality = source_quality if source_quality in {
                "GOOD", "CALIBRATING", "WEAK_SIGNAL", "UNAVAILABLE"
            } else "UNAVAILABLE"
            reason = state.get("quality_reason") or (
                "fresh_valid_signal" if quality == "GOOD" else "source_quality_not_good"
            )

    def finite_or_none(value):
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None

    heart_rate = finite_or_none(state.get("heart_rate")) if quality == "GOOD" else None
    rmssd = finite_or_none(state.get("hrv")) if quality == "GOOD" else None
    arousal = finite_or_none(state.get("arousal")) if quality == "GOOD" else None
    raw_stress = str(state.get("stress_state") or "UNAVAILABLE").upper()
    raw_stress_source = str(state.get("stress_classifier_source") or "")
    stress_source = (
        raw_stress_source
        if raw_stress_source in {"wesad_rf", "rmssd_threshold_fallback"}
        else None
    )
    stress = (
        raw_stress
        if quality == "GOOD"
        and rmssd is not None
        and raw_stress in {"CALM", "NORMAL", "STRESSED"}
        and stress_source is not None
        else "UNAVAILABLE"
    )
    if stress == "UNAVAILABLE":
        stress_source = None
    raw_confidence = (
        finite_or_none(state.get("stress_classifier_confidence"))
        if stress != "UNAVAILABLE" and stress_source == "wesad_rf"
        else None
    )
    stress_raw_label = (
        str(state.get("stress_classifier_raw_label") or raw_stress)
        if stress != "UNAVAILABLE" else None
    )

    voice_valence_timestamp = finite_or_none(
        state.get("voice_valence_timestamp_unix")
    )
    voice_valence_age = (
        max(0.0, now_unix - voice_valence_timestamp)
        if voice_valence_timestamp is not None else None
    )
    voice_valence_is_fresh = (
        bool(state.get("voice_valence_available", False))
        and voice_valence_timestamp is not None
        and voice_valence_timestamp <= now_unix + 0.5
        and voice_valence_age is not None
        and voice_valence_age <= max_age_seconds
    )
    voice_valence = (
        finite_or_none(state.get("valence"))
        if voice_valence_is_fresh else None
    )
    if voice_valence is not None:
        voice_valence = max(-1.0, min(1.0, voice_valence))

    if quality == "GOOD" and heart_rate is None:
        quality, reason = "WEAK_SIGNAL", "heart_rate_measurement_missing"

    if quality != "GOOD":
        heart_rate = None
        rmssd = None
        arousal = None
        stress = "UNAVAILABLE"
        stress_source = None
        raw_confidence = None
        stress_raw_label = None

    return {
        "signal_quality": quality,
        "evidence_reason": str(reason),
        "evidence_age_seconds": round(age, 3) if age is not None else None,
        "evidence_timestamp_unix": timestamp,
        "heart_rate": heart_rate,
        "rmssd": rmssd,
        "arousal": arousal,
        "stress_state": stress,
        "stress_classifier_source": stress_source,
        "stress_classifier_confidence": raw_confidence,
        "stress_classifier_raw_label": stress_raw_label,
        "stress_estimate_available": stress != "UNAVAILABLE",
        "stress_confidence_semantics": (
            "raw_classifier_probability" if raw_confidence is not None else None
        ),
        "voice_valence": voice_valence,
        "voice_valence_available": voice_valence is not None,
        "voice_valence_age_seconds": (
            round(voice_valence_age, 3)
            if voice_valence_age is not None else None
        ),
        "voice_valence_source": (
            state.get("voice_valence_source")
            if voice_valence is not None else None
        ),
        "roi_count": roi_count if roi_count is not None else 0,
        # Provenance distinguishes live camera values from controlled replay.
        "evidence_source": str(state.get("evidence_source") or "camera_live"),
        "evidence_fixture_id": state.get("evidence_fixture_id"),
        "replay_source_session_id": state.get("replay_source_session_id"),
        "replay_source_record_index": state.get("replay_source_record_index"),
        "replay_source_capture_timestamp": state.get("replay_source_capture_timestamp"),
        "replay_source_backend": state.get("replay_source_backend"),
        "replay_source_execution_provider": state.get("replay_source_execution_provider"),
        "replay_source_evidence_age_seconds": state.get("replay_source_evidence_age_seconds"),
    }
