"""Freshness-aware sanitization of WebPulse physiology evidence."""

import math
import time


def build_evidence_context(state, *, now_unix=None, max_age_seconds=3.0):
    """Return a safe, explicit snapshot; never invent fallback measurements."""
    state = dict(state or {})
    now_unix = time.time() if now_unix is None else float(now_unix)
    timestamp = state.get("timestamp_unix")

    try:
        timestamp = float(timestamp)
    except (TypeError, ValueError):
        timestamp = None

    if timestamp is None or not math.isfinite(timestamp):
        quality, reason, age = "UNAVAILABLE", "missing_evidence_timestamp", None
    else:
        age = max(0.0, now_unix - timestamp)
        if timestamp > now_unix + 0.5:
            quality, reason = "UNAVAILABLE", "future_evidence_timestamp"
        elif age > max_age_seconds:
            quality, reason = "UNAVAILABLE", "stale_evidence"
        elif not state.get("face_detected", False) or int(state.get("roi_count") or 0) == 0:
            quality, reason = "UNAVAILABLE", "face_or_roi_unavailable"
        elif int(state.get("roi_count") or 0) < 3:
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
    stress = state.get("stress_state") if quality == "GOOD" and rmssd is not None else "UNAVAILABLE"

    if quality == "GOOD" and heart_rate is None:
        quality, reason = "WEAK_SIGNAL", "heart_rate_measurement_missing"
    return {
        "signal_quality": quality,
        "evidence_reason": str(reason),
        "evidence_age_seconds": round(age, 3) if age is not None else None,
        "evidence_timestamp_unix": timestamp,
        "heart_rate": heart_rate if quality == "GOOD" else None,
        "rmssd": rmssd if quality == "GOOD" else None,
        "arousal": arousal if quality == "GOOD" else None,
        "stress_state": stress if quality == "GOOD" else "UNAVAILABLE",
        "roi_count": int(state.get("roi_count") or 0),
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
