"""Deterministic evidence gate for WebPulse rPPG measurements.

The gate labels whether the current camera-derived pulse window is suitable
for downstream interpretation. It does not diagnose health conditions.
"""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class EvidenceDecision:
    status: str
    reason: str


def _safe_int(value):
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed) or not parsed.is_integer():
        return None
    return int(parsed)


def _safe_finite_float(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def classify_signal_evidence(
    *,
    sample_count: int,
    fps: float,
    roi_count: int,
    snr_db: float | None,
    face_detected: bool,
    required_rois: int = 3,
    minimum_seconds: float = 4.0,
    minimum_snr_db: float = -5.0,
) -> EvidenceDecision:
    """Return CALIBRATING, WEAK_SIGNAL, UNAVAILABLE, or GOOD.

    The SNR threshold is configurable for controlled sweeps. The default
    (-5 dB) preserves the current runtime's acceptance threshold; it is not
    claimed to be a clinically validated threshold.
    """
    parsed_roi_count = _safe_int(roi_count)
    parsed_required_rois = _safe_int(required_rois)
    parsed_sample_count = _safe_int(sample_count)
    parsed_fps = _safe_finite_float(fps)
    parsed_min_seconds = _safe_finite_float(minimum_seconds)
    parsed_min_snr = _safe_finite_float(minimum_snr_db)
    parsed_snr = _safe_finite_float(snr_db)

    if (
        not isinstance(face_detected, bool) and not face_detected
    ) or not face_detected or parsed_roi_count is None or parsed_roi_count <= 0:
        return EvidenceDecision("UNAVAILABLE", "face_or_roi_unavailable")

    if (
        parsed_fps is None
        or parsed_min_seconds is None
        or parsed_min_seconds < 0
        or parsed_sample_count is None
        or parsed_sample_count < 0
        or parsed_fps <= 0
        or parsed_sample_count < math.ceil(parsed_fps * parsed_min_seconds)
    ):
        return EvidenceDecision("CALIBRATING", "insufficient_signal_history")

    if parsed_min_snr is None:
        return EvidenceDecision("WEAK_SIGNAL", "invalid_snr_threshold")

    if parsed_required_rois is None or parsed_required_rois <= 0 or parsed_roi_count < parsed_required_rois:
        return EvidenceDecision("WEAK_SIGNAL", "partial_roi_coverage")

    if parsed_snr is None:
        return EvidenceDecision("WEAK_SIGNAL", "snr_unavailable")

    if parsed_snr < parsed_min_snr:
        return EvidenceDecision("WEAK_SIGNAL", "snr_below_threshold")

    return EvidenceDecision("GOOD", "all_evidence_checks_passed")
