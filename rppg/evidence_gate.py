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
    if not face_detected or roi_count <= 0:
        return EvidenceDecision("UNAVAILABLE", "face_or_roi_unavailable")

    if fps <= 0 or sample_count < math.ceil(fps * minimum_seconds):
        return EvidenceDecision("CALIBRATING", "insufficient_signal_history")

    if not math.isfinite(float(minimum_snr_db)):
        return EvidenceDecision("WEAK_SIGNAL", "invalid_snr_threshold")

    if roi_count < required_rois:
        return EvidenceDecision("WEAK_SIGNAL", "partial_roi_coverage")

    if snr_db is None or not math.isfinite(float(snr_db)):
        return EvidenceDecision("WEAK_SIGNAL", "snr_unavailable")

    if float(snr_db) < minimum_snr_db:
        return EvidenceDecision("WEAK_SIGNAL", "snr_below_threshold")

    return EvidenceDecision("GOOD", "all_evidence_checks_passed")
