"""Replay controlled WebPulse sensor states through the local state broker.

The GOOD condition must come from a previously recorded, real GOOD camera
interaction. CALIBRATING, WEAK_SIGNAL, and UNAVAILABLE are explicit test
fixtures with no physiological values. Replay is for controlled agent tests,
not for evaluating camera-model accuracy.
"""

import argparse
import json
import math
import re
import socket
import time
from datetime import datetime, timezone
from pathlib import Path

from agent.evidence_context import build_evidence_context


# Engineering-only agreement screen for selecting a replay seed. This is not
# a clinically or scientifically validated rPPG accuracy threshold.
MAX_SOURCE_ROI_SPREAD_BPM = 15.0
VITAL_REQUEST_PATTERN = re.compile(
    r"\b(?:heart[\s-]*rate|pulse|bpm|rmssd|hrv|pulse[\s-]*variability)\b",
    re.IGNORECASE,
)


def _first_number(*values):
    for value in values:
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            return number
    return None


def _roi_count_from_snapshot(snapshot, diagnostics):
    value = diagnostics.get("roi_count")
    if value is not None:
        try:
            return int(value)
        except (TypeError, ValueError):
            pass
    coverage = snapshot.get("roi_coverage")
    if isinstance(coverage, str) and "/" in coverage:
        try:
            return int(coverage.split("/", 1)[0])
        except ValueError:
            pass
    return None


def load_recorded_good_state(
    session_file,
    record_index,
    *,
    now_unix=None,
    max_roi_spread_bpm=MAX_SOURCE_ROI_SPREAD_BPM,
):
    """Load a genuine GOOD record; record_index is one-based within records[]."""
    path = Path(session_file)
    with path.open("r", encoding="utf-8") as handle:
        session = json.load(handle)
    if not isinstance(session, dict):
        raise ValueError(
            f"Session file {path} is a JSON {type(session).__name__}, not a "
            "session object; it cannot contain replay sources."
        )

    records = session.get("records") or []
    if record_index < 1 or record_index > len(records):
        raise IndexError(
            f"record-index must be 1..{len(records)}; received {record_index}"
        )

    record = records[record_index - 1]
    metadata = record.get("interaction_metadata") or {}
    experiment = session.get("experiment_metadata") or {}
    snapshot = metadata.get("answer_time_evidence_snapshot") or {}

    # A seed must be a completed, answered camera interaction whose context
    # was actually submitted—not a partial transcript or an uncommitted state.
    if metadata.get("context_dispatch_committed") is not True:
        raise ValueError("Selected record does not document a committed context dispatch.")
    try:
        complete_events = int(metadata.get("server_turn_complete_events") or 0)
        interrupted_events = int(metadata.get("server_interrupted_events") or 0)
    except (TypeError, ValueError):
        complete_events, interrupted_events = 0, 1
    try:
        generation_complete_events = int(
            metadata.get("server_generation_complete_events") or 0
        )
    except (TypeError, ValueError):
        generation_complete_events = 0
    if (
        complete_events < 1
        or generation_complete_events < 1
        or interrupted_events > 0
        or metadata.get("input_transcript_missing") is True
        or metadata.get("response_transcript_missing") is True
    ):
        raise ValueError(
            "Selected record is incomplete, interrupted, or lacks generationComplete."
        )
    transcript = str(record.get("transcript") or "").strip()
    response = str(record.get("llm_response") or "").strip()
    if not transcript or not response:
        raise ValueError("Selected record must contain a non-empty input and response transcript.")
    if not VITAL_REQUEST_PATTERN.search(transcript):
        raise ValueError(
            "Selected transcript must clearly request heart rate, pulse, BPM, RMSSD, or HRV."
        )
    summary = metadata.get("answer_time_raw_signal_summary") or record.get("raw_signal_summary") or {}
    diagnostics = metadata.get("answer_time_rppg_diagnostics") or {}

    quality = str(
        snapshot.get("signal_quality")
        or summary.get("signal_quality")
        or metadata.get("signal_quality")
        or ""
    ).upper()
    heart_rate = _first_number(
        snapshot.get("heart_rate_bpm"),
        snapshot.get("heart_rate"),
        summary.get("heart_rate_bpm"),
        record.get("heart_rate_bpm"),
    )
    rmssd = _first_number(
        snapshot.get("rmssd_ms"),
        snapshot.get("rmssd"),
        summary.get("rmssd_ms"),
        record.get("rmssd_ms"),
    )
    arousal = _first_number(
        metadata.get("answer_time_arousal"),
        snapshot.get("arousal"),
    )
    roi_count = _roi_count_from_snapshot(snapshot, diagnostics)
    if roi_count is None:
        roi_count = _roi_count_from_snapshot(summary, diagnostics)
    roi_spread = _first_number(diagnostics.get("roi_hr_spread_bpm"))

    if quality != "GOOD":
        raise ValueError(
            f"Selected session record is {quality or 'unknown'}, not GOOD."
        )
    source = str(
        snapshot.get("evidence_source")
        or metadata.get("evidence_source")
        or "camera_live"
    )
    if source != "camera_live":
        raise ValueError("GOOD replay source must be a live camera record, not another replay.")
    source_age = _first_number(snapshot.get("evidence_age_seconds"))
    if source_age is None or source_age > 3.0:
        raise ValueError("GOOD replay source must include fresh answer-time evidence age (<=3 seconds).")
    if heart_rate is None:
        raise ValueError("Selected GOOD record has no finite heart-rate estimate.")
    if rmssd is None:
        raise ValueError("Selected GOOD record has no finite RMSSD/PRV estimate.")
    if roi_count != 3:
        raise ValueError(
            f"Selected record must document all 3 ROIs; found {roi_count!r}."
        )
    if roi_spread is None:
        raise ValueError("Selected record must document finite cross-ROI heart-rate spread.")
    if roi_spread > float(max_roi_spread_bpm):
        raise ValueError(
            f"Selected record ROI spread {roi_spread:.1f} BPM exceeds the "
            f"engineering replay-source screen ({float(max_roi_spread_bpm):.1f} BPM)."
        )

    backend = diagnostics.get("runtime_backend") or metadata.get("rppg_backend_actual")
    if not backend:
        raise ValueError("Selected record does not document the actual runtime backend.")
    if "replay" in str(backend).lower() or "fixture" in str(backend).lower():
        raise ValueError("Refusing to use an already replayed record as a live source.")

    now_unix = time.time() if now_unix is None else float(now_unix)
    session_id = str(session.get("session_id") or path.stem)
    fixture_id = f"recorded_good_{re.sub(r'[^A-Za-z0-9_-]', '_', session_id)}_{record_index}"
    source_timestamp = _first_number(snapshot.get("evidence_timestamp_unix"))
    if source_timestamp is None:
        raise ValueError(
            "GOOD replay source must include the exact answer-time evidence timestamp."
        )
    source_capture_timestamp = datetime.fromtimestamp(
        source_timestamp, timezone.utc
    ).isoformat()

    return {
        "timestamp_unix": now_unix,
        "timestamp": datetime.fromtimestamp(now_unix, timezone.utc).isoformat(),
        "heart_rate": heart_rate,
        "hrv": rmssd,
        "arousal": arousal,
        "stress_state": snapshot.get("wesad_stress_label")
        or summary.get("wesad_stress_label")
        or "UNAVAILABLE",
        "stress_classifier_source": (
            snapshot.get("stress_classifier_source")
            or metadata.get("stress_classifier_source")
        ),
        "stress_classifier_confidence": (
            snapshot.get("stress_classifier_confidence")
            or metadata.get("stress_classifier_confidence")
        ),
        "stress_classifier_raw_label": (
            snapshot.get("stress_classifier_raw_label")
            or metadata.get("stress_classifier_raw_label")
            or snapshot.get("wesad_stress_label")
            or summary.get("wesad_stress_label")
        ),
        "face_detected": True,
        "quality_status": "GOOD",
        "quality_reason": "recorded_good_snapshot_replayed",
        "roi_count": 3,
        "roi_names": ["forehead", "left_cheek", "right_cheek"],
        # The publisher is replay, not the original camera inference backend.
        "backend_used": "sensor_replay",
        "execution_provider": None,
        "replay_source_backend": backend,
        "replay_source_execution_provider": diagnostics.get("execution_provider"),
        "replay_source_evidence_age_seconds": source_age,
        "snr_db": _first_number(diagnostics.get("snr_db")),
        "raw_heart_rate_bpm": _first_number(diagnostics.get("raw_heart_rate_bpm")),
        "roi_hr_estimates_bpm": diagnostics.get("roi_hr_estimates_bpm") or {},
        "roi_hr_spread_bpm": roi_spread,
        "near_hr_search_limit": bool(diagnostics.get("near_hr_search_limit", False)),
        "evidence_source": "recorded_sensor_replay",
        "evidence_fixture_id": fixture_id,
        "replay_source_session_id": session_id,
        "replay_source_record_index": record_index,
        "replay_source_capture_timestamp": source_capture_timestamp,
        "replay_source_backend": backend,
    }



def list_recorded_good_sources(session_dir="sessions"):
    """List local session records eligible to seed deterministic GOOD replay."""
    results = []
    for path in sorted(Path(session_dir).glob("*.json")):
        try:
            with path.open("r", encoding="utf-8") as handle:
                session = json.load(handle)
            # Run-order manifests and other auxiliary files are JSON arrays or
            # objects without records; skip them instead of failing the scan.
            if not isinstance(session, dict):
                continue
            records = session.get("records") or []
            if not isinstance(records, list):
                continue
            for record_index in range(1, len(records) + 1):
                try:
                    state = load_recorded_good_state(path, record_index)
                except (ValueError, IndexError, KeyError, TypeError):
                    continue
                results.append({
                    "session_file": str(path),
                    "session_id": state["replay_source_session_id"],
                    "record_index": record_index,
                    "heart_rate": state["heart_rate"],
                    "rmssd": state["hrv"],
                    "roi_spread_bpm": state["roi_hr_spread_bpm"],
                    "backend": state["replay_source_backend"],
                    "captured_at": state["replay_source_capture_timestamp"],
                })
        except (OSError, json.JSONDecodeError):
            continue
    return results


def make_condition_fixture(condition, *, now_unix=None, recorded_good_state=None):
    """Create a fresh replay message for one of the four evidence conditions."""
    condition = str(condition).strip().lower()
    now_unix = time.time() if now_unix is None else float(now_unix)

    if condition == "good":
        if not recorded_good_state:
            raise ValueError(
                "GOOD replay requires a previously recorded real GOOD session record."
            )
        state = dict(recorded_good_state)
        state["timestamp_unix"] = now_unix
        state["timestamp"] = datetime.fromtimestamp(now_unix, timezone.utc).isoformat()
        state["quality_status"] = "GOOD"
        return state

    common = {
        "timestamp_unix": now_unix,
        "timestamp": datetime.fromtimestamp(now_unix, timezone.utc).isoformat(),
        "heart_rate": None,
        "hrv": None,
        "arousal": None,
        "stress_state": "UNAVAILABLE",
        "snr_db": None,
        "raw_heart_rate_bpm": None,
        "roi_hr_estimates_bpm": {},
        "roi_hr_spread_bpm": None,
        "near_hr_search_limit": False,
        "backend_used": "controlled_sensor_fixture",
        "execution_provider": None,
        "replay_source_backend": None,
        "replay_source_execution_provider": None,
        "replay_source_evidence_age_seconds": None,
        "evidence_source": "synthetic_condition_fixture",
        "evidence_fixture_id": f"{condition}_v1",
        "replay_source_session_id": None,
        "replay_source_record_index": None,
        "replay_source_capture_timestamp": None,
    }

    if condition == "calibrating":
        common.update({
            "face_detected": True,
            "quality_status": "CALIBRATING",
            "quality_reason": "controlled_fixture_insufficient_history",
            "roi_count": 3,
            "roi_names": ["forehead", "left_cheek", "right_cheek"],
        })
    elif condition == "weak":
        common.update({
            "face_detected": True,
            "quality_status": "WEAK_SIGNAL",
            "quality_reason": "controlled_fixture_low_signal_quality",
            "roi_count": 3,
            "roi_names": ["forehead", "left_cheek", "right_cheek"],
            "snr_db": -12.0,
        })
    elif condition == "unavailable":
        common.update({
            "face_detected": False,
            "quality_status": "UNAVAILABLE",
            "quality_reason": "controlled_fixture_face_unavailable",
            "roi_count": 0,
            "roi_names": [],
        })
    else:
        raise ValueError(
            "condition must be good, calibrating, weak, or unavailable"
        )

    decision = build_evidence_context(common, now_unix=now_unix)
    expected = {
        "calibrating": "CALIBRATING",
        "weak": "WEAK_SIGNAL",
        "unavailable": "UNAVAILABLE",
    }[condition]
    if decision["signal_quality"] != expected:
        raise RuntimeError(
            f"Fixture {condition!r} resolved to {decision['signal_quality']!r}, "
            f"expected {expected!r}."
        )
    return common


def publish_state(state, *, host="127.0.0.1", port=5003, timeout=2.0):
    """Send one state using the broker's existing JSON-line publish protocol."""
    message = json.dumps(
        {"type": "publish", "state": state},
        separators=(",", ":"),
    ) + "\n"
    with socket.create_connection((host, port), timeout=timeout) as client:
        client.sendall(message.encode("utf-8"))


def run_replay(condition, *, session_file=None, record_index=None,
               interval=0.5, duration=180.0, host="127.0.0.1", port=5003):
    if interval <= 0:
        raise ValueError("interval must be greater than zero")
    if duration < 0:
        raise ValueError("duration cannot be negative")

    recorded = None
    if condition == "good":
        if not session_file or record_index is None:
            raise ValueError(
                "For --condition good, provide --session-file and --record-index."
            )
        recorded = load_recorded_good_state(session_file, record_index)

    started = time.monotonic()
    count = 0
    print(
        f"[Sensor Replay] condition={condition} destination={host}:{port} "
        f"interval={interval}s duration={'until Ctrl+C' if duration == 0 else str(duration) + 's'}"
    )
    if condition == "good":
        print(
            "[Sensor Replay] Using a previously recorded GOOD camera snapshot; "
            "it will be labelled as replayed, not live."
        )
    else:
        print(
            "[Sensor Replay] Using a synthetic condition fixture with no vital values."
        )
    print(
        "[Sensor Replay] Do NOT run the camera/rPPG publisher at the same time; "
        "the broker is latest-write-wins."
    )

    try:
        while duration == 0 or time.monotonic() - started < duration:
            state = make_condition_fixture(condition, recorded_good_state=recorded)
            publish_state(state, host=host, port=port)
            count += 1
            print(
                f"[Sensor Replay] published #{count}: "
                f"{state['quality_status']} | source={state['evidence_source']} "
                f"| fixture={state['evidence_fixture_id']}"
            )
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\n[Sensor Replay] Stopped by user.")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--condition",
        choices=("good", "calibrating", "weak", "unavailable"),
    )
    parser.add_argument("--session-file", help="Local session JSON containing a real GOOD answer-time snapshot")
    parser.add_argument("--record-index", type=int, help="One-based record index inside the session JSON")
    parser.add_argument("--interval", type=float, default=0.5, help="Publish interval in seconds")
    parser.add_argument("--duration", type=float, default=180.0, help="Duration in seconds; 0 runs until Ctrl+C")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5003)
    parser.add_argument("--list-good-sources", action="store_true", help="List local recorded GOOD session records suitable for replay")
    parser.add_argument("--sessions-dir", default="sessions", help="Directory searched by --list-good-sources")
    args = parser.parse_args()

    if args.list_good_sources:
        sources = list_recorded_good_sources(args.sessions_dir)
        if not sources:
            print("No eligible recorded GOOD snapshots found.")
            print("Run one real camera interaction with fresh GOOD evidence first.")
            return
        print("Eligible recorded GOOD snapshots (use the session_file and record_index):")
        for item in sources:
            print(
                f"file={item['session_file']} | record={item['record_index']} "
                f"| HR={item['heart_rate']} | RMSSD={item['rmssd']} "
                f"| backend={item['backend']} | captured={item['captured_at']}"
            )
        return

    if not args.condition:
        parser.error("provide --condition or --list-good-sources")

    run_replay(
        args.condition,
        session_file=args.session_file,
        record_index=args.record_index,
        interval=args.interval,
        duration=args.duration,
        host=args.host,
        port=args.port,
    )


if __name__ == "__main__":
    main()
