"""Helpers for reading Gemini Live usage snapshots without double-counting."""

import time

NUMERIC_USAGE_FIELDS = (
    "promptTokenCount",
    "responseTokenCount",
    "candidatesTokenCount",
    "totalTokenCount",
    "cachedContentTokenCount",
    "toolUsePromptTokenCount",
    "thoughtsTokenCount",
)


def extract_usage_snapshot(server_message):
    """Normalize top-level Live API usageMetadata; return None when absent."""
    if not isinstance(server_message, dict):
        return None
    raw = server_message.get("usageMetadata")
    if not isinstance(raw, dict):
        return None
    snapshot = {}
    for field in NUMERIC_USAGE_FIELDS:
        value = raw.get(field)
        try:
            snapshot[field] = int(value) if value is not None else None
        except (TypeError, ValueError):
            snapshot[field] = None
    # Keep modality breakdowns so raw telemetry remains auditable.
    for field in ("promptTokensDetails", "responseTokensDetails",
                  "cacheTokensDetails", "toolUsePromptTokensDetails"):
        if field in raw:
            snapshot[field] = raw[field]
    return snapshot


def usage_snapshot_delta(current, previous=None):
    """Difference between cumulative session snapshots, with reset handling."""
    if current is None:
        return None
    result = {}
    for field in NUMERIC_USAGE_FIELDS:
        now = current.get(field)
        before = previous.get(field) if isinstance(previous, dict) else None
        if now is None:
            result[field] = None
        elif before is None or now < before:
            result[field] = now
        else:
            result[field] = now - before
    return result

def context_dispatch_signature(context):
    """Build a stable semantic signature, excluding continuously changing age."""
    context = dict(context or {})
    return tuple(sorted(
        (key, value) for key, value in context.items()
        if key != "evidence_age_seconds"
    ))


def should_send_context(context, previous_signature=None, force=False):
    """Return whether context differs from the last successfully sent snapshot."""
    return bool(force) or context_dispatch_signature(context) != previous_signature


async def send_context_and_record(
    send_callable,
    websocket,
    payload,
    telemetry,
    *,
    payload_bytes,
    dispatch_metadata,
):
    """Send context first; commit 'sent' telemetry only after send succeeds.

    A failed WebSocket send must not advance counters or replace the evidence
    snapshot that was actually delivered to the model.
    """
    await send_callable(websocket, payload)

    telemetry["context_messages_sent"] = (
        telemetry.get("context_messages_sent", 0) + 1
    )
    telemetry["context_payload_bytes"] = (
        telemetry.get("context_payload_bytes", 0) + int(payload_bytes)
    )
    telemetry["context_payload_bytes_scope"] = (
        "serialized_clientContent_json_utf8_excluding_wire_overhead"
    )
    metadata = dict(dispatch_metadata or {})
    reason = metadata.get("context_dispatch_reason")
    if reason:
        reasons = list(telemetry.get("context_dispatch_reasons", []))
        reasons.append(reason)
        telemetry["context_dispatch_reasons"] = reasons
        if reason == "speech_start":
            telemetry["context_speech_start_sent"] = True
        elif reason == "speech_end":
            telemetry["context_speech_end_sent"] = True
    # Per-dispatch audit record. The flat answer_time_* keys above retain
    # last-write-wins semantics for backward compatibility with the ablation
    # analyzer; this list preserves every committed dispatch (reason, bytes,
    # and the answer-time snapshot as sent) so a speech-start snapshot is not
    # lost when a speech-end dispatch follows it in the same turn.
    snapshot = metadata.get("answer_time_evidence_snapshot")
    dispatch_record = {
        "reason": reason,
        "dispatched_at_unix": time.time(),
        "context_payload_bytes": int(payload_bytes),
        "signal_quality": (
            snapshot.get("signal_quality") if isinstance(snapshot, dict) else None
        ),
        "evidence_source": metadata.get("evidence_source"),
        "evidence_fixture_id": metadata.get("evidence_fixture_id"),
        "selected_skill": metadata.get("selected_skill"),
        "answer_time_evidence_snapshot": snapshot,
    }
    dispatches = list(telemetry.get("context_dispatches", []))
    dispatches.append(dispatch_record)
    telemetry["context_dispatches"] = dispatches
    telemetry.update(metadata)

