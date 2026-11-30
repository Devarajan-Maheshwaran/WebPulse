"""Helpers for reading Gemini Live usage snapshots without double-counting."""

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
