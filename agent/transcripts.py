"""Utilities for merging Gemini Live incremental transcription events."""


def read_transcript(envelope, field):
    """Read a transcription from a string or an object with a text field."""
    if not isinstance(envelope, dict):
        return ""
    value = envelope.get(field)
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict) and isinstance(value.get("text"), str):
        return value["text"].strip()
    return ""


def merge_transcript_text(current, addition):
    """Merge cumulative snapshots or incremental chunks without overlap duplication."""
    current = str(current or "").strip()
    addition = str(addition or "").strip()
    if not addition:
        return current
    if not current:
        return addition
    if addition.startswith(current):
        return addition
    if current.startswith(addition) or current.endswith(addition):
        return current

    max_overlap = min(len(current), len(addition))
    for overlap in range(max_overlap, 0, -1):
        if current[-overlap:].casefold() == addition[:overlap].casefold():
            return (current + addition[overlap:]).strip()
    return f"{current} {addition}".strip()
