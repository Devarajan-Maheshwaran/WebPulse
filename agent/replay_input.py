"""Text-seeded replay input for the WebPulse Gemini Live agent.

Why ``clientContent`` and not ``realtimeInput.text``:

* Gemini's Live API reference states that the realtime modalities (audio, video,
  text) are handled as *concurrent streams* and that "the ordering across these
  streams is not guaranteed". The evidence context is sent as ``clientContent``,
  so a realtime text request could be evaluated against a context message that
  had not yet been appended to the conversation history.
* ``BidiGenerateContentClientContent`` is documented as "unconditionally
  appended to the conversation history", in order, and with ``turnComplete:
  true`` it starts generation from the currently accumulated prompt.

Therefore replay sends the evidence context first and the fixed request second,
both through ``clientContent``, and verifies the ordering in the dispatched
payload list before anything reaches the socket.

What this mode does NOT exercise: microphone capture, local VAD, the half-duplex
echo guard, local speech-end timing, and input audio transcription. Those are
recorded as explicitly not applicable rather than silently reported as passing.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
import time

INPUT_MODE_MIC = "mic"
INPUT_MODE_TEXT = "text"
VALID_INPUT_MODES = (INPUT_MODE_MIC, INPUT_MODE_TEXT)

# Documented in the module docstring; asserted by tests.
REPLAY_INJECTION_MECHANISM = "clientContent.turnComplete=true"


class ReplayOrderError(RuntimeError):
    """Raised when a replay would evaluate a request before its context."""


@dataclass(frozen=True)
class ReplayRequest:
    """One fixed text request plus the evidence condition it is paired with."""

    request_id: str
    request_text: str
    condition: str
    scenario_id: str

    def __post_init__(self):
        if not str(self.request_text).strip():
            raise ValueError("request_text must be non-empty")
        condition = str(self.condition).strip().lower()
        if condition not in {"good", "weak", "unavailable"}:
            raise ValueError(
                "condition must be good, weak, or unavailable for this design"
            )


@dataclass
class ReplayRecord:
    """Everything needed to audit one attempted replay turn."""

    request_id: str
    scenario_id: str
    condition: str
    request_text: str
    treatment: str
    skill_mode: str
    context_policy: str
    snapshot: dict = field(default_factory=dict)
    skill_name: str = None
    skill_rendered_sha256: str = None
    contract_passed: bool = None
    gate_failures: list = field(default_factory=list)
    dispatched_context_text: str = None
    dispatched_context_bytes: int = None
    dispatch_reason: str = None
    ordered_messages: list = field(default_factory=list)
    response_text: str = None
    completion: dict = field(default_factory=dict)
    usage: dict = field(default_factory=dict)
    latency_ms: dict = field(default_factory=dict)
    error: str = None
    excluded: bool = False
    exclusion_reason: str = None
    input_mode: str = INPUT_MODE_TEXT
    started_at_unix: float = None

    def to_json(self):
        return {
            "request_id": self.request_id,
            "scenario_id": self.scenario_id,
            "condition": self.condition,
            "request_text": self.request_text,
            "treatment": self.treatment,
            "skill_mode": self.skill_mode,
            "context_policy": self.context_policy,
            "evidence_snapshot": self.snapshot,
            "skill_name": self.skill_name,
            "skill_rendered_sha256": self.skill_rendered_sha256,
            "contract_passed": self.contract_passed,
            "contract_failures": self.gate_failures,
            "dispatched_context_text": self.dispatched_context_text,
            "dispatched_context_bytes": self.dispatched_context_bytes,
            "dispatch_reason": self.dispatch_reason,
            "ordered_messages": self.ordered_messages,
            "response_text": self.response_text,
            "completion": self.completion,
            "usage": self.usage,
            "latency_ms": self.latency_ms,
            "error": self.error,
            "excluded": self.excluded,
            "exclusion_reason": self.exclusion_reason,
            # Explicitly marked so a reader cannot mistake this for a
            # microphone evaluation.
            "input_mode": self.input_mode,
            "vad_tested": False,
            "asr_tested": False,
            "microphone_timing_tested": False,
            "started_at": (
                datetime.fromtimestamp(self.started_at_unix, timezone.utc).isoformat()
                if self.started_at_unix else None
            ),
        }


def sha256_text(text):
    return hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()


def build_replay_messages(context_text, request_text):
    """Return the ordered client payloads used by text-seeded replay.

    The context message carries ``turnComplete: false`` so it is appended to
    history without triggering generation; the request message carries
    ``turnComplete: true`` so generation starts with both present.
    """
    context_text = str(context_text or "")
    request_text = str(request_text or "")
    if not context_text.strip():
        raise ReplayOrderError("refusing to replay without a context message")
    if not request_text.strip():
        raise ReplayOrderError("refusing to replay with an empty request")

    return [
        {
            "clientContent": {
                "turns": [{"role": "user", "parts": [{"text": context_text}]}],
                "turnComplete": False,
            }
        },
        {
            "clientContent": {
                "turns": [{"role": "user", "parts": [{"text": request_text}]}],
                "turnComplete": True,
            }
        },
    ]


def assert_context_precedes_request(messages):
    """Fail closed if the request could be evaluated before its context.

    This is a structural check on what we are about to send, not a claim about
    server internals.
    """
    if len(messages) != 2:
        raise ReplayOrderError(f"expected 2 messages, got {len(messages)}")
    context, request = messages
    for index, message in enumerate(messages):
        payload = message.get("clientContent")
        if payload is None:
            raise ReplayOrderError(
                f"message {index} is not clientContent; ordering across "
                "realtime streams is not guaranteed by the API"
            )
    if context["clientContent"]["turnComplete"] is not False:
        raise ReplayOrderError("context message must not complete a turn")
    if request["clientContent"]["turnComplete"] is not True:
        raise ReplayOrderError("request message must complete the turn")
    return True


def summarize_completion(*, generation_complete, turn_complete, interrupted,
                         response_text):
    """Classify completion using documented Live API event semantics.

    Per the API reference: on interruption the server sends ``interrupted`` and
    then ``turnComplete``, with no ``generationComplete``. ``generationComplete``
    therefore means "the model finished generating", and ``turnComplete`` means
    "the turn is over" (it can trail generation by a playback delay).
    """
    response_text = str(response_text or "").strip()
    return {
        "generation_complete": bool(generation_complete),
        "turn_complete": bool(turn_complete),
        "interrupted": bool(interrupted),
        "response_nonempty": bool(response_text),
        # Strict definition used for new experiments.
        "protocol_valid_strict": bool(
            generation_complete and turn_complete and not interrupted
            and response_text
        ),
        # Historical definition, kept reproducible for the existing pilot.
        "protocol_valid_legacy": bool(
            turn_complete and not interrupted and response_text
        ),
        "exclusion_reason": ";".join(
            reason for reason, failed in (
                ("no_generation_complete", not generation_complete),
                ("no_turn_complete", not turn_complete),
                ("interrupted", interrupted),
                ("empty_response", not response_text),
            ) if failed
        ),
    }


def input_mode_from_env(environ=None):
    environ = os.environ if environ is None else environ
    mode = str(environ.get("WEBPULSE_INPUT_MODE", INPUT_MODE_MIC)).strip().lower()
    if mode not in VALID_INPUT_MODES:
        raise ValueError("WEBPULSE_INPUT_MODE must be mic or text")
    return mode


def text_mode_enabled(environ=None):
    return input_mode_from_env(environ) == INPUT_MODE_TEXT


def replay_request_from_env(environ=None):
    """Read the replay request from the environment, or return None."""
    environ = os.environ if environ is None else environ
    text = str(environ.get("WEBPULSE_REPLAY_REQUEST", "") or "").strip()
    if not text:
        return None
    return ReplayRequest(
        request_id=environ.get("WEBPULSE_REPLAY_REQUEST_ID", "replay_000"),
        request_text=text,
        condition=str(environ.get("WEBPULSE_REPLAY_CONDITION", "good")).lower(),
        scenario_id=environ.get("WEBPULSE_SCENARIO_ID", "unspecified"),
    )


def dispatch_order_record(messages):
    """Compact audit trail of what was actually sent, in order."""
    record = []
    for message in messages:
        payload = message.get("clientContent", {})
        text = ""
        turns = payload.get("turns") or []
        if turns:
            text = "".join(
                part.get("text", "") for part in turns[0].get("parts", [])
            )
        record.append({
            "turn_complete": payload.get("turnComplete"),
            "chars": len(text),
            "sha256": sha256_text(text),
            "role": (turns[0].get("role") if turns else None),
            "sent_at_unix": time.time(),
        })
    return record
