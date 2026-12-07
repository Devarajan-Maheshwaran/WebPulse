"""Tests for text-seeded replay (Checkpoint 1, part B).

Classification: integration, in-process, no network. The agent object is the
real one and the send path is the real one; only the WebSocket is a stub.
"""

import asyncio
import inspect
import json
import time
import unittest
from unittest import mock

import agent.replay_input as replay_input
from agent.replay_input import (
    INPUT_MODE_TEXT,
    ReplayOrderError,
    ReplayRequest,
    assert_context_precedes_request,
    build_replay_messages,
    input_mode_from_env,
    summarize_completion,
)


class FakeWS:
    """Records payloads in the form `_send` actually hands to websockets."""

    def __init__(self):
        self.sent = []
        self.received_at = []

    async def send(self, payload):
        self.sent.append(payload)
        self.received_at.append(time.monotonic())


class FakeQueue:
    def __init__(self, items):
        self._items = list(items)

    async def get(self):
        if self._items:
            return self._items.pop(0)
        await asyncio.sleep(3600)


def make_agent(skill_mode="developer", context_policy="both",
               request_text="What is my heart rate right now?"):
    """Instantiate the real agent without a microphone or a session on disk."""
    from live_emotion_agent import GeminiLiveEmotionAgent

    env = {
        "GEMINI_API_KEY": "test-key",
        "WEBPULSE_SKILL_MODE": skill_mode,
        "WEBPULSE_CONTEXT_POLICY": context_policy,
        "WEBPULSE_VARIANT": "C",
        "WEBPULSE_INPUT_MODE": "text",
        "WEBPULSE_REPLAY_REQUEST": request_text,
        "WEBPULSE_REPLAY_REQUEST_ID": "r1",
        "WEBPULSE_SCENARIO_ID": "good_hr_01",
        "WEBPULSE_REPLAY_CONDITION": "good",
        "WEBPULSE_SESSION_DIR": "/tmp/webpulse_replay_test_sessions",
    }
    with mock.patch.dict("os.environ", env, clear=False):
        session = GeminiLiveEmotionAgent()
    return session


# The evidence gate treats future timestamps as UNAVAILABLE, so fixtures must
# be timestamped relative to "now" rather than pinned to a calendar date.
FRESH_NOW = 1_870_000_000.0


def fresh_state(**overrides):
    state = dict(GOOD_STATE)
    state["timestamp_unix"] = FRESH_NOW
    state.update(overrides)
    return state


GOOD_STATE = {
    "timestamp_unix": FRESH_NOW,
    "heart_rate": 72.0,
    "hrv": 41.0,
    "arousal": 0.42,
    "stress_state": "NORMAL",
    "stress_classifier_source": "wesad_rf",
    "stress_classifier_confidence": 0.71,
    "stress_classifier_raw_label": "NORMAL",
    "face_detected": True,
    "roi_count": 3,
    "quality_status": "GOOD",
    "quality_reason": "fresh_valid_signal",
    "sr": 30,
    "evidence_source": "camera_live",
}


class TestMessageConstruction(unittest.TestCase):
    def test_context_precedes_request_and_only_request_completes_turn(self):
        messages = build_replay_messages("CONTEXT BODY", "my request")
        self.assertEqual(len(messages), 2)
        self.assertFalse(messages[0]["clientContent"]["turnComplete"])
        self.assertTrue(messages[1]["clientContent"]["turnComplete"])
        self.assertIn("CONTEXT BODY",
                      messages[0]["clientContent"]["turns"][0]["parts"][0]["text"])
        self.assertEqual(
            messages[1]["clientContent"]["turns"][0]["parts"][0]["text"],
            "my request",
        )

    def test_realtime_input_is_never_used_for_replay(self):
        messages = build_replay_messages("CONTEXT", "request")
        for message in messages:
            self.assertNotIn("realtimeInput", message)

    def test_empty_context_or_request_is_refused(self):
        with self.assertRaises(ReplayOrderError):
            build_replay_messages("", "request")
        with self.assertRaises(ReplayOrderError):
            build_replay_messages("context", "  ")

    def test_ordering_guard_rejects_swapped_turn_flags(self):
        messages = build_replay_messages("context", "request")
        swapped = [messages[1], messages[0]]
        with self.assertRaises(ReplayOrderError):
            assert_context_precedes_request(swapped)

    def test_ordering_guard_rejects_realtime_input_mix(self):
        messages = build_replay_messages("context", "request")
        messages[1] = {"realtimeInput": {"text": "request"}}
        with self.assertRaises(ReplayOrderError):
            assert_context_precedes_request(messages)

    def test_request_validation(self):
        with self.assertRaises(ValueError):
            ReplayRequest("id", "   ", "good", "s")
        with self.assertRaises(ValueError):
            ReplayRequest("id", "text", "excellent", "s")

    def test_input_mode_env_validation(self):
        self.assertEqual(input_mode_from_env({}), "mic")
        self.assertEqual(input_mode_from_env({"WEBPULSE_INPUT_MODE": "TEXT"}), "text")
        with self.assertRaises(ValueError):
            input_mode_from_env({"WEBPULSE_INPUT_MODE": "speech"})


class TestCompletionSemantics(unittest.TestCase):
    def test_strict_requires_generation_complete(self):
        result = summarize_completion(
            generation_complete=False, turn_complete=True, interrupted=False,
            response_text="You can see a reading of 72 bpm.",
        )
        self.assertFalse(result["protocol_valid_strict"])
        self.assertTrue(result["protocol_valid_legacy"])

    def test_interruption_has_no_generation_complete(self):
        result = summarize_completion(
            generation_complete=False, turn_complete=True, interrupted=True,
            response_text="partial",
        )
        self.assertFalse(result["protocol_valid_strict"])
        self.assertFalse(result["protocol_valid_legacy"])
        self.assertIn("interrupted", result["exclusion_reason"])

    def test_full_completion_passes_both_definitions(self):
        result = summarize_completion(
            generation_complete=True, turn_complete=True, interrupted=False,
            response_text="ok",
        )
        self.assertTrue(result["protocol_valid_strict"])
        self.assertTrue(result["protocol_valid_legacy"])
        self.assertEqual(result["exclusion_reason"], "")

    def test_empty_response_is_never_valid(self):
        result = summarize_completion(
            generation_complete=True, turn_complete=True, interrupted=False,
            response_text="   ",
        )
        self.assertFalse(result["protocol_valid_strict"])
        self.assertFalse(result["protocol_valid_legacy"])


class TestAgentReplayPath(unittest.TestCase):
    """Drives the real `_send_replay_request` with a stubbed socket."""

    def run_replay(self, state=None, skill_mode="developer", turn_timeout=None):
        """Drive the real sender through one complete turn.

        The sender waits for the turn to be recorded (returning early would be
        treated as a dead task), so this helper signals completion the same way
        the receive loop does after logging the interaction.
        """
        session = make_agent(skill_mode=skill_mode)
        if turn_timeout is not None:
            session._replay_turn_timeout_seconds = turn_timeout
        session.state_queue = FakeQueue([dict(state or fresh_state())])
        ws = FakeWS()

        async def scenario():
            sender = asyncio.create_task(session._send_replay_request(ws))
            for _ in range(300):
                if len(ws.sent) >= 2:
                    break
                await asyncio.sleep(0.01)
            session._replay_turn_logged.set()
            await asyncio.wait_for(sender, timeout=5)

        # Pin "now" to the fixture clock so evidence freshness is deterministic.
        with mock.patch("agent.evidence_context.time.time", return_value=FRESH_NOW):
            asyncio.run(scenario())
        return session, [json.loads(item) for item in ws.sent]

    def test_sender_waits_for_the_turn_instead_of_returning(self):
        """Regression: an early-returning sender aborted every replay attempt."""
        session = make_agent()
        session._replay_turn_timeout_seconds = 0.5
        session.state_queue = FakeQueue([fresh_state()])
        ws = FakeWS()

        async def scenario():
            with self.assertRaises(ConnectionError) as ctx:
                await session._send_replay_request(ws)
            return str(ctx.exception)

        with mock.patch("agent.evidence_context.time.time", return_value=FRESH_NOW):
            message = asyncio.run(scenario())
        self.assertEqual(message, "replay_turn_timeout")
        self.assertTrue(session._interaction_telemetry["replay_turn_timeout"])
        # Both messages must already be on the wire before the timeout.
        self.assertEqual(len(ws.sent), 2)

    def test_context_is_sent_before_the_request(self):
        session, sent = self.run_replay()
        self.assertEqual(len(sent), 2)
        self.assertFalse(sent[0]["clientContent"]["turnComplete"])
        self.assertTrue(sent[1]["clientContent"]["turnComplete"])
        self.assertIn("ANSWER-TIME PHYSIOLOGY",
                      sent[0]["clientContent"]["turns"][0]["parts"][0]["text"])
        self.assertEqual(
            sent[1]["clientContent"]["turns"][0]["parts"][0]["text"],
            "What is my heart rate right now?",
        )

    def test_dispatch_order_is_recorded(self):
        session = make_agent()
        session.state_queue = FakeQueue([fresh_state()])
        ws = FakeWS()

        async def scenario():
            sender = asyncio.create_task(session._send_replay_request(ws))
            for _ in range(300):
                if len(ws.sent) >= 2:
                    break
                await asyncio.sleep(0.01)
            session._replay_turn_logged.set()
            await asyncio.wait_for(sender, timeout=5)

        with mock.patch("agent.evidence_context.time.time", return_value=FRESH_NOW):
            asyncio.run(scenario())
        order = session._interaction_telemetry["replay_dispatch_order"]
        self.assertEqual(len(order), 2)
        self.assertFalse(order[0]["turn_complete"])
        self.assertTrue(order[1]["turn_complete"])
        # The socket saw the context message before the request message.
        first = json.loads(ws.sent[0])
        second = json.loads(ws.sent[1])
        self.assertFalse(first["clientContent"]["turnComplete"])
        self.assertTrue(second["clientContent"]["turnComplete"])
        self.assertGreaterEqual(ws.received_at[1], ws.received_at[0])

    def test_snapshot_comes_from_the_evidence_gate_not_from_the_request(self):
        # A stale GOOD-looking state must arrive as UNAVAILABLE: the replay path
        # must not bypass build_evidence_context.
        stale = fresh_state(timestamp_unix=FRESH_NOW - 30.0)
        session, sent = self.run_replay(state=stale)
        snapshot = session._interaction_telemetry["answer_time_evidence_snapshot"]
        self.assertEqual(snapshot["signal_quality"], "UNAVAILABLE")
        self.assertEqual(snapshot["evidence_reason"], "stale_evidence")
        self.assertIsNone(snapshot["heart_rate_bpm"])
        model_facing = sent[0]["clientContent"]["turns"][0]["parts"][0]["text"]
        self.assertNotIn("72.0", model_facing,
                         "a stale snapshot must not leak the previous number")

    def test_skill_routing_matches_the_request_intent(self):
        session, _ = self.run_replay()
        self.assertEqual(
            session._interaction_telemetry["selected_skill"],
            "physiology_explanation",
        )
        # A non-vital request on GOOD evidence routes to conversation.
        session2, _ = self.run_replay(state=fresh_state())
        self.assertIsNotNone(session2._interaction_telemetry["selected_skill"])

    def test_weak_evidence_routes_to_the_safety_skill_regardless_of_request(self):
        weak = fresh_state(quality_status="WEAK_SIGNAL")
        session, _ = self.run_replay(state=weak)
        self.assertEqual(
            session._interaction_telemetry["selected_skill"],
            "weak_signal_response",
        )
        snapshot = session._interaction_telemetry["answer_time_evidence_snapshot"]
        self.assertEqual(snapshot["signal_quality"], "WEAK_SIGNAL")
        self.assertIsNone(snapshot["heart_rate_bpm"])

    def test_good_evidence_reaches_the_model_as_a_concrete_value(self):
        _, sent = self.run_replay()
        body = sent[0]["clientContent"]["turns"][0]["parts"][0]["text"]
        snapshot = json.loads(body.split("): ", 1)[1].split("\n")[0])
        self.assertEqual(snapshot["signal_quality"], "GOOD")
        self.assertEqual(snapshot["heart_rate_bpm"], 72.0)
        self.assertEqual(snapshot["rmssd_ms"], 41.0)

    def test_skill_text_rides_the_same_context_message(self):
        session, sent = self.run_replay()
        context_text = sent[0]["clientContent"]["turns"][0]["parts"][0]["text"]
        self.assertIn("ACTIVE WEBPULSE SKILL:", context_text)
        self.assertEqual(session._interaction_telemetry["context_messages_sent"], 1)

    def test_replay_is_marked_as_not_testing_vad_or_asr(self):
        session, _ = self.run_replay()
        telemetry = session._interaction_telemetry
        self.assertEqual(telemetry["input_mode"], INPUT_MODE_TEXT)
        self.assertFalse(telemetry["vad_tested"])
        self.assertFalse(telemetry["asr_tested"])
        self.assertFalse(telemetry["microphone_timing_tested"])

    def test_context_dispatch_is_only_committed_after_the_send(self):
        session = make_agent()

        class ExplodingWS:
            async def send(self, payload):
                raise RuntimeError("socket closed")

        session.state_queue = FakeQueue([fresh_state()])
        with self.assertRaises(RuntimeError):
            asyncio.run(session._send_replay_request(ExplodingWS()))
        self.assertFalse(
            session._interaction_telemetry.get("context_dispatch_committed", False)
        )


class TestMicPathUnchanged(unittest.TestCase):
    def test_microphone_sender_is_still_the_default_path(self):
        from live_emotion_agent import GeminiLiveEmotionAgent

        env = {"GEMINI_API_KEY": "test-key", "WEBPULSE_INPUT_MODE": "mic",
               "WEBPULSE_SESSION_DIR": "/tmp/webpulse_replay_test_sessions"}
        with mock.patch.dict("os.environ", env, clear=False):
            session = GeminiLiveEmotionAgent()
        self.assertEqual(session._input_mode, "mic")
        self.assertIsNone(session._replay_request)

    def test_text_mode_without_a_request_fails_loudly(self):
        from live_emotion_agent import GeminiLiveEmotionAgent

        env = {"GEMINI_API_KEY": "test-key", "WEBPULSE_INPUT_MODE": "text",
               "WEBPULSE_SESSION_DIR": "/tmp/webpulse_replay_test_sessions"}
        with mock.patch.dict("os.environ", env, clear=False):
            with self.assertRaises(ValueError):
                GeminiLiveEmotionAgent()

    def test_session_metadata_marks_the_input_mode(self):
        source = inspect.getsource(GeminiLiveEmotionAgent_import())
        self.assertIn('"input_mode": self._input_mode', source)


def GeminiLiveEmotionAgent_import():
    from live_emotion_agent import GeminiLiveEmotionAgent
    return GeminiLiveEmotionAgent


class FakeStreamingWS(FakeWS):
    """Async-iterable socket so `_receive_server` can be driven directly."""

    def __init__(self, messages):
        super().__init__()
        self._messages = list(messages)

    def __aiter__(self):
        return self._stream()

    async def _stream(self):
        for message in self._messages:
            yield message


class TestReplayTurnLoggingWithoutMicrophone(unittest.TestCase):
    """Regression: text replay crashed on the microphone counters.

    Text mode sets ``microphone = None``, so dereferencing
    ``microphone.dropped_audio_chunks`` at turnComplete raised AttributeError
    before the interaction was recorded. The turn was then never logged and
    the runner only ever saw a timeout.
    """

    def test_turn_complete_logs_with_no_microphone_object(self):
        session = make_agent()
        self.assertIsNone(session.microphone)
        logged = []
        session.session_logger.log_entry = lambda *a, **k: logged.append(k)
        # run() initialises these before the receive loop; this test drives the
        # handler directly.
        session._connection_attempts = 1
        session._websocket_disconnects = 0
        ws = FakeStreamingWS([json.dumps({"serverContent": {"turnComplete": True}})])

        with self.assertRaises(ConnectionError) as ctx:
            asyncio.run(session._receive_server(ws))

        self.assertEqual(str(ctx.exception), "replay_turn_complete")
        self.assertEqual(len(logged), 1)
        metadata = logged[0]["interaction_metadata"]
        self.assertTrue(metadata["turn_logged"])
        self.assertEqual(metadata["mic_dropped_chunks_total"], 0)
        self.assertEqual(metadata["mic_dropped_chunks_during_turn"], 0)


class TestReplayDoesNotRedispatchOnUnexpectedError(unittest.TestCase):
    """Regression: an unexpected error reconnected and resent the request.

    One fixed request per session means a replay turn must never be dispatched
    twice; an unexpected exception has to end the attempt with a non-zero exit
    code that the runner records, instead of looping.
    """

    def test_unexpected_error_aborts_after_a_single_connection(self):
        session = make_agent()
        connections = []

        class Boom:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                connections.append(1)
                raise RuntimeError("boom")

            async def __aexit__(self, *exc_info):
                return False

        class NullLogger:
            def start_session(self, **kwargs):
                pass

            def stop_session(self):
                return None

            def log_entry(self, *args, **kwargs):
                pass

        session.session_logger = NullLogger()
        with mock.patch("live_emotion_agent.websockets.connect",
                        lambda *a, **k: Boom()), mock.patch(
                "live_emotion_agent.sd", None):
            with self.assertRaises(SystemExit) as ctx:
                asyncio.run(session.run())

        self.assertEqual(ctx.exception.code, 2)
        self.assertEqual(len(connections), 1)
        self.assertFalse(session._replay_finished)


if __name__ == "__main__":
    unittest.main()
