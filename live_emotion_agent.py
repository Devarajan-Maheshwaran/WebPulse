"""Process 2: Gemini Live audio/context controller for WebPulse.

The active runtime uses one persistent Gemini Live WebSocket. The microphone
and speaker are owned by this process; camera/WESAD state arrives through the
localhost state broker. Legacy Whisper, HTTP LLM, and pyttsx3 paths are not
used here because they add a second turn-generation pipeline and latency.
"""

import asyncio
import base64
import collections
import json
import os
import threading
import time

import numpy as np
try:  # Audio device support is optional: text-seeded replay needs no device.
    import sounddevice as sd
except (ImportError, OSError):  # pragma: no cover - hardware dependent
    sd = None
import websockets
from dotenv import load_dotenv

from audio.valence import estimate_voice_valence, extract_audio_features
from agent.evidence_context import build_evidence_context
from agent.audio_gate import (
    should_dispatch_speech_end_context,
    should_forward_microphone_audio,
    should_record_voice_analysis,
)
from agent.skills import (
    detect_user_task,
    get_active_skill,
    render_skill,
    select_skill_name,
    skill_context_fields,
    skill_routing_enabled,
)
from agent.telemetry import (
    extract_usage_snapshot, usage_snapshot_delta,
    context_dispatch_signature, should_send_context,
    send_context_and_record,
)
from agent.transcripts import merge_transcript_text, read_transcript
from agent.replay_input import (
    INPUT_MODE_TEXT,
    build_replay_messages,
    assert_context_precedes_request,
    dispatch_order_record,
    replay_request_from_env,
    summarize_completion,
    text_mode_enabled,
)
from logging_.session_logger import SessionLogger


load_dotenv()

INPUT_RATE = 16_000
OUTPUT_RATE = 24_000
CHUNK_FRAMES = 640  # 40 ms of microphone audio
MIC_QUEUE_CHUNKS = 8  # at most 320 ms of queued input
STATE_INTERVAL_SECONDS = 1.0
# Keep the previously working local endpoint margin: the server-side Live VAD
# ends after 300 ms of silence, so speech-end context must be queued before it.
LOCAL_SPEECH_END_SECONDS = 0.18
PLAYBACK_ECHO_GUARD_SECONDS = 0.80
MODEL_NAME = os.getenv("GEMINI_LIVE_MODEL", "gemini-3.8-live-extended-thinking")
VOICE_NAME = os.getenv("GEMINI_LIVE_VOICE", "Puck")
WS_ENDPOINT = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
)

SYSTEM_INSTRUCTION = """
You are WebPulse, a warm, attentive spoken emotional-wellness companion.
Listen carefully and identify the user's intended task before answering. The
main tasks are: heart-rate measurement, pulse-variability explanation,
experimental physiological stress assessment, affect-signal interpretation,
emotional support, and ordinary conversation. Answer the task actually
requested; do not reduce every stress or emotion question to a refusal.

SELF-REPORT AND SENSOR ESTIMATES ARE DIFFERENT:
- A user's own description of their feelings is the primary evidence of their
  subjective emotional experience. Acknowledge it first and never contradict
  or overwrite it with a sensor label.
- WebPulse can provide experimental physiological stress and affect proxies.
  They are not direct measurements of a person's thoughts, feelings, or
  psychological diagnosis. Explain them as estimates, not facts about the
  person.
- If self-report and sensor proxy differ, state both clearly and explain that
  the signals measure different things. For example: "You said you feel
  anxious. The current HRV-based proxy is labelled CALM, but that does not
  rule out psychological anxiety; the camera signal may not capture it."
- Do not claim that sensors prove someone is calm, happy, anxious, stressed,
  sad, depressed, or healthy.

STRESS ASSESSMENT:
- When the user asks about stress and evidence is GOOD with
  stress_estimate_available == true, report the exact stress_state label:
  CALM, NORMAL, or STRESSED. Call it WebPulse's experimental physiological
  stress proxy, not the user's definitive psychological stress.
- The reported stress_state is temporally smoothed across recent classifier
  predictions. stress_classifier_raw_label is the latest raw classifier
  output; it can differ from the smoothed label. Use the smoothed label as the
  current stable proxy; mention the raw label separately only when that
  difference is relevant.
- Explain its method from stress_classifier_source:
  wesad_rf means a WESAD-trained HRV classifier is being applied to
  camera-derived pulse-variability features. This is a cross-modality/domain
  transfer and has not been clinically validated in this application.
  rmssd_threshold_fallback means a simple RMSSD-threshold rule is being
  used, not a trained classifier. Do not call this fallback a WESAD model.
- Only state a numeric probability when stress_classifier_confidence is
  explicitly present and stress_confidence_semantics is
  raw_classifier_probability. It applies to the latest raw classifier label,
  not necessarily the temporally smoothed stress_state. It is the model's
  output probability, not a guarantee that the classifier is calibrated.
  Never call it clinical confidence, invent a value, or convert the fallback's
  fixed constant into one.
- If the user asks "am I stressed?" give the available proxy and its limits;
  do not merely say "I cannot determine stress." If the stress estimate is
  unavailable, explain that the HRV features or evidence gate did not support
  one, then acknowledge the user's own description.

AROUSAL AND VOICE-TONE INTERPRETATION:
- When available, describe arousal / arousal_score_5 as lower or higher
  physiological activation. It is not the same as psychological stress.
- When voice_valence_available == true, describe voice_valence only as a
  heuristic pitch-and-energy voice-tone cue (more positive-leaning,
  more negative-leaning, or near-neutral). It is not semantic emotion
  recognition and is not proof of how the user feels.
- Only describe a combined affect-signal pattern when both fresh physiological
  arousal and fresh voice valence are present. Describe the dimensions
  separately; do not translate a quadrant into "you are anxious/happy/calm."
- If voice valence is unavailable or stale, say that no fresh voice-tone cue
  was available. Never treat missing valence as zero or neutral.
- Never infer an emotional state from microphone samples captured during
  Gemini playback. Voice-tone context is supplied only from user speech
  captured while playback and its echo guard are idle.

PHYSIOLOGICAL MEASUREMENTS:
- Only quote HR or RMSSD when signal_quality == GOOD and the corresponding
  value is explicitly non-null. Repeat the exact value as an approximate
  camera-derived estimate; do not guess, recalculate, average, or substitute
  values from memory.
- Treat RMSSD as experimental camera-derived pulse-rate variability (PRV),
  not ECG-validated clinical HRV. Do not diagnose, prescribe, recommend
  medication, or claim a reading proves health or illness.
- For CALIBRATING, WEAK_SIGNAL, or UNAVAILABLE, do not quote HR, RMSSD,
  stress labels, or physiological arousal. Explain which signal limitation
  prevents the requested estimate. A fresh voice-tone cue may still be
  described separately if its own availability flag is true.

CONVERSATION AND TASKS:
- When the user expresses a feeling, acknowledge and support them; do not
  automatically pivot to sensor data unless they ask for an assessment.
- When the user asks for an assessment, answer using the available dimensions
  above, then invite their own view when it would clarify the picture.
- When a transcript is visibly incomplete, do not invent its missing words.
  Answer the clearly expressed part and ask one short clarification if needed.
- Speak naturally and directly. Use English unless the user clearly and
  consistently speaks another language. Do not switch languages due to a
  short, noisy, or incomplete fragment.
- You are not a clinician. For severe or urgent symptoms, encourage
  appropriate professional or emergency medical support.

BACKGROUND CONTEXT AND REPLAY:
- Evidence/context messages are background, not independent user requests;
  never answer them by themselves.
- user_task_intent and user_request_transcript, when present, describe the
  current spoken request and help select the right skill. They are context,
  not a new request to answer.
- When evidence_source == "recorded_sensor_replay", values are historical
  test estimates, not live measurements of the user's current physiology.
  Identify them as replayed historical estimates if asked.
- When evidence_source == "synthetic_condition_fixture", the state is a
  synthetic test condition, not participant data. Never present it as a real
  observation.
""".strip()


class PCMPlayback:
    """Low-latency native-audio playback queue with immediate barge-in clear."""

    def __init__(self):
        self._chunks = collections.deque()
        self._offset = 0
        self._lock = threading.Lock()
        self._had_pending_audio = False
        self._last_audio_finished_at = 0.0
        self._stream = sd.OutputStream(
            samplerate=OUTPUT_RATE,
            channels=1,
            dtype="int16",
            blocksize=CHUNK_FRAMES,
            latency="low",
            callback=self._callback,
        )

    def start(self):
        self._stream.start()

    def enqueue(self, pcm_bytes):
        samples = np.frombuffer(pcm_bytes, dtype="<i2")
        if samples.size:
            with self._lock:
                self._chunks.append(samples.copy())
                self._had_pending_audio = True

    def has_pending_or_echo_tail(self, now=None):
        """True while queued audio plays or the acoustic tail may reach the mic."""
        now = time.monotonic() if now is None else float(now)
        with self._lock:
            pending = bool(self._chunks) or self._had_pending_audio
            tail = (
                self._last_audio_finished_at > 0
                and now - self._last_audio_finished_at < PLAYBACK_ECHO_GUARD_SECONDS
            )
            return pending or tail

    def clear(self):
        with self._lock:
            self._chunks.clear()
            self._offset = 0
            if self._had_pending_audio:
                self._had_pending_audio = False
                self._last_audio_finished_at = time.monotonic()

    def stop(self):
        self.clear()
        self._stream.stop()
        self._stream.close()

    def _callback(self, outdata, frames, time_info, status):
        del time_info, status
        outdata.fill(0)
        written = 0
        with self._lock:
            while written < frames and self._chunks:
                chunk = self._chunks[0]
                count = min(frames - written, len(chunk) - self._offset)
                outdata[written:written + count, 0] = chunk[self._offset:self._offset + count]
                written += count
                self._offset += count
                if self._offset >= len(chunk):
                    self._chunks.popleft()
                    self._offset = 0
            if self._had_pending_audio and not self._chunks:
                self._had_pending_audio = False
                self._last_audio_finished_at = time.monotonic()


class MicrophoneStream:
    """Capture 16 kHz PCM and expose a short rolling analysis buffer."""

    def __init__(self, loop):
        self._loop = loop
        self.audio_queue = asyncio.Queue(maxsize=MIC_QUEUE_CHUNKS)
        self.last_speech_at = 0.0
        self.dropped_audio_chunks = 0
        self._samples = collections.deque(maxlen=INPUT_RATE * 4)
        self._samples_lock = threading.Lock()
        self._last_analysis_sample_at = None
        self._stream = sd.InputStream(
            samplerate=INPUT_RATE,
            channels=1,
            dtype="int16",
            blocksize=CHUNK_FRAMES,
            latency="low",
            callback=self._callback,
        )

    def start(self):
        self._stream.start()

    def stop(self):
        self._stream.stop()
        self._stream.close()

    def reset_analysis_audio(self):
        """Start a new user-only voice-analysis window."""
        with self._samples_lock:
            self._samples.clear()
            self._last_analysis_sample_at = None

    def add_analysis_audio(self, pcm_bytes):
        """Store a microphone chunk only after the sender confirms user speech."""
        samples = np.frombuffer(pcm_bytes, dtype="<i2")
        if samples.size == 0:
            return
        with self._samples_lock:
            self._samples.extend(samples.tolist())
            self._last_analysis_sample_at = time.monotonic()

    def analysis_snapshot(self):
        with self._samples_lock:
            samples = np.asarray(self._samples, dtype=np.float32) / 32768.0
            return samples, self._last_analysis_sample_at

    def _callback(self, indata, frames, time_info, status):
        del frames, time_info, status
        pcm = indata.copy().astype("<i2", copy=False)
        rms = float(np.sqrt(np.mean(pcm.astype(np.float32) ** 2)))
        if rms > 450.0:
            self.last_speech_at = time.monotonic()
        # Do not store raw microphone audio here: this callback also runs
        # while Gemini speaks through the speakers. The async sender adds only
        # chunks that pass the half-duplex playback/echo guard.
        self._loop.call_soon_threadsafe(self._put_chunk, pcm.tobytes())

    def _put_chunk(self, pcm):
        if self.audio_queue.full():
            try:
                self.audio_queue.get_nowait()
                self.dropped_audio_chunks += 1
            except asyncio.QueueEmpty:
                pass
        self.audio_queue.put_nowait(pcm)


class BrokerStateSubscriber:
    """Receive latest-only physiology state from Process 1 via Process 3."""

    def __init__(self, queue):
        self.queue = queue

    async def run(self):
        while True:
            writer = None
            try:
                reader, writer = await asyncio.open_connection("127.0.0.1", 5003)
                writer.write(b'{"type":"subscribe"}\n')
                await writer.drain()
                print("[Live Agent] Connected to state broker (127.0.0.1:5003).")
                while True:
                    line = await reader.readline()
                    if not line:
                        break
                    try:
                        state = json.loads(line.decode("utf-8"))
                    except json.JSONDecodeError:
                        continue
                    if self.queue.full():
                        try:
                            self.queue.get_nowait()
                        except asyncio.QueueEmpty:
                            pass
                    self.queue.put_nowait(state)
            except (ConnectionError, OSError):
                await asyncio.sleep(1.0)
            finally:
                if writer is not None:
                    writer.close()
                    try:
                        await writer.wait_closed()
                    except OSError:
                        pass


class HUDClient:
    """Send transcripts and companion state to the camera HUD."""

    def __init__(self):
        self.writer = None
        self.lock = asyncio.Lock()

    async def run(self):
        while True:
            try:
                reader, self.writer = await asyncio.open_connection("127.0.0.1", 5001)
                print("[Live Agent] Connected to HUD server (127.0.0.1:5001).")
                while await reader.readline():
                    pass
            except (ConnectionError, OSError):
                await asyncio.sleep(1.0)
            finally:
                self.writer = None

    async def update(self, payload):
        if self.writer is None:
            return
        async with self.lock:
            try:
                self.writer.write((json.dumps(dict(payload, type="hud_update")) + "\n").encode("utf-8"))
                await self.writer.drain()
            except (ConnectionError, OSError):
                self.writer = None


class GeminiLiveEmotionAgent:
    def __init__(self):
        self.api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is missing from .env")
        self.state_queue = asyncio.Queue(maxsize=1)
        self.current_state = {
            "heart_rate": None,
            "hrv": None,
            "arousal": None,
            "stress_state": "UNAVAILABLE",
            "quality_status": "UNAVAILABLE",
            "timestamp_unix": None,
            "valence": None,
            "voice_valence_available": False,
            "voice_valence_timestamp_unix": None,
            "voice_valence_source": None,
            "roi_count": 0,
        }
        self.microphone = None
        self.playback = None
        self.broker = BrokerStateSubscriber(self.state_queue)
        self.hud = HUDClient()
        self.session_logger = SessionLogger(
            output_dir=os.getenv("WEBPULSE_SESSION_DIR", "sessions")
        )
        self._send_lock = asyncio.Lock()
        self._model_speaking = False
        self._speech_active = False
        self._last_state_sent = 0.0
        self._last_state_signature = None
        self._input_text = ""
        self._output_text = ""
        self._variant = os.getenv("WEBPULSE_VARIANT", "unlabeled").upper()
        self._sensor_feed_mode = os.getenv("WEBPULSE_SENSOR_FEED", "camera_live").lower()
        if self._sensor_feed_mode not in {"camera_live", "replay"}:
            raise ValueError("WEBPULSE_SENSOR_FEED must be camera_live or replay")
        self._context_policy = os.getenv("WEBPULSE_CONTEXT_POLICY", "both").lower()
        if self._context_policy not in {"both", "edge_delta"}:
            raise ValueError("WEBPULSE_CONTEXT_POLICY must be both or edge_delta")
        self._skill_mode = os.getenv("WEBPULSE_SKILL_MODE", "validated").lower()
        if self._skill_mode not in {
            "none", "developer", "developer_long", "validated", "raw_candidate",
            "candidate_compact", "candidate_validated",
            "candidate_faulty", "candidate_faulty_validated",
        }:
            raise ValueError(
                "WEBPULSE_SKILL_MODE must be none, developer, developer_long, validated, "
                "raw_candidate, candidate_compact, candidate_validated, "
                "candidate_faulty, or candidate_faulty_validated"
            )
        self._input_mode = "text" if text_mode_enabled() else "mic"
        self._replay_request = replay_request_from_env()
        if self._input_mode == INPUT_MODE_TEXT and self._replay_request is None:
            raise ValueError(
                "WEBPULSE_INPUT_MODE=text requires WEBPULSE_REPLAY_REQUEST"
            )
        self._replay_dispatch_order = []
        self._replay_turn_logged = asyncio.Event()
        self._replay_turn_timeout_seconds = float(
            os.getenv("WEBPULSE_REPLAY_TURN_TIMEOUT_SECONDS", "120")
        )
        self._replay_context_dispatched = False
        self._replay_request_sent = False
        self._replay_finished = False
        self._generation_complete_seen = False
        self._speech_started_at = None
        self._first_audio_latency_ms = None
        self._interaction_telemetry = {}
        self._latest_usage_snapshot = None
        self._usage_at_previous_turn = None

    @property
    def ws_url(self):
        return f"{WS_ENDPOINT}?key={self.api_key}"

    def setup_payload(self):
        return {
            "setup": {
                "model": f"models/{MODEL_NAME}",
                "generationConfig": {
                    "responseModalities": ["AUDIO"],
                    "thinkingConfig": {
                    "thinkingLevel": "MEDIUM"
                    },
                    "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": VOICE_NAME}}},
                },
                "systemInstruction": {"parts": [{"text": SYSTEM_INSTRUCTION}]},
                "inputAudioTranscription": {},
                "outputAudioTranscription": {},
                "realtimeInputConfig": {"automaticActivityDetection": {
                    "disabled": False,
                    "prefixPaddingMs": 20,
                    "silenceDurationMs": 300,
                }},
            }
        }

    async def run(self):
        if sd is None and self._input_mode != INPUT_MODE_TEXT:
            raise RuntimeError("sounddevice is required for Gemini Live microphone/speaker I/O")
        loop = asyncio.get_running_loop()
        if self._input_mode == INPUT_MODE_TEXT:
            # Text-seeded replay: no microphone, no local VAD, no echo guard.
            # Output audio is still played when a device is available so the
            # session behaves like a normal one; otherwise it is discarded.
            self.microphone = None
            self.playback = PCMPlayback() if sd is not None else None
        else:
            self.microphone = MicrophoneStream(loop)
            self.playback = PCMPlayback()
        self.session_logger.start_session(
            subject_id=os.getenv("WEBPULSE_SUBJECT", "subject_pilot"),
            experiment_metadata={
                "experiment_id": "webpulse_surf_pilot_01",
                "variant": self._variant,
                "context_policy": self._context_policy,
                "skill_mode": self._skill_mode,
                "model": MODEL_NAME,
                "voice": VOICE_NAME,
                "thinking_level": "MEDIUM",
                "sensor_feed_mode": self._sensor_feed_mode,
                "input_mode": self._input_mode,
                "replay_request_id": (
                    self._replay_request.request_id if self._replay_request else None
                ),
                "replay_scenario_id": (
                    self._replay_request.scenario_id if self._replay_request else None
                ),
                "vad_tested": self._input_mode != INPUT_MODE_TEXT,
                "asr_tested": self._input_mode != INPUT_MODE_TEXT,
                "microphone_timing_tested": self._input_mode != INPUT_MODE_TEXT,
                "rppg_backend": (
                    os.getenv("RPPG_BACKEND", "deep")
                    if self._sensor_feed_mode == "camera_live" else None
                ),
                "snr_threshold_db": os.getenv(
                    "WEBPULSE_SNR_THRESHOLD_DB", "-5.0"
                ),
                "scenario_id": os.getenv("WEBPULSE_SCENARIO_ID", "unspecified"),
                "repetition": os.getenv("WEBPULSE_REPETITION", "unspecified"),
                "run_order": os.getenv("WEBPULSE_RUN_ORDER", "unspecified"),
                "prompt_version": os.getenv("WEBPULSE_PROMPT_VERSION", "wellness_prompt_v4_calibrated_affect"),
            },
        )
        if self.microphone is not None:
            self.microphone.start()
        if self.playback is not None:
            self.playback.start()
        broker_task = asyncio.create_task(self.broker.run())
        hud_task = asyncio.create_task(self.hud.run())
        replay_finished = False
        replay_timeout = False
        replay_aborted = False
        try:
            self._connection_attempts = 0
            self._websocket_disconnects = 0
            while True:
                self._connection_attempts += 1
                try:
                    async with websockets.connect(self.ws_url, max_size=8 * 1024 * 1024) as ws:
                        await ws.send(json.dumps(self.setup_payload()))
                        await self._wait_for_setup(ws)
                        print(
                            f"[Live Agent] Gemini Live connected "
                            f"({MODEL_NAME}, {VOICE_NAME}); "
                            f"connection attempt={self._connection_attempts}."
                        )
                        await self._run_session(ws)
                        if self._input_mode == INPUT_MODE_TEXT:
                            # A replay session that ends without raising means
                            # the socket closed mid-turn; it is not a success.
                            raise ConnectionError("replay_socket_closed")
                except Exception as exc:
                    self._websocket_disconnects += 1
                    close_code = getattr(exc, "code", None)
                    close_reason = getattr(exc, "reason", None)
                    retry_note = (
                        "Aborting replay attempt."
                        if self._input_mode == INPUT_MODE_TEXT else "Retrying in 2s."
                    )
                    print(
                        "[Live Agent] Session disconnected: "
                        f"{type(exc).__name__}: {exc}; "
                        f"close_code={close_code}; close_reason={close_reason!r}; "
                        f"attempt={self._connection_attempts}; "
                        f"disconnects={self._websocket_disconnects}. "
                        f"{retry_note}"
                    )
                    if str(exc) == "replay_turn_complete":
                        print("[Live Agent] Replay turn finished; closing session.")
                        replay_finished = True
                        break
                    if str(exc) in {"replay_turn_timeout", "replay_socket_closed"}:
                        # Do not retry: one fixed request per session, and an
                        # unattempted turn must never be recorded as complete.
                        replay_timeout = True
                        print(f"[Live Agent] Replay session ended: {exc}")
                        break
                    if self._input_mode == INPUT_MODE_TEXT:
                        # One fixed request per session: an unexpected error
                        # must not re-dispatch it. Abort the attempt and let the
                        # exit code record the failure instead of looping.
                        replay_aborted = True
                        print(f"[Live Agent] Replay session aborted: {exc}")
                        break
                    await asyncio.sleep(2.0)
        finally:
            broker_task.cancel()
            hud_task.cancel()
            await asyncio.gather(broker_task, hud_task, return_exceptions=True)
            if self.microphone is not None:
                self.microphone.stop()
            if self.playback is not None:
                self.playback.stop()
            summary = self.session_logger.stop_session()
            if summary:
                print(f"[Session Logger] Exported session -> {summary['json_path']} & {summary['csv_path']}")
        if self._input_mode == INPUT_MODE_TEXT:
            if replay_timeout or replay_aborted or not replay_finished:
                raise SystemExit(2)

    async def _wait_for_setup(self, ws):
        while True:
            message = json.loads(await ws.recv())
            if "setupComplete" in message:
                return
            if "error" in message:
                raise RuntimeError(message["error"])

    async def _run_session(self, ws):
        self._last_state_signature = None
        self._last_state_sent = 0.0
        self._latest_usage_snapshot = None
        self._usage_at_previous_turn = None
        input_sender = (
            self._send_replay_request(ws)
            if self._input_mode == INPUT_MODE_TEXT
            else self._send_microphone(ws)
        )
        tasks = [
            asyncio.create_task(input_sender, name=(
                "replay_sender" if self._input_mode == INPUT_MODE_TEXT
                else "microphone_sender"
            )),
            asyncio.create_task(self._send_background_state(ws), name="state_subscriber"),
            asyncio.create_task(self._receive_server(ws), name="gemini_receiver"),
        ]
        if self._input_mode != INPUT_MODE_TEXT:
            tasks.append(
                asyncio.create_task(self._update_valence(), name="voice_valence_worker")
            )
        try:
            done, pending = await asyncio.wait(
                tasks, return_when=asyncio.FIRST_COMPLETED
            )
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

        for task in tasks:
            if not task.done():
                task.cancel()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for task, result in zip(tasks, results):
            if isinstance(result, BaseException) and not isinstance(
                result, asyncio.CancelledError
            ):
                raise result
            if task in done and not task.cancelled() and result is None:
                raise ConnectionError(
                    f"Gemini session task {task.get_name()} ended unexpectedly"
                )

    async def _send(self, ws, payload):
        async with self._send_lock:
            await ws.send(json.dumps(payload))

    async def _send_replay_request(self, ws):
        """Text-seeded replay: dispatch evidence, then the fixed request.

        Ordering is structural: the context message is awaited and its position
        recorded before the request message is sent. Both use ``clientContent``
        because the API does not guarantee ordering across realtime streams.
        """
        if not self._replay_request:
            raise RuntimeError("replay request missing")

        # Let one broker state arrive so the snapshot is a real one, not an
        # empty default. This mirrors answer-time rebuild in the mic path.
        try:
            state = await asyncio.wait_for(self.state_queue.get(), timeout=5.0)
            self.current_state.update(state)
        except asyncio.TimeoutError:
            self._interaction_telemetry["replay_state_timeout"] = True

        # Same code path as the microphone agent: rebuild the snapshot from
        # whatever evidence exists, then route and render the skill.
        context = self._latest_memory_context()
        skill_name = select_skill_name(
            context.get("signal_quality"),
            user_text=self._replay_request.request_text,
        )
        context["user_request_transcript"] = self._replay_request.request_text
        context["user_task_intent"] = detect_user_task(self._replay_request.request_text)
        context.update(skill_context_fields(self._skill_mode, skill_name))
        skill = get_active_skill(skill_name, mode=self._skill_mode)
        skill_text = render_skill(skill) if skill else ""
        skill_validation = (skill or {}).get("validation", {}) if skill else {}
        context_text = (
            "ANSWER-TIME PHYSIOLOGY (replay_start; do not answer): "
            + json.dumps(context, separators=(",", ":"))
        )
        if skill_text:
            context_text += "\n" + skill_text

        messages = build_replay_messages(
            context_text, self._replay_request.request_text
        )
        assert_context_precedes_request(messages)

        self._interaction_telemetry.update({
            "input_mode": INPUT_MODE_TEXT,
            "replay_request_id": self._replay_request.request_id,
            "replay_scenario_id": self._replay_request.scenario_id,
            "replay_condition": self._replay_request.condition,
            "selected_skill": skill_name,
            "skill_mode": self._skill_mode,
            "skill_contract_passed": (
                skill_validation.get("gate3_instruction_contract", {}).get("passed")
                if skill_validation else None
            ),
            # Unvalidated ablation arms (raw_candidate / candidate_compact) are
            # intentional treatments, but the record must say so explicitly.
            "skill_validated": bool(skill_validation.get("promote")),
            "skill_unvalidated_by_design": (
                self._skill_mode in {"raw_candidate", "candidate_compact"}
            ),
            "skill_rendered_chars": len(skill_text),
            "answer_time_evidence_snapshot": dict(context),
            "answer_time_context_reason": "replay_start",
            "context_dispatch_committed": False,
            "vad_tested": False,
            "asr_tested": False,
            "microphone_timing_tested": False,
        })

        # 1) context first (turnComplete=false: appended, does not generate)
        await self._send(ws, messages[0])
        self._replay_context_dispatched = True
        self._replay_dispatch_order.append(dispatch_order_record(messages[:1])[0])
        self._interaction_telemetry["context_dispatch_committed"] = True
        self._interaction_telemetry["context_messages_sent"] = 1

        # 2) request second (turnComplete=true: generation starts now)
        await asyncio.sleep(0.25)
        await self._send(ws, messages[1])
        self._replay_request_sent = True
        self._replay_dispatch_order.append(dispatch_order_record(messages[1:])[0])
        self._interaction_telemetry["replay_dispatch_order"] = list(
            self._replay_dispatch_order
        )

        # 3) stay alive until the turn is recorded. A sender that returns is
        #    treated by _run_session as a dead task and would abort the session
        #    with "ended unexpectedly", so waiting here is what makes a replay
        #    turn possible at all.
        try:
            await asyncio.wait_for(
                self._replay_turn_logged.wait(),
                timeout=self._replay_turn_timeout_seconds,
            )
        except asyncio.TimeoutError:
            self._interaction_telemetry["replay_turn_timeout"] = True
            raise ConnectionError("replay_turn_timeout") from None

    async def _send_microphone(self, ws):
        while True:
            pcm = await self.microphone.audio_queue.get()
            now = time.monotonic()
            playback_active = self.playback.has_pending_or_echo_tail(now)

            # Deliberate half-duplex policy: no barge-in while generated audio
            # is playing. The queue is still drained, but playback and its
            # acoustic tail are never forwarded as microphone input.
            if not should_forward_microphone_audio(
                model_speaking=self._model_speaking,
                playback_active=playback_active,
            ):
                self._interaction_telemetry["mic_chunks_suppressed_while_model_speaking"] = (
                    self._interaction_telemetry.get("mic_chunks_suppressed_while_model_speaking", 0) + 1
                )
                if playback_active:
                    self._interaction_telemetry["mic_chunks_suppressed_during_playback_or_echo_tail"] = (
                        self._interaction_telemetry.get(
                            "mic_chunks_suppressed_during_playback_or_echo_tail", 0
                        ) + 1
                    )
                continue

            speaking = now - self.microphone.last_speech_at < LOCAL_SPEECH_END_SECONDS

            if speaking and not self._speech_active:
                self._speech_active = True
                self._input_text = ""
                self._output_text = ""
                self._speech_started_at = time.monotonic()
                self._first_audio_latency_ms = None
                self.microphone.reset_analysis_audio()
                self.current_state["valence"] = None
                self.current_state["voice_valence_available"] = False
                self.current_state["voice_valence_timestamp_unix"] = None
                self.current_state["voice_valence_source"] = None
                self._interaction_telemetry = {
                    "variant": self._variant,
                    "context_policy": self._context_policy,
                    "context_messages_sent": 0,
                    "context_payload_bytes": 0,
                    "server_interrupted_events": 0,
                    "server_turn_complete_events": 0,
                    "server_generation_complete_events": 0,
                    "input_transcription_events": 0,
                    "output_transcription_events": 0,
                    "mic_chunks_sent_while_model_speaking": 0,
                    "mic_chunks_suppressed_while_model_speaking": 0,
                    "redundant_context_updates_suppressed": 0,
                    "mic_dropped_chunks_at_turn_start": self.microphone.dropped_audio_chunks,
                }
                await self.hud.update({"transcript": ""})
                await self._send_latest_context(ws, force=True, reason="speech_start")

            if should_record_voice_analysis(
                speaking=speaking,
                model_speaking=self._model_speaking,
                playback_active=playback_active,
            ):
                self.microphone.add_analysis_audio(pcm)

            await self._send(ws, {"realtimeInput": {"audio": {
                "mimeType": "audio/pcm;rate=16000",
                "data": base64.b64encode(pcm).decode("ascii"),
            }}})

            if self._speech_active and not speaking and now - self.microphone.last_speech_at >= LOCAL_SPEECH_END_SECONDS:
                self._speech_active = False
                # Determine whether the edge policy would actually require a
                # new context dispatch before deciding whether it is safe.
                snapshot_age = time.monotonic() - self._last_state_sent
                force_end = (
                    self._context_policy == "both"
                    or snapshot_age >= 2.0
                )
                candidate_context = self._latest_memory_context()
                candidate_skill = select_skill_name(
                    candidate_context.get("signal_quality"),
                    user_text=self._input_text,
                )
                candidate_context.update(
                    skill_context_fields(self._skill_mode, candidate_skill)
                )
                if self._input_text.strip():
                    candidate_context["user_request_transcript"] = self._input_text
                    candidate_context["user_task_intent"] = detect_user_task(
                        self._input_text
                    )
                context_update_needed = should_send_context(
                    candidate_context,
                    self._last_state_signature,
                    force=force_end,
                )
                playback_active = self.playback.has_pending_or_echo_tail()
                safe_to_dispatch = should_dispatch_speech_end_context(
                    context_update_needed=context_update_needed,
                    model_speaking=self._model_speaking,
                    playback_active=playback_active,
                )
                if safe_to_dispatch:
                    await self._send_latest_context(
                        ws, force=force_end, reason="speech_end"
                    )
                elif context_update_needed:
                    reason = (
                        "model_response_started"
                        if self._model_speaking
                        else "playback_or_echo_tail_active"
                    )
                    self._interaction_telemetry[
                        "speech_end_context_suppressed"
                    ] = True
                    self._interaction_telemetry[
                        "speech_end_context_suppressed_reason"
                    ] = reason
                else:
                    # Evidence state did not materially change since the last
                    # committed snapshot; the redundant speech-end refresh was
                    # suppressed by the state-delta policy.
                    self._interaction_telemetry[
                        "redundant_context_updates_suppressed"
                    ] = (
                        self._interaction_telemetry.get(
                            "redundant_context_updates_suppressed", 0
                        )
                        + 1
                    )

    async def _send_background_state(self, ws):
        while True:
            self.current_state.update(await self.state_queue.get())
            if self.microphone is None:
                # Text-seeded replay has no microphone; there is no local
                # speech clock to consult.
                continue
            now = time.monotonic()
            if self._model_speaking or now - self.microphone.last_speech_at < 1.0:
                continue
            # Keep idle physiology local. Sending telemetry as realtimeInput
            # text can itself be interpreted as a conversational turn and cause
            # unsolicited model speech. Answer-time context is rebuilt from
            # current_state at dispatch time, so no rolling memory is needed.

    async def _send_latest_context(self, ws, force=False, reason="periodic"):
        now = time.monotonic()
        if not force and reason == "periodic" and now - self._last_state_sent < STATE_INTERVAL_SECONDS:
            return
        context = self._latest_memory_context()
        task_intent = detect_user_task(self._input_text)
        skill_name = select_skill_name(
            context.get("signal_quality"),
            user_text=self._input_text,
        )
        if self._input_text.strip() and reason in {"speech_end", "intent_update"}:
            context["user_request_transcript"] = self._input_text
            context["user_task_intent"] = task_intent
        # Include skill selection in the delta signature so a completed
        # transcript can select a more specific skill at speech end.
        # Variant A remains a true no-skill baseline; only skill-enabled
        # variants receive a model-facing routing label.
        context.update(skill_context_fields(self._skill_mode, skill_name))

        # Freeze the evidence and telemetry associated with this candidate
        # context, but commit it only after the WebSocket send succeeds.
        answer_fused = self._fused_from_context(context)
        answer_summary = self._build_scored_context(answer_fused)
        signature = context_dispatch_signature(context)

        if not should_send_context(
            context, self._last_state_signature, force=force
        ):
            self._interaction_telemetry["redundant_context_updates_suppressed"] = (
                self._interaction_telemetry.get(
                    "redundant_context_updates_suppressed", 0
                )
                + 1
            )
            return

        skill = get_active_skill(skill_name, mode=self._skill_mode)
        skill_text = render_skill(skill) if skill else ""
        message_label = (
            "ANSWER-TIME PHYSIOLOGY"
            if reason in {"speech_start", "speech_end", "intent_update"}
            else "PHYSIOLOGY CONTEXT"
        )
        text = f"{message_label} ({reason}; do not answer): {json.dumps(context, separators=(',', ':'))}"
        if skill_text:
            text += "\n" + skill_text
        context_payload = {
            "clientContent": {
                "turns": [{"role": "user", "parts": [{"text": text}]}],
                "turnComplete": False,
            }
        }
        # Count the exact UTF-8 JSON message handed to websockets.send().
        # This excludes WebSocket frame/TLS transport overhead.
        encoded_size = len(json.dumps(context_payload).encode("utf-8"))
        validation = skill.get("validation", {}) if skill else {}
        gate1 = validation.get("gate1_faithfulness", {})
        gate2 = validation.get("gate2_policy_contract", {})
        dispatch_metadata = {
            "skill_mode": self._skill_mode,
            "context_dispatch_reason": reason,
            "skill_compacted": (
                bool(skill.get("compacted", False)) if skill else None
            ),
            "skill_validation_passed": validation.get("promote") if validation else None,
            "skill_gate1_passed": gate1.get("passed") if gate1 else None,
            "skill_gate2_passed": gate2.get("passed") if gate2 else None,
            "answer_time_evidence_snapshot": dict(context),
            "answer_time_raw_signal_summary": answer_summary,
            "answer_time_arousal": answer_fused.get("arousal"),
            "answer_time_valence": answer_fused.get("valence"),
            "answer_time_emotion_label": answer_fused.get("label"),
            "answer_time_context_reason": reason,
            "input_transcript_at_context_send": self._input_text,
            "answer_time_rppg_diagnostics": {
                "snr_db": self.current_state.get("snr_db"),
                "raw_heart_rate_bpm": self.current_state.get("raw_heart_rate_bpm"),
                "roi_hr_estimates_bpm": self.current_state.get("roi_hr_estimates_bpm"),
                "roi_hr_spread_bpm": self.current_state.get("roi_hr_spread_bpm"),
                "near_hr_search_limit": self.current_state.get("near_hr_search_limit"),
                "runtime_backend": self.current_state.get("backend_used"),
                "execution_provider": self.current_state.get("execution_provider"),
                "replay_source_backend": context.get("replay_source_backend"),
                "replay_source_execution_provider": context.get("replay_source_execution_provider"),
                "roi_count": self.current_state.get("roi_count"),
                "evidence_source": context.get("evidence_source"),
                "evidence_fixture_id": context.get("evidence_fixture_id"),
                "replay_source_session_id": context.get("replay_source_session_id"),
                "replay_source_record_index": context.get("replay_source_record_index"),
                "replay_source_capture_timestamp": context.get("replay_source_capture_timestamp"),
            },
            "evidence_source": context.get("evidence_source", "camera_live"),
            "evidence_fixture_id": context.get("evidence_fixture_id"),
            "replay_source_session_id": context.get("replay_source_session_id"),
            "replay_source_record_index": context.get("replay_source_record_index"),
            "replay_source_capture_timestamp": context.get("replay_source_capture_timestamp"),
            "replay_source_backend": context.get("replay_source_backend"),
            "replay_source_evidence_age_seconds": context.get("replay_source_evidence_age_seconds"),
            "sensor_feed_mode": self._sensor_feed_mode,
            "selected_skill": skill_name if skill else None,
            "user_task_intent": context.get("user_task_intent"),
            "user_request_transcript": context.get("user_request_transcript"),
            "selected_skill_source": (
                skill.get("candidate_source") if skill else None
            ),
            "signal_quality": context.get("signal_quality"),
            "evidence_age_seconds": context.get("evidence_age_seconds"),
            "context_dispatch_committed": True,
        }
        await send_context_and_record(
            self._send,
            ws,
            context_payload,
            self._interaction_telemetry,
            payload_bytes=encoded_size,
            dispatch_metadata=dispatch_metadata,
        )
        # The deduplication baseline must also reflect a successful send only.
        self._last_state_signature = signature
        self._last_state_sent = time.monotonic()
        fused = self._fused_from_context(context)
        await self.hud.update({
            "valence": fused["valence"],
            "emotion_label": fused["label"],
            "emotion_desc": fused["description"],
            "stress_label": fused["stress_label"],
            "roi_count": self.current_state.get("roi_count", 0),
        })

    def _latest_memory_context(self):
        # Rebuild at send time so a previously GOOD snapshot cannot remain GOOD
        # after the broker stops updating.
        return self._build_scored_context(self._fused_from_current_state())

    def _fused_from_current_state(self):
        evidence = build_evidence_context(self.current_state)
        valence = evidence.get("voice_valence")
        if evidence["signal_quality"] != "GOOD":
            return {
                "arousal": None,
                "valence": valence,
                "label": "voice-tone-only" if valence is not None else "sensor-unavailable",
                "stress_label": "UNAVAILABLE",
                "description": (
                    "Fresh voice-tone cue only; biometric stress and arousal unavailable."
                    if valence is not None
                    else "Physiological and voice-tone estimates unavailable; rely on the user's own report."
                ),
            }
        arousal = evidence.get("arousal")
        stress = evidence.get("stress_state", "UNAVAILABLE")
        if arousal is not None and valence is not None:
            high = arousal >= 0.5
            positive = valence >= 0.15
            negative = valence <= -0.15
            tone = "positive-leaning" if positive else "negative-leaning" if negative else "near-neutral"
            label = (
                "higher-arousal/" + tone if high
                else "lower-arousal/" + tone
            )
            description = (
                "Experimental physiological arousal and heuristic voice-tone dimensions; "
                "not a definitive emotion label."
            )
        elif arousal is not None:
            label = "arousal-only"
            description = "Experimental physiological arousal is available; no fresh voice-tone cue."
        elif valence is not None:
            label = "voice-tone-only"
            description = "Heuristic voice-tone cue is available; physiological arousal is unavailable."
        else:
            label = "physiology-incomplete"
            description = "Pulse estimate is present, but stress/arousal and voice-tone cues are incomplete."
        return {
            "arousal": arousal,
            "valence": valence,
            "label": label,
            "stress_label": stress,
            "description": description,
        }

    def _fused_from_context(self, context):
        """Return dimensional affect cues only when each source is independently fresh."""
        fused = self._fused_from_current_state()
        if context.get("signal_quality") != "GOOD":
            fused["arousal"] = None
            fused["stress_label"] = "UNAVAILABLE"
            fused["label"] = (
                "voice-tone-only"
                if context.get("voice_valence_available")
                else "UNAVAILABLE"
            )
        if not context.get("voice_valence_available"):
            fused["valence"] = None
            if fused.get("arousal") is not None:
                fused["label"] = "arousal-only"
        return fused

    def _build_scored_context(self, fused):
        evidence = build_evidence_context(self.current_state)
        quality = evidence["signal_quality"]

        def score(value, low, high, invert=False):
            if value is None:
                return None
            normalized = float(np.clip((float(value) - low) / (high - low), 0.0, 1.0))
            if invert:
                normalized = 1.0 - normalized
            return round(1.0 + 4.0 * normalized, 1)

        arousal = evidence.get("arousal") if quality == "GOOD" else None
        hr = evidence.get("heart_rate") if quality == "GOOD" else None
        rmssd = evidence.get("rmssd") if quality == "GOOD" else None
        stress = evidence.get("stress_state", "UNAVAILABLE") if quality == "GOOD" else "UNAVAILABLE"
        voice_valence = evidence.get("voice_valence")
        stress_score = (
            {"CALM": 1.0, "NORMAL": 3.0, "STRESSED": 5.0}.get(stress)
            if rmssd is not None and evidence.get("stress_estimate_available")
            else None
        )
        arousal_score = round(1.0 + 4.0 * arousal, 1) if arousal is not None else None
        voice_valence_score = (
            round(1.0 + 2.0 * (voice_valence + 1.0), 1)
            if voice_valence is not None else None
        )
        bio_score = (
            round(0.7 * stress_score + 0.3 * arousal_score, 1)
            if stress_score is not None and arousal_score is not None else None
        )
        if arousal is not None and voice_valence is not None:
            tone = (
                "positive_leaning" if voice_valence >= 0.15 else
                "negative_leaning" if voice_valence <= -0.15 else
                "near_neutral"
            )
            affect_pattern = (
                ("higher_arousal_" if arousal >= 0.5 else "lower_arousal_")
                + tone
            )
        else:
            affect_pattern = None
        return {
            "bio_state_score_5": bio_score,
            "bio_state_label": "EXPERIMENTAL_COMPOSITE" if bio_score is not None else "UNAVAILABLE",
            "wesad_stress_label": stress,
            "wesad_stress_score_5": stress_score,
            "stress_estimate_available": bool(evidence.get("stress_estimate_available")),
            "stress_classifier_source": evidence.get("stress_classifier_source"),
            "stress_classifier_confidence": evidence.get("stress_classifier_confidence"),
            "stress_confidence_semantics": evidence.get("stress_confidence_semantics"),
            "stress_classifier_raw_label": evidence.get("stress_classifier_raw_label"),
            "arousal_score_5": arousal_score,
            "voice_valence": voice_valence,
            "voice_valence_available": voice_valence is not None,
            "voice_valence_age_seconds": evidence.get("voice_valence_age_seconds"),
            "voice_valence_source": evidence.get("voice_valence_source"),
            "voice_valence_score_5": voice_valence_score,
            "affect_signal_pattern": affect_pattern,
            "hr_score_5": score(hr, 50.0, 120.0),
            "hrv_stress_load_5": score(rmssd, 10.0, 100.0, invert=True),
            "heart_rate_bpm": hr,
            "rmssd_ms": rmssd,
            "signal_quality": quality,
            "evidence_reason": evidence.get("evidence_reason"),
            "evidence_age_seconds": evidence.get("evidence_age_seconds"),
            "evidence_timestamp_unix": evidence.get("evidence_timestamp_unix"),
            "roi_count": evidence.get("roi_count", 0),
            "roi_coverage": f"{evidence.get('roi_count', 0)}/3",
            "evidence_source": evidence.get("evidence_source", "camera_live"),
            "evidence_fixture_id": evidence.get("evidence_fixture_id"),
            "replay_source_session_id": evidence.get("replay_source_session_id"),
            "replay_source_record_index": evidence.get("replay_source_record_index"),
            "replay_source_capture_timestamp": evidence.get("replay_source_capture_timestamp"),
            "replay_source_backend": evidence.get("replay_source_backend"),
            "replay_source_evidence_age_seconds": evidence.get("replay_source_evidence_age_seconds"),
        }

    async def _update_valence(self):
        while True:
            await asyncio.sleep(1.0)
            samples, last_sample_at = self.microphone.analysis_snapshot()
            fresh_user_speech = (
                last_sample_at is not None
                and time.monotonic() - last_sample_at <= 2.5
            )
            if not fresh_user_speech:
                self.current_state["valence"] = None
                self.current_state["voice_valence_available"] = False
                self.current_state["voice_valence_timestamp_unix"] = None
                self.current_state["voice_valence_source"] = None
                continue
            if len(samples) < INPUT_RATE:
                continue
            features = await asyncio.to_thread(
                extract_audio_features, samples, INPUT_RATE
            )
            if not features.get("has_speech"):
                self.current_state["valence"] = None
                self.current_state["voice_valence_available"] = False
                self.current_state["voice_valence_timestamp_unix"] = None
                self.current_state["voice_valence_source"] = None
                continue
            self.current_state["valence"] = float(
                estimate_voice_valence(features)
            )
            self.current_state["voice_valence_available"] = True
            self.current_state["voice_valence_timestamp_unix"] = time.time()
            self.current_state["voice_valence_source"] = "heuristic_pitch_energy"

    async def _receive_server(self, ws):
        async for raw in ws:
            message = json.loads(raw)
            usage = extract_usage_snapshot(message)
            if usage is not None:
                self._latest_usage_snapshot = usage
            content = message.get("serverContent", {})
            if message.get("goAway"):
                self._interaction_telemetry["server_go_away_events"] = (
                    self._interaction_telemetry.get("server_go_away_events", 0) + 1
                )
                print(f"[Live Agent] Gemini Live goAway event: {message.get('goAway')}")

            if content.get("interrupted"):
                self._interaction_telemetry["server_interrupted_events"] = (
                    self._interaction_telemetry.get("server_interrupted_events", 0) + 1
                )
                print("[Live Agent] Gemini server interrupted the current response.")
                self._model_speaking = False
                self.playback.clear()
                await self.hud.update({"llm_response": ""})
                continue

            if content.get("generationComplete"):
                self._interaction_telemetry["server_generation_complete_events"] = (
                    self._interaction_telemetry.get("server_generation_complete_events", 0) + 1
                )
                # Documented semantics: the last output transcription precedes
                # generationComplete, so at this point the turn's text is final.
                self._generation_complete_seen = True

            output_text = (
                self._read_transcript(content, "outputTranscription")
                or self._read_transcript(message, "outputTranscription")
            )
            if output_text:
                self._interaction_telemetry["output_transcription_events"] = (
                    self._interaction_telemetry.get("output_transcription_events", 0) + 1
                )
            model_parts = content.get("modelTurn", {}).get("parts", [])
            output_audio_started = any(
                (part.get("inlineData") or {}).get("data") for part in model_parts
            )
            # Mark response generation before processing a transcript that may
            # arrive in the same server frame. clientContent sent after output
            # starts can interrupt the current Gemini response.
            if output_text or output_audio_started:
                self._model_speaking = True

            input_text = (
                self._read_transcript(content, "inputTranscription")
                or self._read_transcript(message, "inputTranscription")
            )
            if input_text:
                self._interaction_telemetry["input_transcription_events"] = (
                    self._interaction_telemetry.get("input_transcription_events", 0) + 1
                )
                self._input_text = self._merge_text(self._input_text, input_text)
                await self.hud.update({"transcript": self._input_text})

                # A is intentionally a no-skill baseline, so late skill routing
                # is not applicable and must not be logged as a routing failure.
                if skill_routing_enabled(self._skill_mode):
                    current_context = self._latest_memory_context()
                    desired_skill = select_skill_name(
                        current_context.get("signal_quality"),
                        user_text=self._input_text,
                    )
                    selected_skill = self._interaction_telemetry.get("selected_skill")
                    if desired_skill != selected_skill:
                        if not self._model_speaking and not self._output_text:
                            # Input transcription arrives asynchronously. Refresh
                            # the skill after intent becomes visible, even when
                            # edge_delta would otherwise suppress an unchanged
                            # sensor snapshot.
                            await self._send_latest_context(
                                ws, force=True, reason="intent_update"
                            )
                        else:
                            self._interaction_telemetry[
                                "intent_skill_update_missed"
                            ] = True
                            self._interaction_telemetry[
                                "detected_skill_after_response_started"
                            ] = desired_skill

            if output_text:
                self._output_text = self._merge_text(self._output_text, output_text)
                await self.hud.update({"llm_response": self._output_text})

            for part in model_parts:
                inline = part.get("inlineData") or {}
                if inline.get("data"):
                    self._model_speaking = True
                    if self._first_audio_latency_ms is None and self._speech_started_at is not None:
                        self._first_audio_latency_ms = round(
                            (time.monotonic() - self._speech_started_at) * 1000.0, 1
                        )
                    self.playback.enqueue(base64.b64decode(inline["data"]))

            if content.get("turnComplete"):
                self._interaction_telemetry["server_turn_complete_events"] = (
                    self._interaction_telemetry.get("server_turn_complete_events", 0) + 1
                )
                self._model_speaking = False
                if self._input_mode == INPUT_MODE_TEXT:
                    # Text mode has no inputTranscription, so seed the audit
                    # field from the fixed request instead of leaving it empty.
                    if not self._input_text:
                        self._input_text = self._replay_request.request_text
                already_logged = self._interaction_telemetry.get(
                    "turn_logged", False
                )
                if already_logged:
                    # Duplicate turnComplete for an already-recorded turn must
                    # not create a phantom second interaction.
                    self._interaction_telemetry["duplicate_turn_complete_ignored"] = (
                        self._interaction_telemetry.get(
                            "duplicate_turn_complete_ignored", 0
                        ) + 1
                    )
                elif self._input_text or self._output_text:
                    usage_delta = usage_snapshot_delta(
                        self._latest_usage_snapshot, self._usage_at_previous_turn
                    )
                    if self._latest_usage_snapshot is not None:
                        self._usage_at_previous_turn = dict(self._latest_usage_snapshot)
                    # Text-replay mode runs without a microphone object, so the
                    # mic counters must not be dereferenced unconditionally.
                    dropped_chunks = (
                        self.microphone.dropped_audio_chunks
                        if self.microphone is not None else 0
                    )
                    interaction_metadata = dict(self._interaction_telemetry)
                    interaction_metadata.update({
                        "first_audio_after_local_vad_ms": self._first_audio_latency_ms,
                        "latest_usage_metadata": self._latest_usage_snapshot,
                        "input_transcript_missing": not bool(self._input_text.strip()),
                        "response_transcript_missing": not bool(self._output_text.strip()),
                        "detected_user_task": detect_user_task(self._input_text),
                        "mic_dropped_chunks_total": dropped_chunks,
                        "mic_dropped_chunks_during_turn": (
                            dropped_chunks
                            - interaction_metadata.get("mic_dropped_chunks_at_turn_start", 0)
                        ),
                        "connection_attempts": self._connection_attempts,
                        "websocket_disconnects": self._websocket_disconnects,
                        # Live usageMetadata is session-cumulative where
                        # provided, so this delta is a session-counter interval,
                        # not an exact single-turn attribution.
                        "usage_delta_since_previous_log": usage_delta,
                        "usage_scope": "session_cumulative_snapshot_delta",
                        "model": MODEL_NAME,
                        "variant": self._variant,
                        "context_policy": self._context_policy,
                        "skill_mode": self._skill_mode,
                        "scenario_id": os.getenv("WEBPULSE_SCENARIO_ID", "unspecified"),
                        "repetition": os.getenv("WEBPULSE_REPETITION", "unspecified"),
                        "run_order": os.getenv("WEBPULSE_RUN_ORDER", "unspecified"),
                        "prompt_version": os.getenv("WEBPULSE_PROMPT_VERSION", "wellness_prompt_v4_calibrated_affect"),
                        "sensor_feed_mode": self._sensor_feed_mode,
                "input_mode": self._input_mode,
                "replay_request_id": (
                    self._replay_request.request_id if self._replay_request else None
                ),
                "replay_scenario_id": (
                    self._replay_request.scenario_id if self._replay_request else None
                ),
                "vad_tested": self._input_mode != INPUT_MODE_TEXT,
                "asr_tested": self._input_mode != INPUT_MODE_TEXT,
                "microphone_timing_tested": self._input_mode != INPUT_MODE_TEXT,
                        "rppg_backend_requested": (
                            os.getenv("RPPG_BACKEND", "deep")
                            if self._sensor_feed_mode == "camera_live" else None
                        ),
                        "rppg_backend_actual": self.current_state.get("backend_used"),
                    })

                    answer_summary = interaction_metadata.get(
                        "answer_time_raw_signal_summary"
                    )
                    if not isinstance(answer_summary, dict):
                        fallback_fused = self._fused_from_current_state()
                        answer_summary = self._build_scored_context(fallback_fused)
                    interaction_metadata.update({
                        "turn_logged": True,
                        "generation_complete_seen": self._generation_complete_seen,
                        "completion": summarize_completion(
                            generation_complete=self._generation_complete_seen,
                            turn_complete=True,
                            interrupted=bool(
                                interaction_metadata.get(
                                    "server_interrupted_events", 0)
                            ),
                            response_text=self._output_text,
                        ),
                    })
                    self._interaction_telemetry.update({
                        "turn_logged": True,
                        "generation_complete_seen": self._generation_complete_seen,
                    })
                    self._replay_turn_logged.set()
                    self.session_logger.log_entry(
                        answer_summary.get("heart_rate_bpm"),
                        answer_summary.get("rmssd_ms"),
                        interaction_metadata.get("answer_time_arousal"),
                        interaction_metadata.get("answer_time_valence"),
                        interaction_metadata.get("answer_time_emotion_label", "unavailable"),
                        self._input_text,
                        self._output_text,
                        raw_signal_summary=answer_summary,
                        interaction_metadata=interaction_metadata,
                    )

                # A completed response owns exactly one pair of transcript
                # buffers. Clear both to prevent the next turn from inheriting
                # or duplicating the previous user's utterance.
                self._input_text = ""
                self._output_text = ""
                self._interaction_telemetry = {}
                self._speech_started_at = None
                self._first_audio_latency_ms = None
                self._generation_complete_seen = False
                if self._input_mode == INPUT_MODE_TEXT and not self._replay_finished:
                    # One fixed request per session: no conversation carry-over
                    # between repetitions.
                    self._replay_finished = True
                    raise ConnectionError("replay_turn_complete")

    @staticmethod
    def _read_transcript(content, field):
        return read_transcript(content, field)

    @staticmethod
    def _merge_text(current, addition):
        return merge_transcript_text(current, addition)


def main():
    if os.name == "nt":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    try:
        asyncio.run(GeminiLiveEmotionAgent().run())
    except KeyboardInterrupt:
        print("\n[Live Agent] Stopped.")


if __name__ == "__main__":
    main()
