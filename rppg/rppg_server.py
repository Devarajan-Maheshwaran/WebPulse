"""
rppg/rppg_server.py — Process 1: Video Capture, rPPG Producer Server & Live HUD Interface.

Runs as Process 1:
  - Captures webcam frames & detects face ROI (MediaPipe / Haar Cascade).
  - Extracts green-channel signal, detrends, bandpass filters, and estimates:
      - heart_rate (BPM)
      - hrv (RMSSD in ms)
      - arousal_score [0.05, 0.95]
  - Hosts a TCP Socket Server on localhost:5001 broadcasting rPPG metrics as JSON lines.
  - Receives live HUD update payloads from Process 3 (app.py) over TCP socket.
  - Renders complete WebPulse visual overlay interface using rppg.hud.
"""

import sys
import os
import time
import json
import queue
import socket
import threading
import numpy as np
import cv2

# Add parent directory to path for module imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from rppg.capture import FaceROICapturer
from rppg.signal_proc import extract_roi_green_channel, detrend_signal, butterworth_bandpass_filter
from rppg.hrv import estimate_heart_rate_fft, find_pulse_peaks, compute_rmssd, compute_sdnn, map_hrv_to_arousal, HRSmoother
from rppg.hud import draw_overlay_hud
from rppg.deep_engine import DeepRPPGEngine
from rppg.enhancement import compute_bvp_snr
from rppg.evidence_gate import classify_signal_evidence
from fusion.wesad_classifier import WESADHRVClassifier
from fusion.emotion import StressStateSmoother


class StateBrokerPublisher:
    """Non-blocking publisher so IPC can never stall camera inference."""

    def __init__(self):
        self.queue = queue.Queue(maxsize=2)
        self.running = False
        self.worker = None

    def start(self):
        self.running = True
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    def publish(self, state):
        if self.queue.full():
            try:
                self.queue.get_nowait()
            except queue.Empty:
                pass
        self.queue.put_nowait(dict(state))

    def stop(self):
        self.running = False

    def _run(self):
        while self.running:
            try:
                state = self.queue.get(timeout=0.25)
            except queue.Empty:
                continue
            try:
                with socket.create_connection(("127.0.0.1", 5003), timeout=0.25) as client:
                    client.sendall((json.dumps({"type": "publish", "state": state}) + "\n").encode("utf-8"))
            except OSError:
                # Broker may start after the vision process; keep camera running.
                pass


def draw_capture_guides(frame, face_box, rois):
    """Render only the camera guidance; it never alters the ROI crops or model input."""
    if face_box is None:
        return frame

    overlay = frame.copy()
    fx, fy, fw, fh = face_box
    guide_color = (185, 185, 185)
    corner = max(12, min(fw, fh) // 7)

    # A face guide uses four quiet corner marks instead of a distracting full box.
    for x, y, dx, dy in (
        (fx, fy, 1, 1), (fx + fw, fy, -1, 1),
        (fx, fy + fh, 1, -1), (fx + fw, fy + fh, -1, -1),
    ):
        cv2.line(overlay, (x, y), (x + dx * corner, y), guide_color, 1, cv2.LINE_AA)
        cv2.line(overlay, (x, y), (x, y + dy * corner), guide_color, 1, cv2.LINE_AA)

    for roi_data in (rois or {}).values():
        if roi_data.get("box") is None:
            continue
        rx, ry, rw, rh = roi_data["box"]
        usable = roi_data.get("status") == "USABLE"
        color = (205, 185, 65) if usable else (90, 95, 185)
        cv2.rectangle(overlay, (rx, ry), (rx + rw, ry + rh), color, -1)
        cv2.rectangle(overlay, (rx, ry), (rx + rw, ry + rh), color, 1, cv2.LINE_AA)

    # Keep the fill barely visible so it communicates model regions without obscuring the face.
    cv2.addWeighted(overlay, 0.10, frame, 0.90, 0, frame)
    cv2.putText(frame, "rPPG regions", (fx, max(18, fy - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, guide_color, 1, cv2.LINE_AA)
    return frame


class RPPGTCPServer:
    """Bi-directional TCP Socket Server for broadcasting rPPG metrics & receiving HUD updates."""

    def __init__(self, host="127.0.0.1", port=5001, on_hud_update=None):
        self.host = host
        self.port = port
        self.on_hud_update = on_hud_update
        self.clients = []
        self.lock = threading.Lock()
        self.running = False
        self.server_socket = None

    def start(self):
        self.running = True
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_socket.bind((self.host, self.port))
        self.server_socket.listen(5)
        print(f"[rPPG Server] Listening for TCP connections on {self.host}:{self.port}...")

        accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
        accept_thread.start()

    def _accept_loop(self):
        while self.running:
            try:
                client_sock, addr = self.server_socket.accept()
                with self.lock:
                    self.clients.append(client_sock)
                print(f"[rPPG Server] Client connected from {addr}")

                recv_thread = threading.Thread(target=self._client_recv_loop, args=(client_sock,), daemon=True)
                recv_thread.start()
            except Exception:
                break

    def _client_recv_loop(self, client_sock):
        buffer = ""
        while self.running:
            try:
                data = client_sock.recv(1024).decode("utf-8")
                if not data:
                    break
                buffer += data
                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    if line.strip():
                        try:
                            payload = json.loads(line.strip())
                            if payload.get("type") == "hud_update" and self.on_hud_update:
                                self.on_hud_update(payload)
                        except Exception:
                            pass
            except Exception:
                break

    def broadcast(self, payload_dict):
        message = (json.dumps(payload_dict) + "\n").encode("utf-8")
        with self.lock:
            disconnected = []
            for client in self.clients:
                try:
                    client.sendall(message)
                except Exception:
                    disconnected.append(client)
            for client in disconnected:
                self.clients.remove(client)

    def stop(self):
        self.running = False
        if self.server_socket:
            self.server_socket.close()
        with self.lock:
            for client in self.clients:
                try:
                    client.close()
                except Exception:
                    pass
            self.clients.clear()


def run_rppg_server():
    print("=" * 70)
    print("  Process 1: WebPulse rPPG Producer & Visual Interface Server (localhost:5001)")
    print("=" * 70)
    print("Press 'q' in video window to stop server.\n")

    hud_state = {
        "heart_rate": None,
        "rmssd": None,
        "arousal": None,
        "valence": 0.0,
        "stress_label": "UNAVAILABLE",
        "emotion_label": "sensor-unavailable",
        "emotion_desc": "Reliable physiological evidence is unavailable.",
        "transcript": "",
        "llm_response": "",
        "face_detected": False,
        "execution_provider": "Unknown",
        "roi_count": 0
    }
    hud_lock = threading.Lock()

    def update_hud_from_client(payload):
        with hud_lock:
            if "valence" in payload:
                hud_state["valence"] = payload["valence"]
            if "transcript" in payload:
                hud_state["transcript"] = payload["transcript"]
            if "emotion_label" in payload:
                hud_state["emotion_label"] = payload["emotion_label"]
            if "emotion_desc" in payload:
                hud_state["emotion_desc"] = payload["emotion_desc"]
            if "stress_label" in payload:
                hud_state["stress_label"] = payload["stress_label"]
            if "roi_count" in payload:
                hud_state["roi_count"] = payload["roi_count"]
            if "llm_response" in payload:
                hud_state["llm_response"] = payload["llm_response"]

    server = RPPGTCPServer(host="127.0.0.1", port=5001, on_hud_update=update_hud_from_client)
    server.start()
    broker_publisher = StateBrokerPublisher()
    broker_publisher.start()

    video_capturer = FaceROICapturer(camera_index=0)
    if not video_capturer.start():
        print("[ERROR] Webcam unavailable. Exiting rPPG server.")
        server.stop()
        broker_publisher.stop()
        return

    backend_mode = os.getenv("RPPG_BACKEND", "deep").lower()
    print(f"[rPPG Server] Active Backend Configuration Mode: '{backend_mode.upper()}'")

    deep_engine = None
    if backend_mode != "classical":
        try:
            deep_engine = DeepRPPGEngine(onnx_path="weights/efficientphys.onnx", frame_depth=10, img_size=72)
            if deep_engine.session is None:
                print("[WARNING] EfficientPhys session is unavailable. Activating classical fallback.")
                deep_engine = None
            else:
                print("[rPPG Server] Deep rPPG Engine loaded successfully.")
        except Exception as e:
            print(f"[WARNING] Could not load Deep rPPG Engine ({e}). Falling back to Classical Green-Channel.")
            deep_engine = None

    print("\n" + "=" * 65)
    print("  [DEBUG STEP 1: STARTUP PROOF SUMMARY]")
    print(f"    1. Active Detector:           {video_capturer.detector_name}")
    print(f"    2. Deep rPPG Backend Mode:    {backend_mode.upper()}")
    print(f"    3. EfficientPhys Model Found: {os.path.exists('weights/efficientphys.onnx')}")
    print(f"    4. ONNX Active Session:       {deep_engine.session is not None if deep_engine else False}")
    print(f"    5. Execution Provider:        {deep_engine.active_provider if deep_engine else 'N/A'}")
    print(f"    6. Fallbacks Active:          {'NONE' if video_capturer.detector_name == 'MEDIAPIPE' and deep_engine and deep_engine.backend_type == 'efficientphys_onnx' else 'HAAR/CLASSICAL ACTIVE'}")
    print("=" * 65 + "\n")

    hr_smoother = HRSmoother(history_size=5, alpha=0.3)


    fallback_roi_names = ("forehead", "left_cheek", "right_cheek")
    raw_g_signals = {name: [] for name in fallback_roi_names}
    fallback_wesad = WESADHRVClassifier()
    fallback_stress_smoother = StressStateSmoother()
    fps_estimate = 30.0
    start_time = time.time()
    last_broadcast_time = 0
    frame_count = 0

    window_title = "webpulse - Multimodal Emotion Companion"
    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
    try:
        cv2.setWindowProperty(window_title, cv2.WND_PROP_ASPECT_RATIO, cv2.WINDOW_KEEPRATIO)
    except Exception:
        pass

    bvp_history = []

    try:
        while True:
            ret, frame = video_capturer.get_frame()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            frame_count += 1
            rois, full_face_box, method = video_capturer.extract_multi_roi(frame)
            
            # Default quality meta if no face
            quality_meta = {"is_low_light": True, "mean_brightness": 0.0}
            if rois is not None:
                brightness = [v["mean_b"] for v in rois.values() if v["status"] == "USABLE"]
                if brightness:
                    mean_brightness = float(np.mean(brightness))
                    quality_meta = {"is_low_light": mean_brightness < 32.0,
                                    "mean_brightness": mean_brightness}

            display_frame = frame.copy()

            face_detected = full_face_box is not None
            current_hr = None
            current_rmssd = None
            raw_arousal = None
            backend_used = "efficientphys_onnx" if deep_engine is not None else "classical"
            quality_status = "UNAVAILABLE"
            stress_label = "UNAVAILABLE"
            stress_classifier_source = None
            stress_classifier_confidence = None
            stress_classifier_raw_label = None
            deep_res = None
            snr_db_current = None
            quality_reason_current = "face_or_roi_unavailable"
            raw_hr_bpm_current = None
            roi_hr_estimates_current = {}
            roi_hr_spread_current = None
            near_hr_search_limit = False

            if face_detected:
                quality_reason_current = "signal_evaluation_pending"
                display_frame = draw_capture_guides(display_frame, full_face_box, rois)

                if deep_engine is not None:
                    # Run EfficientPhys ONNX + low-light preprocessing with all ROIs.
                    deep_res = deep_engine.process_frame(rois, quality_meta=quality_meta)
                    current_hr = deep_res["heart_rate"]
                    current_rmssd = deep_res["rmssd"]
                    raw_arousal = deep_res["arousal_score"]
                    stress_label = deep_res.get("stress_state", "NORMAL")
                    stress_classifier_source = deep_res.get("stress_classifier_source")
                    stress_classifier_confidence = deep_res.get("stress_classifier_confidence")
                    stress_classifier_raw_label = deep_res.get("stress_classifier_raw_label")
                    backend_used = deep_res["backend"]
                    hud_state["execution_provider"] = deep_res.get("execution_provider", "Unknown")
                    quality_status = deep_res.get("quality_status", "UNAVAILABLE")
                    quality_reason_current = deep_res.get("quality_reason")
                    snr_db_current = deep_res.get("snr_db")
                    raw_hr_bpm_current = deep_res.get("raw_heart_rate_bpm")
                    roi_hr_estimates_current = deep_res.get("roi_hr_estimates_bpm", {})
                    roi_hr_spread_current = deep_res.get("roi_hr_spread_bpm")
                    near_hr_search_limit = deep_res.get("near_hr_search_limit", False)
                    predicted_bvp = deep_res.get("predicted_bvp")
                    if predicted_bvp is not None:
                        bvp_history.append(predicted_bvp)
                else:
                    # Classical fallback combines every currently usable ROI.
                    # Missing regions are cleared and lower confidence rather
                    # than stopping the stream or reusing stale samples.
                    active_fallback_rois = []
                    for name in fallback_roi_names:
                        roi_info = (rois or {}).get(name, {})
                        if roi_info.get("status") == "USABLE":
                            g_val = extract_roi_green_channel(roi_info.get("crop"))
                            if g_val is not None:
                                raw_g_signals[name].append(g_val)
                                active_fallback_rois.append(name)
                        else:
                            raw_g_signals[name].clear()
                    if active_fallback_rois:
                        bvp_history.append(float(np.median([
                            raw_g_signals[name][-1] for name in active_fallback_rois
                        ])))
            elif deep_engine is not None:
                # Run the engine even when the face disappears so it can clear
                # stale ROI/BVP history and publish an explicit UNAVAILABLE state.
                deep_res = deep_engine.process_frame({}, quality_meta=quality_meta)
                current_hr = deep_res.get("heart_rate")
                raw_hr_bpm_current = deep_res.get("raw_heart_rate_bpm")
                roi_hr_estimates_current = deep_res.get("roi_hr_estimates_bpm", {})
                roi_hr_spread_current = deep_res.get("roi_hr_spread_bpm")
                near_hr_search_limit = deep_res.get("near_hr_search_limit", False)
                current_rmssd = deep_res.get("rmssd")
                raw_arousal = deep_res.get("arousal_score")
                stress_label = deep_res.get("stress_state", "UNAVAILABLE")
                backend_used = deep_res.get("backend", backend_used)
                quality_status = deep_res.get("quality_status", "UNAVAILABLE")
                quality_reason_current = deep_res.get("quality_reason")
                hud_state["execution_provider"] = deep_res.get("execution_provider", "Unknown")
                bvp_history.clear()
            else:
                # Do not reuse classical samples, smoothed HR, or visual pulse
                # history across face loss.
                for name in fallback_roi_names:
                    raw_g_signals[name].clear()
                hr_smoother.history.clear()
                hr_smoother.last_smoothed = None
                bvp_history.clear()
                quality_status = "UNAVAILABLE"
                stress_label = "UNAVAILABLE"

            for name in fallback_roi_names:
                if len(raw_g_signals[name]) > 120:
                    raw_g_signals[name].pop(0)
            if len(bvp_history) > 120:
                bvp_history.pop(0)

            elapsed = time.time() - start_time
            if elapsed > 0:
                fps_estimate = frame_count / elapsed

            ready_fallback_rois = [
                name for name in fallback_roi_names
                if len(raw_g_signals[name]) >= int(fps_estimate * 3)
            ]
            if deep_engine is None and face_detected:
                required_fallback_samples = int(fps_estimate * 4)
                if not any(raw_g_signals[name] for name in fallback_roi_names):
                    quality_status = "UNAVAILABLE"
                    quality_reason_current = "no_usable_roi"
                elif len(ready_fallback_rois) < len(fallback_roi_names):
                    quality_status = (
                        "CALIBRATING"
                        if all(len(raw_g_signals[name]) < required_fallback_samples
                               for name in fallback_roi_names)
                        else "WEAK_SIGNAL"
                    )
                    quality_reason_current = (
                        "insufficient_signal_history"
                        if quality_status == "CALIBRATING"
                        else "partial_roi_coverage"
                    )
                elif min(len(raw_g_signals[name]) for name in fallback_roi_names) < required_fallback_samples:
                    quality_status = "CALIBRATING"
                    quality_reason_current = "insufficient_signal_history"
                elif quality_meta.get("is_low_light") and float(
                    quality_meta.get("mean_brightness", 0.0)
                ) < 24.0:
                    quality_status = "WEAK_SIGNAL"
                    quality_reason_current = "poor_lighting"
                else:
                    filtered_rois = []
                    for name in fallback_roi_names:
                        detrended = detrend_signal(raw_g_signals[name])
                        filtered_rois.append(butterworth_bandpass_filter(detrended, fps=fps_estimate))
                    common_length = min(len(signal) for signal in filtered_rois)
                    filtered = np.median(
                        np.asarray([signal[-common_length:] for signal in filtered_rois]), axis=0
                    )
                    try:
                        min_snr_db = float(os.getenv("WEBPULSE_SNR_THRESHOLD_DB", "-5.0"))
                    except ValueError:
                        min_snr_db = -5.0
                    snr_db_current, _ = compute_bvp_snr(
                        filtered, fps_estimate, min_snr_db=min_snr_db
                    )
                    decision = classify_signal_evidence(
                        sample_count=len(filtered),
                        fps=fps_estimate,
                        roi_count=len(ready_fallback_rois),
                        snr_db=snr_db_current,
                        face_detected=True,
                        minimum_seconds=4.0,
                        minimum_snr_db=min_snr_db,
                    )
                    quality_status = decision.status
                    quality_reason_current = decision.reason
                    if quality_status == "GOOD":
                        raw_hr_bpm = estimate_heart_rate_fft(filtered, fps=fps_estimate)
                        if raw_hr_bpm is not None:
                            current_hr = hr_smoother.update(raw_hr_bpm)
                            peaks = find_pulse_peaks(filtered, fps=fps_estimate)
                            current_rmssd = compute_rmssd(peaks, fps=fps_estimate)
                            current_sdnn = compute_sdnn(peaks, fps=fps_estimate)
                            if current_rmssd is not None and current_sdnn is not None:
                                prediction = fallback_wesad.predict(
                                    current_rmssd, heart_rate=current_hr, sdnn=current_sdnn
                                )
                                if prediction.get("stress_state") != "UNAVAILABLE":
                                    stress_label, raw_arousal = fallback_stress_smoother.update(
                                        prediction.get("stress_state", "UNAVAILABLE"),
                                        prediction.get("arousal_score", map_hrv_to_arousal(current_rmssd)),
                                    )
                            else:
                                quality_reason_current = "hrv_feature_unavailable"
                        else:
                            quality_status = "WEAK_SIGNAL"
                            quality_reason_current = "heart_rate_estimate_unavailable"
                    if quality_status != "GOOD":
                        current_hr = None
                        current_rmssd = None
                        raw_arousal = None
                        stress_label = "UNAVAILABLE"
                        stress_classifier_source = None
                        stress_classifier_confidence = None
                        stress_classifier_raw_label = None
            with hud_lock:
                hud_state["heart_rate"] = current_hr
                hud_state["rmssd"] = current_rmssd
                # Do not render a placeholder as a measured arousal value.
                hud_state["arousal"] = raw_arousal
                hud_state["stress_label"] = stress_label
                hud_state["face_detected"] = face_detected
                hud_state["quality_status"] = quality_status
                hud_state["backend_used"] = backend_used
                if deep_res:
                    hud_state["roi_count"] = deep_res.get("roi_count", 0)
                else:
                    hud_state["roi_count"] = len(fallback_roi_names) if (face_detected and rois and all(rois.get(n, {}).get("status") == "USABLE" for n in fallback_roi_names)) else 0
                current_hud_snapshot = hud_state.copy()

            # Broadcast metrics over TCP every 1 second
            now = time.time()
            if now - last_broadcast_time >= 1.0:
                last_broadcast_time = now
                payload = {
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()),
                    "timestamp_unix": now,
                    "heart_rate": current_hr,
                    "hrv": current_rmssd,
                    "arousal": raw_arousal,
                    "stress_state": stress_label,
                    "stress_classifier_source": stress_classifier_source,
                    "stress_classifier_confidence": stress_classifier_confidence,
                    "stress_classifier_raw_label": stress_classifier_raw_label,
                    "face_detected": face_detected,
                    "backend_used": backend_used,
                    "quality_status": quality_status,
                    "execution_provider": hud_state.get("execution_provider", "Unknown"),
                    "snr_db": snr_db_current,
                    "raw_heart_rate_bpm": raw_hr_bpm_current,
                    "roi_hr_estimates_bpm": roi_hr_estimates_current,
                    "roi_hr_spread_bpm": roi_hr_spread_current,
                    "near_hr_search_limit": near_hr_search_limit,
                    "quality_reason": quality_reason_current,
                    "roi_names": deep_res.get("roi_names", []) if deep_res else ready_fallback_rois,
                    "roi_count": deep_res.get("roi_count", 0) if deep_res else len(ready_fallback_rois),
                }
                server.broadcast(payload)
                broker_publisher.publish(payload)

                hr_str = f"{current_hr:.1f} BPM" if current_hr else "Calibrating..."
                roi_count = payload["roi_count"]
                arousal_str = f"{raw_arousal:.2f}" if raw_arousal is not None else "UNAVAILABLE"
                if backend_used == "efficientphys_onnx":
                    roi_detail = ",".join(
                        f"{name}={value:.1f}"
                        for name, value in roi_hr_estimates_current.items()
                    ) or "unavailable"
                    raw_detail = (
                        f"{raw_hr_bpm_current:.1f}"
                        if raw_hr_bpm_current is not None else "unavailable"
                    )
                    spread_detail = (
                        f"{roi_hr_spread_current:.1f}"
                        if roi_hr_spread_current is not None else "unavailable"
                    )
                    print(
                        f"[rPPG Server ({backend_used})] Sent -> HR: {hr_str} "
                        f"| Raw HR: {raw_detail} | ROI HR: {roi_detail} "
                        f"| ROI spread: {spread_detail} | SNR: {snr_db_current} "
                        f"| At 120-BPM search edge: {near_hr_search_limit} "
                        f"| Arousal: {arousal_str} | Stress: {stress_label} "
                        f"| Quality: {quality_status} | ROIs: {roi_count}/3"
                    )
                else:
                    print(f"[rPPG Server ({backend_used})] Sent -> HR: {hr_str} | Arousal: {arousal_str} | Stress: {stress_label} | Quality: {quality_status} | ROIs: {roi_count}/3")

            # Draw FULL WEBPULSE MODERN HUD OVERLAY INTERFACE
            display_frame = draw_overlay_hud(display_frame, current_hud_snapshot, bvp_history=bvp_history)



            cv2.imshow(window_title, display_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        video_capturer.stop()
        cv2.destroyAllWindows()
        server.stop()
        broker_publisher.stop()
        print("\n[rPPG Server] Stopped.")


if __name__ == "__main__":
    run_rppg_server()
