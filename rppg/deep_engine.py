"""EfficientPhys-only deep rPPG inference with DirectML-first ONNX Runtime."""

import collections
import os
import time

import cv2
import numpy as np

from fusion.wesad_classifier import WESADHRVClassifier
from fusion.emotion import StressStateSmoother
from rppg.enhancement import ROIEnhancer, compute_bvp_snr
from rppg.evidence_gate import classify_signal_evidence
from rppg.hrv import (
    ArousalSmoother,
    HRSmoother,
    compute_rmssd,
    compute_sdnn,
    estimate_heart_rate_fft,
    find_pulse_peaks,
    map_hrv_to_arousal,
)


class DeepRPPGEngine:
    """Run EfficientPhys on synchronized forehead and bilateral-cheek ROIs.

    EfficientPhys is a single-ROI temporal model, so each available facial
    region is evaluated through its own 10-frame window. Available BVP
    predictions are fused; missing regions reduce confidence to WEAK_SIGNAL.
    HR, HRV, and WESAD operate on that same combined signal.
    """

    REQUIRED_ROIS = ("forehead", "left_cheek", "right_cheek")

    def __init__(self, onnx_path="weights/efficientphys.onnx", frame_depth=10,
                 img_size=72, buffer_seconds=15, fps=30,
                 max_signal_age_seconds=2.0):
        self.onnx_path = onnx_path
        self.frame_depth = frame_depth
        self.img_size = img_size
        self.fps = fps
        self.buffer_size = int(buffer_seconds * fps)
        self.frame_queues = {
            name: collections.deque(maxlen=frame_depth + 1)
            for name in ("forehead", "left_cheek", "right_cheek")
        }
        self.bvp_buffer = collections.deque(maxlen=self.buffer_size)
        self.roi_bvp_buffers = {
            name: collections.deque(maxlen=self.buffer_size)
            for name in self.REQUIRED_ROIS
        }
        self.session = None
        self.input_name = None
        self.output_name = None
        self.active_provider = "Unavailable"
        self.backend_type = "classical_fallback"
        self._last_inference_time = 0.0
        self._min_inference_interval = 0.25
        self.max_signal_age_seconds = float(max_signal_age_seconds)
        self._last_signal_update = None
        self._last_prediction_roi_names = []
        self.roi_enhancer = ROIEnhancer()
        self.hr_smoother = HRSmoother(alpha=0.2)
        self.arousal_smoother = ArousalSmoother(alpha=0.35)
        self.wesad_classifier = WESADHRVClassifier()
        self.stress_smoother = StressStateSmoother()
        self._init_session()

    def _reset_temporal_state(self):
        """Prevent smoother state from leaking across disconnected signal segments."""
        self.hr_smoother.reset()
        self.arousal_smoother.reset()
        self.stress_smoother.reset()

    def _init_session(self):
        if not os.path.exists(self.onnx_path):
            print(f"[Deep rPPG] EfficientPhys model not found: {self.onnx_path}")
            return
        try:
            import onnxruntime as ort
            providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
            self.session = ort.InferenceSession(self.onnx_path, providers=providers)
            active = self.session.get_providers()
            self.active_provider = active[0] if active else "Unavailable"
            self.input_name = self.session.get_inputs()[0].name
            self.output_name = self.session.get_outputs()[0].name
            self.backend_type = "efficientphys_onnx"
            print(f"[Deep rPPG] ONNX providers: {active}")
            print("[Deep rPPG] EfficientPhys execution: "
                  f"{'GPU (DirectML)' if self.active_provider == 'DmlExecutionProvider' else 'CPU fallback'}")
        except Exception as exc:
            print(f"[Deep rPPG] EfficientPhys ONNX unavailable: {exc}")

    def preprocess_roi(self, roi_bgr):
        if roi_bgr is None or roi_bgr.size == 0:
            return None
        # Face capture supplies raw crops. Enhancement is applied exactly once
        # here so temporal color changes are not amplified by double CLAHE/
        # gamma processing before EfficientPhys.
        enhanced = self.roi_enhancer.enhance(roi_bgr)
        rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        return np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))

    def _infer(self, frames):
        if self.session is None:
            return None
        # EfficientPhys expects T+1 raw frames and computes torch.diff internally.
        model_input = np.asarray(frames, dtype=np.float32)
        try:
            output = self.session.run([self.output_name], {self.input_name: model_input})[0]
            return np.asarray(output).reshape(-1)
        except Exception as exc:
            print(f"[Deep rPPG] EfficientPhys inference failed: {exc}")
            return None

    def process_frame(self, rois_dict, quality_meta=None):
        quality_meta = quality_meta or {"is_low_light": True, "mean_brightness": 0.0}
        if isinstance(rois_dict, np.ndarray):
            rois_dict = {"forehead": {"crop": rois_dict, "status": "USABLE"}}
        rois_dict = rois_dict or {}
        usable = []
        for name, queue in self.frame_queues.items():
            info = rois_dict.get(name, {})
            if info.get("status") == "USABLE":
                frame = self.preprocess_roi(info.get("crop"))
                if frame is not None:
                    queue.append(frame)
                    usable.append(name)
                else:
                    queue.clear()
            else:
                # Do not let an old ROI window survive an occlusion and get
                # paired with fresh data from the other facial regions.
                queue.clear()

        if not usable:
            # Clear old signal history so a lost face cannot leak stale pulse
            # estimates into a later session segment.
            self.bvp_buffer.clear()
            for roi_buffer in self.roi_bvp_buffers.values():
                roi_buffer.clear()
            self._reset_temporal_state()
            self._last_inference_time = 0.0
            self._last_signal_update = None
            self._last_prediction_roi_names = []
            return self._result(
                "UNAVAILABLE", quality_meta, confidence_low=True,
                stress="UNAVAILABLE", roi_names=usable,
                gate_reason="face_or_roi_unavailable",
            )

        now = time.time()
        ready = [name for name in self.REQUIRED_ROIS
                 if name in usable and len(self.frame_queues[name]) == self.frame_depth + 1]
        if len(usable) < len(self.REQUIRED_ROIS):
            # Partial coverage is a quality failure, not a calibration delay.
            self.bvp_buffer.clear()
            for roi_buffer in self.roi_bvp_buffers.values():
                roi_buffer.clear()
            self._last_signal_update = None
            self._reset_temporal_state()
            return self._result(
                "WEAK_SIGNAL", quality_meta, confidence_low=True,
                stress="UNAVAILABLE", roi_names=list(usable),
                gate_reason="partial_roi_coverage",
            )

        if len(ready) < len(self.REQUIRED_ROIS):
            # A recently reacquired ROI needs a fresh temporal window; do not
            # continue presenting a previously fused estimate as current.
            self.bvp_buffer.clear()
            for roi_buffer in self.roi_bvp_buffers.values():
                roi_buffer.clear()
            self._last_signal_update = None
            self._reset_temporal_state()
            return self._result(
                "CALIBRATING", quality_meta, confidence_low=True,
                stress="UNAVAILABLE", roi_names=list(usable),
                gate_reason="roi_temporal_windows_not_ready",
            )

        if ready and now - self._last_inference_time >= self._min_inference_interval:
            predictions = {}
            for name in ready:
                result = self._infer(list(self.frame_queues[name]))
                if result is not None and result.size:
                    predictions[name] = result
            self._last_inference_time = now
            self._last_prediction_roi_names = list(predictions)
            if len(predictions) == len(self.REQUIRED_ROIS):
                common_length = min(len(result) for result in predictions.values())
                aligned = np.asarray(
                    [predictions[name][-common_length:] for name in self.REQUIRED_ROIS],
                    dtype=np.float64,
                )
                fused = np.median(aligned, axis=0)
                new_count = max(1, int(self.fps * self._min_inference_interval))
                self.bvp_buffer.extend(fused[-new_count:].tolist())
                for name in self.REQUIRED_ROIS:
                    self.roi_bvp_buffers[name].extend(
                        predictions[name][-new_count:].tolist()
                    )
                self._last_signal_update = now
            else:
                # Never combine a partial/failed inference with older fused data.
                self.bvp_buffer.clear()
                for roi_buffer in self.roi_bvp_buffers.values():
                    roi_buffer.clear()
                self._last_signal_update = None
                self._reset_temporal_state()
                return self._result(
                    "WEAK_SIGNAL", quality_meta, confidence_low=True,
                    stress="UNAVAILABLE", roi_names=list(usable),
                    gate_reason="roi_inference_incomplete",
                )

        signal = np.asarray(self.bvp_buffer, dtype=np.float64)
        required_samples = int(self.fps * 4)
        if len(signal) < required_samples:
            self._reset_temporal_state()
            return self._result(
                "CALIBRATING", quality_meta, confidence_low=True,
                stress="UNAVAILABLE", roi_names=list(usable),
                gate_reason="insufficient_signal_history",
            )

        if (self._last_signal_update is None
                or now - self._last_signal_update > self.max_signal_age_seconds):
            self._reset_temporal_state()
            return self._result(
                "WEAK_SIGNAL", quality_meta, confidence_low=True,
                stress="UNAVAILABLE", roi_names=list(usable),
                gate_reason="stale_or_missing_inference",
            )

        if (quality_meta.get("is_low_light")
                and float(quality_meta.get("mean_brightness", 0.0)) < 24.0):
            self._reset_temporal_state()
            return self._result(
                "WEAK_SIGNAL", quality_meta, confidence_low=True,
                stress="UNAVAILABLE", roi_names=list(usable),
                gate_reason="poor_lighting",
            )

        try:
            min_snr_db = float(os.getenv("WEBPULSE_SNR_THRESHOLD_DB", "-5.0"))
        except ValueError:
            min_snr_db = -5.0

        snr_db, _ = compute_bvp_snr(
            signal, self.fps, min_snr_db=min_snr_db
        )
        decision = classify_signal_evidence(
            sample_count=len(signal),
            fps=self.fps,
            roi_count=len(usable),
            snr_db=snr_db,
            face_detected=True,
            required_rois=len(self.REQUIRED_ROIS),
            minimum_seconds=4.0,
            minimum_snr_db=min_snr_db,
        )
        if decision.status != "GOOD":
            self._reset_temporal_state()
            return self._result(
                decision.status, quality_meta, confidence_low=True,
                stress="UNAVAILABLE", snr_db=snr_db,
                roi_names=list(usable), gate_reason=decision.reason,
            )

        raw_hr = estimate_heart_rate_fft(signal, self.fps)
        if raw_hr is None:
            self._reset_temporal_state()
            return self._result(
                "WEAK_SIGNAL", quality_meta, confidence_low=True,
                stress="UNAVAILABLE", snr_db=snr_db,
                roi_names=list(usable), gate_reason="heart_rate_estimate_unavailable",
            )

        hr = self.hr_smoother.update(raw_hr)
        roi_hr_estimates = {}
        for name, roi_buffer in self.roi_bvp_buffers.items():
            if len(roi_buffer) >= required_samples:
                roi_hr = estimate_heart_rate_fft(
                    np.asarray(roi_buffer, dtype=np.float64), self.fps
                )
                if roi_hr is not None:
                    roi_hr_estimates[name] = round(float(roi_hr), 2)
        roi_hr_spread = (
            round(max(roi_hr_estimates.values()) - min(roi_hr_estimates.values()), 2)
            if len(roi_hr_estimates) >= 2 else None
        )
        peaks = find_pulse_peaks(signal, self.fps)
        rmssd = compute_rmssd(peaks, self.fps)
        sdnn = compute_sdnn(peaks, self.fps)
        stress = "UNAVAILABLE"
        arousal = None
        stress_prediction_source = None
        stress_prediction_confidence = None
        stress_prediction_raw_label = None
        if rmssd is not None and sdnn is not None:
            prediction = self.wesad_classifier.predict(
                rmssd, heart_rate=hr, sdnn=sdnn
            )
            if prediction.get("stress_state") != "UNAVAILABLE":
                stress_prediction_source = prediction.get("source")
                # Only the trained classifier emits a probability. The
                # threshold fallback's historical 0.85 constant is not a
                # calibrated confidence estimate and must not be shown as one.
                stress_prediction_confidence = (
                    prediction.get("confidence")
                    if prediction.get("source") == "wesad_rf" else None
                )
                stress_prediction_raw_label = prediction.get("stress_state")
                stress, temporal_arousal = self.stress_smoother.update(
                    prediction.get("stress_state", "UNAVAILABLE"),
                    prediction.get("arousal_score", map_hrv_to_arousal(rmssd)),
                )
                arousal = self.arousal_smoother.update(temporal_arousal)
        else:
            # A good HR estimate does not imply enough valid peaks for HRV.
            # Do not retain a previous segment's stress/arousal classification.
            self.stress_smoother.reset()
            self.arousal_smoother.reset()

        return self._result(
            "GOOD", quality_meta, confidence_low=False, hr=hr,
            raw_hr=raw_hr, roi_hr_estimates=roi_hr_estimates,
            roi_hr_spread=roi_hr_spread,
            near_hr_search_limit=raw_hr >= 118.0,
            rmssd=rmssd, arousal=arousal, stress=stress, snr_db=snr_db,
            stress_source=stress_prediction_source,
            stress_confidence=stress_prediction_confidence,
            stress_raw_label=stress_prediction_raw_label,
            roi_names=list(usable), gate_reason=decision.reason,
        )

    def _result(
        self, quality, meta, confidence_low, hr=None, raw_hr=None,
        roi_hr_estimates=None, roi_hr_spread=None, near_hr_search_limit=False,
        rmssd=None, arousal=None, stress="UNAVAILABLE", snr_db=None,
        stress_source=None, stress_confidence=None, stress_raw_label=None,
        roi_names=None, gate_reason=None
    ):
        return {
            # None means no defensible estimate exists; never substitute defaults
            # such as 70 BPM, 35 ms RMSSD, or 0.5 arousal for missing evidence.
            "heart_rate": hr,
            "raw_heart_rate_bpm": raw_hr,
            "roi_hr_estimates_bpm": dict(roi_hr_estimates or {}),
            "roi_hr_spread_bpm": roi_hr_spread,
            "near_hr_search_limit": bool(near_hr_search_limit),
            "rmssd": rmssd,
            "arousal_score": arousal,
            "stress_state": stress,
            "stress_classifier_source": stress_source,
            "stress_classifier_confidence": (
                float(stress_confidence)
                if stress_confidence is not None
                and np.isfinite(float(stress_confidence))
                else None
            ),
            "stress_classifier_raw_label": stress_raw_label,
            "predicted_bvp": float(self.bvp_buffer[-1]) if self.bvp_buffer else None,
            "backend": self.backend_type,
            "execution_provider": self.active_provider,
            "face_detected": quality != "UNAVAILABLE",
            "quality_status": quality,
            "quality_reason": gate_reason,
            "snr_db": round(float(snr_db), 1) if snr_db is not None else None,
            "is_low_light": bool(meta.get("is_low_light", False)),
            "mean_brightness": meta.get("mean_brightness", 0.0),
            "confidence_low": confidence_low,
            "roi_names": list(roi_names or []),
            "roi_count": len(roi_names or []),
            "timestamp_unix": time.time(),
        }
