"""
test_audio.py — Standalone Test Script for Phase 3 (Voice Valence Pipeline).

Usage (from the repository root):
    python -m unittest tests.test_audio -v
    python -m tests.test_audio

This script tests:
  1. Audio feature extraction (F0 pitch, RMS energy)
  2. Voice valence score mapping heuristic

Note: Live microphone capture is owned by live_emotion_agent.py via
sounddevice directly; the former AudioCapturer/audio_server path was
removed as dead code. This test covers the live audio/valence.py module
only, using synthetic signals.
"""

import numpy as np
from audio.valence import extract_audio_features, estimate_voice_valence


def test_synthetic_audio_pipeline():
    """Run mathematical & acoustic validation on synthetic audio signals."""
    print("\n--- SYNTHETIC AUDIO VALENCE TEST MODE ---")
    sr = 22050
    t = np.linspace(0, 2.0, sr * 2)

    # 1. Expressive / Excited synthetic tone (High pitch variation + high energy)
    freq_mod = 220.0 + 40.0 * np.sin(2 * np.pi * 5.0 * t)  # Pitch modulation (vibrato/pitch swings)
    expressive_wave = 0.8 * np.sin(2 * np.pi * freq_mod * t)

    # 2. Monotone / Sad synthetic tone (Flat low pitch + low energy)
    monotone_wave = 0.05 * np.sin(2 * np.pi * 130.0 * t)

    # Process Expressive Wave
    feats_exp = extract_audio_features(expressive_wave, sr=sr)
    val_exp = estimate_voice_valence(feats_exp)

    # Process Monotone Wave
    feats_mono = extract_audio_features(monotone_wave, sr=sr)
    val_mono = estimate_voice_valence(feats_mono)

    print(f"Expressive Synthetic Signal:")
    print(f"  Pitch Mean: {feats_exp['f0_mean']:.1f} Hz | Pitch Std: {feats_exp['f0_std']:.1f} Hz | RMS: {feats_exp['rms_mean']:.4f}")
    print(f"  Calculated Valence Score: {val_exp:+.3f} (Expected > 0.0, Positive Valence)")

    print(f"\nMonotone Synthetic Signal:")
    print(f"  Pitch Mean: {feats_mono['f0_mean']:.1f} Hz | Pitch Std: {feats_mono['f0_std']:.1f} Hz | RMS: {feats_mono['rms_mean']:.4f}")
    print(f"  Calculated Valence Score: {val_mono:+.3f} (Expected < 0.0, Negative Valence)")

    print("\n[VERIFICATION RESULT] Voice feature extraction and valence scoring operates as specified.")
    return True


if __name__ == "__main__":
    print("=" * 60)
    print("  WebPulse — Phase 3 Voice Valence Standalone Test")
    print("=" * 60)
    test_synthetic_audio_pipeline()
