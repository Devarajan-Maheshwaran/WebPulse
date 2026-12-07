"""Pytest collection guard for optional hardware-dependent tests."""

from __future__ import annotations

import os


def _has_audio_device() -> bool:
    if os.getenv("CI"):
        return False
    try:
        import sounddevice as sd
        devices = sd.query_devices()
        return bool(devices)
    except Exception:
        return False


def pytest_collection_modifyitems(config, items):  # pragma: no cover
    import pytest

    if not _has_audio_device():
        skip_audio = pytest.mark.skip(
            reason="Audio hardware device unavailable in headless/CI environment"
        )
        for item in items:
            if "audio_device" in item.keywords:
                item.add_marker(skip_audio)
