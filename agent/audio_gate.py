"""Small policy gate for microphone forwarding during generated audio."""


def should_forward_microphone_audio(*, model_speaking, playback_active):
    """Do not feed speaker output back into Gemini as microphone input."""
    return not bool(model_speaking or playback_active)
