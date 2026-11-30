"""Safe audio and context-dispatch gates for Gemini Live."""

def should_forward_microphone_audio(*, model_speaking, playback_active):
    """Do not feed speaker output back into Gemini as microphone input."""
    return not bool(model_speaking or playback_active)


def should_dispatch_speech_end_context(
    *,
    context_update_needed,
    model_speaking,
    playback_active,
):
    """Never inject a new client-content message into an active response."""
    return bool(
        context_update_needed
        and not model_speaking
        and not playback_active
    )


def should_record_voice_analysis(*, speaking, model_speaking, playback_active):
    """Collect voice features only from user speech, never assistant playback."""
    return bool(speaking and not model_speaking and not playback_active)
