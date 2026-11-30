import unittest

from agent.audio_gate import (
    should_dispatch_speech_end_context,
    should_forward_microphone_audio,
    should_record_voice_analysis,
)


class TestAudioGate(unittest.TestCase):
    def test_microphone_is_suppressed_while_model_speaks(self):
        self.assertFalse(
            should_forward_microphone_audio(
                model_speaking=True,
                playback_active=False,
            )
        )

    def test_microphone_is_suppressed_while_playback_or_echo_tail_is_active(self):
        self.assertFalse(
            should_forward_microphone_audio(
                model_speaking=False,
                playback_active=True,
            )
        )

    def test_microphone_is_forwarded_only_when_model_and_playback_are_idle(self):
        self.assertTrue(
            should_forward_microphone_audio(
                model_speaking=False,
                playback_active=False,
            )
        )

    def test_speech_end_context_is_suppressed_during_model_response(self):
        self.assertFalse(
            should_dispatch_speech_end_context(
                context_update_needed=True,
                model_speaking=True,
                playback_active=False,
            )
        )

    def test_speech_end_context_is_suppressed_during_playback_tail(self):
        self.assertFalse(
            should_dispatch_speech_end_context(
                context_update_needed=True,
                model_speaking=False,
                playback_active=True,
            )
        )

    def test_speech_end_context_is_sent_when_needed_and_safe(self):
        self.assertTrue(
            should_dispatch_speech_end_context(
                context_update_needed=True,
                model_speaking=False,
                playback_active=False,
            )
        )

    def test_unneeded_edge_delta_context_is_not_sent(self):
        self.assertFalse(
            should_dispatch_speech_end_context(
                context_update_needed=False,
                model_speaking=False,
                playback_active=False,
            )
        )

    def test_voice_analysis_requires_user_speech_and_idle_playback(self):
        self.assertTrue(
            should_record_voice_analysis(
                speaking=True,
                model_speaking=False,
                playback_active=False,
            )
        )

    def test_voice_analysis_rejects_gemini_playback_echo(self):
        self.assertFalse(
            should_record_voice_analysis(
                speaking=True,
                model_speaking=True,
                playback_active=False,
            )
        )
        self.assertFalse(
            should_record_voice_analysis(
                speaking=True,
                model_speaking=False,
                playback_active=True,
            )
        )

    def test_voice_analysis_rejects_idle_microphone(self):
        self.assertFalse(
            should_record_voice_analysis(
                speaking=False,
                model_speaking=False,
                playback_active=False,
            )
        )


if __name__ == "__main__":
    unittest.main()
