import asyncio
import unittest

from agent.telemetry import (
    context_dispatch_signature,
    extract_usage_snapshot,
    send_context_and_record,
    should_send_context,
    usage_snapshot_delta,
)


class TestLiveTelemetry(unittest.TestCase):
    def test_extracts_top_level_live_usage_metadata(self):
        result = extract_usage_snapshot({
            "usageMetadata": {
                "promptTokenCount": 120,
                "responseTokenCount": 45,
                "totalTokenCount": 165,
                "cachedContentTokenCount": 20,
                "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 120}],
            }
        })
        self.assertEqual(result["promptTokenCount"], 120)
        self.assertEqual(result["cachedContentTokenCount"], 20)
        self.assertEqual(result["promptTokensDetails"][0]["modality"], "TEXT")

    def test_missing_metadata_returns_none(self):
        self.assertIsNone(extract_usage_snapshot({"serverContent": {}}))

    def test_cumulative_snapshot_delta(self):
        current = {"promptTokenCount": 150, "responseTokenCount": 30, "totalTokenCount": 180}
        previous = {"promptTokenCount": 100, "responseTokenCount": 10, "totalTokenCount": 110}
        delta = usage_snapshot_delta(current, previous)
        self.assertEqual(delta["promptTokenCount"], 50)
        self.assertEqual(delta["responseTokenCount"], 20)
        self.assertEqual(delta["totalTokenCount"], 70)

    def test_counter_reset_starts_new_baseline(self):
        current = {"totalTokenCount": 12}
        previous = {"totalTokenCount": 100}
        self.assertEqual(usage_snapshot_delta(current, previous)["totalTokenCount"], 12)

    def test_context_signature_ignores_age_but_tracks_evidence(self):
        first = {"signal_quality": "GOOD", "heart_rate": 72.0, "evidence_age_seconds": 0.1}
        older = {"signal_quality": "GOOD", "heart_rate": 72.0, "evidence_age_seconds": 1.2}
        changed = {"signal_quality": "GOOD", "heart_rate": 75.0, "evidence_age_seconds": 1.3}
        self.assertEqual(context_dispatch_signature(first), context_dispatch_signature(older))
        self.assertNotEqual(context_dispatch_signature(first), context_dispatch_signature(changed))
        self.assertFalse(should_send_context(older, context_dispatch_signature(first)))
        self.assertTrue(should_send_context(changed, context_dispatch_signature(first)))

    def test_successful_context_send_commits_snapshot_and_byte_counters(self):
        async def scenario():
            telemetry = {"context_messages_sent": 1, "context_payload_bytes": 200}
            async def send(_ws, _payload):
                return None
            metadata = {
                "answer_time_evidence_snapshot": {"signal_quality": "GOOD"},
                "context_dispatch_committed": True,
                "context_dispatch_reason": "speech_start",
            }
            await send_context_and_record(
                send, object(), {"x": 1}, telemetry,
                payload_bytes=123, dispatch_metadata=metadata,
            )
            self.assertEqual(telemetry["context_messages_sent"], 2)
            self.assertEqual(telemetry["context_payload_bytes"], 323)
            self.assertEqual(telemetry["answer_time_evidence_snapshot"]["signal_quality"], "GOOD")
            self.assertTrue(telemetry["context_dispatch_committed"])
            self.assertEqual(telemetry["context_dispatch_reasons"], ["speech_start"])
            self.assertTrue(telemetry["context_speech_start_sent"])
            self.assertNotIn("context_speech_end_sent", telemetry)
        asyncio.run(scenario())

    def test_failed_context_send_does_not_commit_sent_metadata(self):
        async def scenario():
            telemetry = {
                "context_messages_sent": 1,
                "context_payload_bytes": 200,
                "answer_time_evidence_snapshot": {"signal_quality": "WEAK_SIGNAL"},
            }
            async def send(_ws, _payload):
                raise ConnectionError("simulated disconnect")
            with self.assertRaises(ConnectionError):
                await send_context_and_record(
                    send, object(), {"x": 1}, telemetry,
                    payload_bytes=123,
                    dispatch_metadata={
                        "answer_time_evidence_snapshot": {"signal_quality": "GOOD"},
                        "context_dispatch_reason": "speech_end",
                    },
                )
            self.assertEqual(telemetry["context_messages_sent"], 1)
            self.assertEqual(telemetry["context_payload_bytes"], 200)
            self.assertNotIn("context_dispatch_reasons", telemetry)
            self.assertNotIn("context_speech_end_sent", telemetry)
            self.assertEqual(
                telemetry["answer_time_evidence_snapshot"]["signal_quality"],
                "WEAK_SIGNAL",
            )
        asyncio.run(scenario())


if __name__ == "__main__":
    unittest.main()
