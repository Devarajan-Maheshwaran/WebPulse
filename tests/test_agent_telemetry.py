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

    def test_two_dispatches_accumulate_per_turn_audit_records(self):
        async def scenario():
            telemetry = {"context_messages_sent": 0, "context_payload_bytes": 0}
            async def send(_ws, _payload):
                return None
            base_metadata = {
                "context_dispatch_committed": True,
                "evidence_source": "camera_live",
                "selected_skill": "context_aware_conversation",
            }
            for reason, quality, hr in (
                ("speech_start", "GOOD", 72.0),
                ("speech_end", "GOOD", 75.0),
            ):
                metadata = dict(base_metadata)
                metadata["context_dispatch_reason"] = reason
                metadata["answer_time_evidence_snapshot"] = {
                    "signal_quality": quality,
                    "heart_rate_bpm": hr,
                }
                await send_context_and_record(
                    send, object(), {"reason": reason}, telemetry,
                    payload_bytes=100, dispatch_metadata=metadata,
                )
            dispatches = telemetry["context_dispatches"]
            self.assertEqual([d["reason"] for d in dispatches],
                             ["speech_start", "speech_end"])
            self.assertEqual([d["answer_time_evidence_snapshot"]["heart_rate_bpm"]
                              for d in dispatches], [72.0, 75.0])
            self.assertEqual([d["context_payload_bytes"] for d in dispatches], [100, 100])
            self.assertTrue(all(
                isinstance(d["dispatched_at_unix"], float) for d in dispatches
            ))
            # Flat answer-time keys keep last-write-wins semantics by contract.
            self.assertEqual(
                telemetry["answer_time_evidence_snapshot"]["heart_rate_bpm"], 75.0
            )
            self.assertEqual(telemetry["context_messages_sent"], 2)
        asyncio.run(scenario())

    def test_failed_context_send_appends_no_dispatch_record(self):
        async def scenario():
            telemetry = {"context_messages_sent": 0, "context_payload_bytes": 0}
            async def send(_ws, _payload):
                raise ConnectionError("simulated disconnect")
            with self.assertRaises(ConnectionError):
                await send_context_and_record(
                    send, object(), {"x": 1}, telemetry,
                    payload_bytes=100,
                    dispatch_metadata={
                        "context_dispatch_reason": "speech_start",
                        "answer_time_evidence_snapshot": {"signal_quality": "GOOD"},
                    },
                )
            self.assertNotIn("context_dispatches", telemetry)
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
