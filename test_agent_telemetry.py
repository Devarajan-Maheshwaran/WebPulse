import unittest

from agent.telemetry import extract_usage_snapshot, usage_snapshot_delta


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


if __name__ == "__main__":
    unittest.main()
