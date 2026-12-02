import unittest

from fusion.emotion import EmotionFuser, StressStateSmoother


class TestFusionUnavailableState(unittest.TestCase):
    def test_arousal_quadrant_does_not_require_stress_classifier(self):
        result = EmotionFuser().fuse(arousal_score=0.85, valence_score=0.6)
        self.assertEqual(result["label"], "aroused-positive")
        self.assertEqual(result["stress_label"], "UNAVAILABLE")

    def test_unavailable_smoother_does_not_fabricate_normal(self):
        smoother = StressStateSmoother()
        state, arousal = smoother.update("UNAVAILABLE", None)
        self.assertEqual(state, "UNAVAILABLE")
        self.assertIsNone(arousal)

    def test_explicit_unavailable_fusion_has_no_arousal_claim(self):
        result = EmotionFuser().fuse(
            arousal_score=None,
            valence_score=0.0,
            stress_label="UNAVAILABLE",
        )
        self.assertEqual(result["label"], "physiology-unavailable")
        self.assertIsNone(result["arousal"])


if __name__ == "__main__":
    unittest.main()
