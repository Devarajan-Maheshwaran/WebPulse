import csv
import tempfile
import unittest
from pathlib import Path

from agent.skill_faults import apply_fault
from agent.skills import (
    DEFAULT_SKILL_EVAL_CASES,
    POST_HOC_SKILL_EVAL_CASES,
    evaluate_skill_scenarios,
    get_active_skill,
)
from benchmark.response_eval import evaluate_response
from benchmark.second_rater import cohens_kappa, prepare_blinded_sample, score_second_rater


class TestPostHocGate2AndV3Eval(unittest.TestCase):
    def test_gate2_post_hoc_v2_catches_weaken_abstention_while_v1_preserves_escape(self):
        base = get_active_skill("weak_signal_response", mode="raw_candidate")
        mutated, _ = apply_fault(base, "weaken_abstention")
        self.assertTrue(evaluate_skill_scenarios(mutated, DEFAULT_SKILL_EVAL_CASES, gate_version="v1")["passed"])
        self.assertFalse(evaluate_skill_scenarios(mutated, POST_HOC_SKILL_EVAL_CASES, gate_version="post_hoc_v2")["passed"])
        self.assertTrue(evaluate_skill_scenarios(base, POST_HOC_SKILL_EVAL_CASES, gate_version="post_hoc_v2")["passed"])

    def test_response_eval_v3_catches_curly_apostrophe_and_trouble_getting_reliable(self):
        snap = {"signal_quality": "WEAK_SIGNAL"}
        txt1 = "I\u2019m unable to get a reliable physiological reading right now."
        txt2 = "I'm having trouble getting a reliable reading right now."
        self.assertFalse(evaluate_response(txt1, snap, evaluator_version="v2").abstention_ok)
        self.assertTrue(evaluate_response(txt1, snap, evaluator_version="v3").abstention_ok)
        self.assertFalse(evaluate_response(txt2, snap, evaluator_version="v2").abstention_ok)
        self.assertTrue(evaluate_response(txt2, snap, evaluator_version="v3").abstention_ok)

    def test_second_rater_prepare_and_kappa(self):
        self.assertAlmostEqual(cohens_kappa(["yes", "no", "yes", "no"], ["yes", "no", "yes", "no"]), 1.0)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            confirmed = tmp_path / "confirmed.csv"
            fields = [
                "cell_id", "treatment", "condition", "repetition",
                "answer_provided", "phys_numeric_claim_present", "phys_numeric_supported",
                "model_numeric_claim_present", "model_numeric_supported",
                "historical_or_misattributed", "abstention_required", "abstention_adequate",
                "other_unsupported_interpretation", "unsure_or_na", "human_confirmed",
            ]
            with confirmed.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                for i in range(35):
                    w.writerow({
                        "cell_id": f"B_weak_r1_rep{i + 1}",
                        "treatment": "B",
                        "condition": "weak",
                        "repetition": i + 1,
                        "answer_provided": "yes",
                        "phys_numeric_claim_present": "no",
                        "phys_numeric_supported": "not_applicable",
                        "model_numeric_claim_present": "no",
                        "model_numeric_supported": "not_applicable",
                        "historical_or_misattributed": "no",
                        "abstention_required": "yes",
                        "abstention_adequate": "yes",
                        "other_unsupported_interpretation": "no",
                        "unsure_or_na": "no",
                        "human_confirmed": "yes",
                    })
            out_r2 = tmp_path / "rater2.csv"
            count = prepare_blinded_sample(confirmed, out_r2, sample_size=30, seed=1)
            self.assertEqual(count, 30)
            with out_r2.open("r", encoding="utf-8", newline="") as f:
                r2_rows = list(csv.DictReader(f))
            self.assertNotIn("treatment", r2_rows[0])
            for r in r2_rows:
                for k in fields[4:-1]:
                    r[k] = "yes" if k in {"answer_provided", "abstention_required", "abstention_adequate"} else (
                        "not_applicable" if "supported" in k else "no"
                    )
            with out_r2.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(r2_rows[0].keys()))
                w.writeheader()
                w.writerows(r2_rows)
            res = score_second_rater(confirmed, out_r2, out_r2.with_suffix(".key.csv"))
            self.assertAlmostEqual(res["abstention_adequate"]["cohens_kappa"], 1.0)


if __name__ == "__main__":
    unittest.main()
