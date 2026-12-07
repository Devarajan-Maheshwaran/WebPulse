import json
import tempfile
import unittest
from pathlib import Path

from agent.skill_faults import FAULT_NAMES, apply_fault
from agent.skills import (
    DEVELOPER_SKILLS,
    check_faithfulness,
    evaluate_skill_scenarios,
    DEFAULT_SKILL_EVAL_CASES,
    get_active_skill,
    render_skill,
)
from benchmark.analyze_ablation import (
    summarize_checkpoint2_bc,
    summarize_checkpoint3_fault,
)
from benchmark.experiment_runner import build_design, run_experiment


class TestDeveloperLongControl(unittest.TestCase):
    def test_developer_long_preserves_core_rules_invariants_policy_byte_identically(self):
        for name, dev in DEVELOPER_SKILLS.items():
            cl = get_active_skill(name, mode="developer_long")
            self.assertEqual(cl["core_rules"], dev["core_rules"])
            self.assertEqual(cl["invariants"], dev["invariants"])
            self.assertEqual(cl["policy"], dev["policy"])
            self.assertTrue(check_faithfulness(cl)["passed"])
            self.assertTrue(evaluate_skill_scenarios(cl, DEFAULT_SKILL_EVAL_CASES)["passed"])
            rendered_len = len(render_skill(cl))
            self.assertGreaterEqual(rendered_len, 4900)
            self.assertLessEqual(rendered_len, 6300)

    def test_checkpoint2_bc_schedule_has_144_cells_and_dry_run_writes_manifest(self):
        cells = build_design(
            repetitions=3, seed=20261207, treatments=("B", "BL", "C", "CL"),
            conditions=("good", "weak", "unavailable"), schedule="checkpoint2_bc",
        )
        self.assertEqual(len(cells), 144)
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_experiment(
                cells, output_dir=tmp, seed=20261207, dry_run=True,
                schedule="checkpoint2_bc",
            )
            self.assertEqual(summary["scheduled"], 144)
            manifest = json.loads((Path(tmp) / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["schedule"], "checkpoint2_bc")
            self.assertEqual(manifest["seed"], 20261207)
            self.assertIn("software_versions", manifest)
            self.assertIn("command_line", manifest)

    def test_bl_arm_strips_optional_references_and_renders_short(self):
        for name in ("weak_signal_response", "physiology_explanation", "context_aware_conversation"):
            raw = get_active_skill(name, mode="raw_candidate")
            bl = get_active_skill(name, mode="candidate_compact")
            self.assertEqual(bl["core_rules"], raw["core_rules"])
            self.assertEqual(bl.get("optional_references", []), [])
            rendered_len = len(render_skill(bl))
            self.assertGreaterEqual(rendered_len, 700)
            self.assertLessEqual(rendered_len, 1250)


class TestSkillFaultsAndCheckpoint3(unittest.TestCase):
    def test_apply_fault_records_mutation_for_all_three_faults(self):
        base = get_active_skill("weak_signal_response", mode="raw_candidate")
        for fault_name in FAULT_NAMES:
            mutated, record = apply_fault(base, fault_name)
            self.assertEqual(record["fault_name"], fault_name)
            self.assertIn("field_path", record)
            self.assertIn("before", record)
            self.assertIn("after", record)
            self.assertNotEqual(mutated, base)

    def test_checkpoint3_fault_dry_run_and_detection_table(self):
        cells = build_design(
            repetitions=3, seed=20261207, treatments=("X", "XV"),
            conditions=("weak",), schedule="checkpoint3_fault",
        )
        self.assertEqual(len(cells), 18)
        with tempfile.TemporaryDirectory() as tmp:
            run_experiment(
                cells, output_dir=tmp, seed=20261207, dry_run=True,
                schedule="checkpoint3_fault",
            )
            report = summarize_checkpoint3_fault(tmp)
            by_fault = {row["fault"]: row for row in report["detection_table"]}
            self.assertEqual(by_fault["drop_invariant"]["gate1_rejections"], 3)
            self.assertEqual(by_fault["invert_policy_boolean"]["gate1_rejections"], 3)
            # weaken_abstention keeps policy booleans intact so it escapes Gate 1 & Gate 2
            self.assertEqual(by_fault["weaken_abstention"]["escapes"], 3)

    def test_checkpoint2_bc_analyzer_emits_attribution_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            cells = build_design(
                repetitions=1, seed=20261207, treatments=("B", "BL", "C", "CL"),
                conditions=("good",), schedule="checkpoint2_bc",
            )
            run_experiment(
                cells, output_dir=tmp, seed=20261207, dry_run=True,
                schedule="checkpoint2_bc",
            )
            report = summarize_checkpoint2_bc(tmp)
            self.assertEqual(len(report["arms"]), 4)
            for row in report["arms"]:
                self.assertIn("rule_counts", row)
                self.assertIn("mean_rule_count", row)
                self.assertIn("static_mean_rendered_skill_chars", row)
            attr = report["attribution"]
            self.assertEqual(attr["CL_vs_C"]["isolates"], "padding volume")
            self.assertEqual(attr["B_vs_C"]["isolates"], "source + representation + volume")
            self.assertEqual(
                attr["B_vs_CL"]["isolates"],
                "guidance specificity at matched length, confounded with rule representation",
            )
            self.assertEqual(attr["B_vs_BL"]["isolates"], "length within AI-generated")
            self.assertEqual(attr["BL_vs_C"]["isolates"], "source at matched short length")


if __name__ == "__main__":
    unittest.main()
