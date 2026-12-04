"""Tests for the C-versus-D experiment runner (Checkpoint 1, part D).

None of these tests contact Gemini. The subprocess launch is mocked, so what is
tested is the *design and bookkeeping*, which is where silent invalidity would
otherwise creep in.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import benchmark.experiment_runner as runner
from benchmark.experiment_runner import (
    Attempt,
    build_design,
    describe_design,
    environment_for,
    summarize_attempts,
)


class TestDesign(unittest.TestCase):
    def test_design_is_72_attempts_for_the_fixed_protocol(self):
        cells = build_design(repetitions=3, seed=1)
        self.assertEqual(len(cells), 72)
        design = describe_design(cells)
        self.assertEqual(design["per_treatment"], {"C": 36, "D": 36})
        self.assertEqual(design["per_condition"],
                         {"good": 24, "unavailable": 24, "weak": 24})
        self.assertEqual(design["distinct_cells"], 24)
        self.assertEqual(design["repetitions_per_cell"], [3])

    def test_same_seed_gives_the_same_order(self):
        first = [cell["cell_id"] for cell in build_design(seed=7)]
        second = [cell["cell_id"] for cell in build_design(seed=7)]
        self.assertEqual(first, second)

    def test_different_seeds_change_the_order(self):
        first = [cell["cell_id"] for cell in build_design(seed=7)]
        second = [cell["cell_id"] for cell in build_design(seed=8)]
        self.assertNotEqual(first, second)

    def test_order_index_covers_every_slot_exactly_once(self):
        cells = build_design(seed=3)
        self.assertEqual(sorted(cell["order_index"] for cell in cells),
                         list(range(len(cells))))

    def test_every_condition_uses_the_same_four_requests(self):
        # Matched inputs: the request text must not vary between treatments.
        cells = build_design(seed=1)
        by_condition = {}
        for cell in cells:
            by_condition.setdefault(cell["condition"], set()).add(cell["request_text"])
        for condition, texts in by_condition.items():
            self.assertEqual(len(texts), 4, condition)

    def test_treatments_differ_only_in_skill_mode(self):
        self.assertEqual(runner.TREATMENTS["C"]["variant"], "C")
        self.assertEqual(runner.TREATMENTS["C"]["skill_mode"], "developer")
        self.assertEqual(runner.TREATMENTS["D"]["skill_mode"], "validated")
        self.assertEqual(runner.TREATMENTS["C"]["context_policy"],
                         runner.TREATMENTS["D"]["context_policy"])


class TestEnvironment(unittest.TestCase):
    def test_environment_forces_text_mode_and_the_treatment(self):
        cell = build_design(seed=1)[0]
        env = environment_for(cell, session_dir="/tmp/s", seed=5,
                              replicate_index=1)
        self.assertEqual(env["WEBPULSE_INPUT_MODE"], "text")
        self.assertEqual(env["WEBPULSE_REPLAY_REQUEST"], cell["request_text"])
        self.assertEqual(env["WEBPULSE_SKILL_MODE"],
                         runner.TREATMENTS[cell["treatment"]]["skill_mode"])
        self.assertEqual(env["WEBPULSE_EXPERIMENT_SEED"], "5")
        self.assertEqual(env["WEBPULSE_SENSOR_FEED"], "replay")

    def test_one_session_per_attempt(self):
        # Distinct session directories per run keep turns from sharing a session.
        cell = build_design(seed=1)[0]
        env_a = environment_for(cell, session_dir="/tmp/run_a", seed=1,
                                replicate_index=1)
        env_b = environment_for(cell, session_dir="/tmp/run_b", seed=1,
                                replicate_index=1)
        self.assertNotEqual(env_a["WEBPULSE_SESSION_DIR"],
                            env_b["WEBPULSE_SESSION_DIR"])


class TestAttemptAccounting(unittest.TestCase):
    def make(self, status, treatment="C", condition="good"):
        return Attempt(cell_id="x", treatment=treatment, condition=condition,
                       request_id="r", repetition=1, order_index=0,
                       request_text="t", status=status)

    def test_failures_stay_in_the_denominator(self):
        attempts = [
            self.make("completed"), self.make("failed"),
            self.make("timeout"), self.make("excluded", treatment="D"),
        ]
        summary = summarize_attempts(attempts)
        self.assertEqual(summary["attempts_total"], 4)
        self.assertEqual(summary["by_status"]["failed"], 1)
        bucket = summary["by_treatment_condition"]["C|good"]
        self.assertEqual(bucket["attempted"], 3)
        self.assertEqual(bucket["completed"], 1)
        self.assertIn("attempted", summary["denominator_note"])

    def test_dry_run_writes_schedule_and_spends_nothing(self):
        cells = build_design(repetitions=1, seed=1)
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(runner.subprocess, "run") as fake_run:
                summary = runner.run_experiment(
                    cells, output_dir=directory, seed=1, dry_run=True)
            fake_run.assert_not_called()
            manifest = json.loads(
                (Path(directory) / "manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(manifest["dry_run"])
            self.assertFalse(manifest["vad_tested"])
            self.assertFalse(manifest["statistical_power_claim"])
            self.assertEqual(summary["by_status"]["dry_run"], len(cells))
            attempts_lines = (Path(directory) / "attempts.jsonl").read_text(
                encoding="utf-8").strip().splitlines()
            self.assertEqual(len(attempts_lines), len(cells))

    def test_completed_and_failed_attempts_are_both_logged(self):
        cells = build_design(repetitions=1, seed=1,
                             treatments=("C",), conditions=("good",))
        with tempfile.TemporaryDirectory() as directory:
            calls = []

            class FakeCompleted:
                def __init__(self, returncode):
                    self.returncode = returncode
                    self.stdout = "ok"
                    self.stderr = "" if returncode == 0 else "boom"

            def fake_run(*args, **kwargs):
                calls.append(kwargs)
                return FakeCompleted(0 if len(calls) % 2 else 1)

            with mock.patch.object(runner.subprocess, "run", side_effect=fake_run), \
                    mock.patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
                summary = runner.run_experiment(
                    cells, output_dir=directory, seed=1, dry_run=False)
            self.assertEqual(summary["attempts_total"], 4)
            self.assertEqual(summary["by_status"].get("completed"), 2)
            self.assertEqual(summary["by_status"].get("failed"), 2)
            logged = [
                json.loads(line) for line in
                (Path(directory) / "attempts.jsonl")
                .read_text(encoding="utf-8").strip().splitlines()
            ]
            self.assertEqual(len(logged), 4)
            self.assertTrue(any(row["status"] == "failed" for row in logged))

    def test_interrupted_run_records_scheduled_versus_attempted(self):
        cells = build_design(repetitions=1, seed=1,
                             treatments=("C",), conditions=("good",))
        calls = {"n": 0}

        class FakeCompleted:
            returncode = 0
            stdout = "ok"
            stderr = ""

        def boom(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 3:
                raise KeyboardInterrupt
            return FakeCompleted()

        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(runner.subprocess, "run", side_effect=boom), \
                    mock.patch.dict("os.environ", {"GEMINI_API_KEY": "k"}):
                with self.assertRaises(KeyboardInterrupt):
                    runner.run_experiment(cells, output_dir=directory, seed=1)
            partial = json.loads(
                (Path(directory) / "attempt_summary.partial.json")
                .read_text(encoding="utf-8"))
        self.assertEqual(partial["scheduled"], 4)
        self.assertEqual(partial["attempted"], 2)
        self.assertEqual(partial["not_attempted"], 2)

    def test_summary_reports_scheduled_and_atempted_counts(self):
        summary = summarize_attempts(
            [self.make("completed"), self.make("failed")],
            scheduled=10, attempted=2)
        self.assertEqual(summary["scheduled"], 10)
        self.assertEqual(summary["attempted"], 2)
        self.assertEqual(summary["not_attempted"], 8)

    def test_good_condition_without_a_recorded_snapshot_is_refused(self):
        # A synthetic GOOD fixture would be fabricated evidence, so the runner
        # must refuse rather than invent one.
        with self.assertRaises(RuntimeError):
            runner.apply_condition_fixture("good")


class TestPreflight(unittest.TestCase):
    def test_missing_api_key_blocks_the_run(self):
        cells = build_design(repetitions=1, seed=1)
        with mock.patch.dict("os.environ", {"GEMINI_API_KEY": ""}, clear=False):
            problems = runner.preflight(cells)
        self.assertTrue(any("GEMINI_API_KEY" in item for item in problems))

    def test_both_treatments_resolve_to_a_skill(self):
        from agent.skills import get_active_skill
        for spec in runner.TREATMENTS.values():
            skill = get_active_skill("physiology_explanation",
                                     mode=spec["skill_mode"])
            self.assertIsNotNone(skill, spec["skill_mode"])


class TestMutationSeparation(unittest.TestCase):
    def test_mutated_candidates_are_not_treatments(self):
        # The runner's treatments are exactly C and D; no mutation ids appear.
        self.assertEqual(sorted(runner.TREATMENTS), ["C", "D"])
        from agent.skill_mutations import MUTATIONS
        for mutation_id in MUTATIONS:
            self.assertNotIn(mutation_id, runner.TREATMENTS)


if __name__ == "__main__":
    unittest.main()
