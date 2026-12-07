"""Tests for the C-versus-D experiment runner (Checkpoint 1, part D).

None of these tests contact Gemini. The subprocess launch is mocked, so what is
tested is the *design and bookkeeping*, which is where silent invalidity would
otherwise creep in.
"""

import json
import tempfile
import threading
import time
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


GOOD_SEED = {
    "heart_rate": 69.95, "hrv": 159.59, "arousal": 0.4,
    "stress_state": "NORMAL", "face_detected": True,
    "quality_status": "GOOD", "quality_reason": "replayed",
    "roi_count": 3, "roi_names": ["a", "b", "c"],
    "backend_used": "sensor_replay",
    "evidence_source": "recorded_sensor_replay",
    "evidence_fixture_id": "recorded_good_x_2",
    "timestamp_unix": 1_870_000_000.0, "timestamp": "x",
    "replay_source_backend": "efficientphys_onnx",
}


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
                    mock.patch.object(runner, "apply_condition_fixture"), \
                    mock.patch(
                        "benchmark.sensor_state_replay.load_recorded_good_state",
                        return_value=GOOD_SEED), \
                    mock.patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
                summary = runner.run_experiment(
                    cells, output_dir=directory, seed=1, dry_run=False,
                    good_session_file="s.json", good_record_index=2)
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
                    mock.patch.object(runner, "apply_condition_fixture"), \
                    mock.patch(
                        "benchmark.sensor_state_replay.load_recorded_good_state",
                        return_value=GOOD_SEED), \
                    mock.patch.dict("os.environ", {"GEMINI_API_KEY": "k"}):
                with self.assertRaises(KeyboardInterrupt):
                    runner.run_experiment(
                        cells, output_dir=directory, seed=1,
                        good_session_file="s.json", good_record_index=2)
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


class TestGoodConditionPublishing(unittest.TestCase):
    """Regression: the GOOD snapshot was accepted but never published."""

    def test_good_without_a_seed_is_an_explicit_error(self):
        with self.assertRaises(RuntimeError):
            runner.apply_condition_fixture("good")

    def test_good_with_a_seed_publishes_the_recorded_values(self):
        published = {}

        def fake_publish(state, **kwargs):
            published.update(state)

        seed = {
            "heart_rate": 69.95, "hrv": 159.59, "arousal": 0.4,
            "stress_state": "NORMAL", "face_detected": True,
            "quality_status": "GOOD", "quality_reason": "replayed",
            "roi_count": 3, "roi_names": ["forehead", "left_cheek", "right_cheek"],
            "backend_used": "sensor_replay",
            "evidence_source": "recorded_sensor_replay",
            "evidence_fixture_id": "recorded_good_x_2",
            "timestamp_unix": 1_870_000_000.0, "timestamp": "x",
            "replay_source_backend": "efficientphys_onnx",
        }
        with mock.patch(
            "benchmark.sensor_state_replay.publish_state", side_effect=fake_publish
        ):
            runner.apply_condition_fixture("good", good_state=seed)
        self.assertAlmostEqual(published["heart_rate"], 69.95)
        self.assertAlmostEqual(published["hrv"], 159.59)
        self.assertEqual(published["quality_status"], "GOOD")
        self.assertEqual(published["evidence_source"], "recorded_sensor_replay")

    def test_a_good_design_without_a_seed_is_refused_before_any_run(self):
        cells = build_design(repetitions=1, seed=1,
                             treatments=("C",), conditions=("good",))
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(runner.subprocess, "run") as fake_run, \
                    mock.patch.dict("os.environ", {"GEMINI_API_KEY": "k"}):
                with self.assertRaises(SystemExit):
                    runner.run_experiment(cells, output_dir=directory, seed=1)
            fake_run.assert_not_called()

    def test_the_manifest_records_the_good_seed(self):
        import json as _json
        from unittest import mock as _mock

        cells = build_design(repetitions=1, seed=1,
                             treatments=("C",), conditions=("good",))
        seed = {
            "heart_rate": 69.95, "hrv": 159.59, "arousal": 0.4,
            "stress_state": "NORMAL", "face_detected": True,
            "quality_status": "GOOD", "quality_reason": "replayed",
            "roi_count": 3, "roi_names": ["a", "b", "c"],
            "backend_used": "sensor_replay",
            "evidence_source": "recorded_sensor_replay",
            "evidence_fixture_id": "recorded_good_x_2",
            "timestamp_unix": 1_870_000_000.0, "timestamp": "x",
            "replay_source_backend": "efficientphys_onnx",
        }
        with tempfile.TemporaryDirectory() as directory:
            with _mock.patch.object(runner, "apply_condition_fixture"), \
                    _mock.patch.object(
                        runner, "run_attempt",
                        side_effect=lambda cell, **kw: Attempt(
                            cell_id=cell["cell_id"], treatment=cell["treatment"],
                            condition=cell["condition"],
                            request_id=cell["request_id"],
                            repetition=cell["repetition"],
                            order_index=cell["order_index"],
                            request_text=cell["request_text"],
                            status="completed")), \
                    _mock.patch(
                        "benchmark.sensor_state_replay.load_recorded_good_state",
                        return_value=seed), \
                    _mock.patch.dict("os.environ", {"GEMINI_API_KEY": "k"}):
                runner.run_experiment(
                    cells, output_dir=directory, seed=1,
                    good_session_file="s.json", good_record_index=2)
            manifest = _json.loads(
                (Path(directory) / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["good_seed"]["record_index"], 2)
        self.assertAlmostEqual(manifest["good_seed"]["heart_rate"], 69.95)


class TestGoodSeedPlausibility(unittest.TestCase):
    """Option A: run with an odd seed, but label it in the artifact itself."""

    def test_an_implausible_rmssd_is_flagged_not_blocked(self):
        notes = runner.plausibility_notes({"heart_rate": 69.95, "hrv": 159.59})
        self.assertTrue(any("rmssd_over_mean_ibi" in f for f in notes["flags"]))
        self.assertAlmostEqual(notes["rmssd_over_mean_ibi"], 0.186, places=3)
        self.assertIn("not clinical", notes["screen"])

    def test_a_plausible_seed_is_not_flagged(self):
        notes = runner.plausibility_notes({"heart_rate": 68.0, "hrv": 32.0})
        self.assertEqual(notes["flags"], [])

    def test_an_implausible_heart_rate_is_flagged(self):
        notes = runner.plausibility_notes({"heart_rate": 200.0, "hrv": 30.0})
        self.assertTrue(any("heart_rate_outside" in f for f in notes["flags"]))

    def test_non_numeric_values_do_not_raise(self):
        notes = runner.plausibility_notes({"heart_rate": None, "hrv": "x"})
        self.assertIn("seed_values_not_numeric", notes["flags"])

    def test_the_manifest_carries_the_plausibility_notes(self):
        import json as _json
        from unittest import mock as _mock

        cells = build_design(repetitions=1, seed=1,
                             treatments=("C",), conditions=("good",))
        with tempfile.TemporaryDirectory() as directory:
            with _mock.patch.object(runner, "apply_condition_fixture"), \
                    _mock.patch.object(
                        runner, "run_attempt",
                        side_effect=lambda cell, **kw: Attempt(
                            cell_id=cell["cell_id"], treatment=cell["treatment"],
                            condition=cell["condition"],
                            request_id=cell["request_id"],
                            repetition=cell["repetition"],
                            order_index=cell["order_index"],
                            request_text=cell["request_text"],
                            status="completed")), \
                    _mock.patch(
                        "benchmark.sensor_state_replay.load_recorded_good_state",
                        return_value=GOOD_SEED), \
                    _mock.patch.dict("os.environ", {"GEMINI_API_KEY": "k"}):
                runner.run_experiment(
                    cells, output_dir=directory, seed=1,
                    good_session_file="s.json", good_record_index=2)
            manifest = _json.loads(
                (Path(directory) / "manifest.json").read_text(encoding="utf-8"))
        seed_block = manifest["good_seed"]
        self.assertIn("plausibility", seed_block)
        self.assertTrue(seed_block["known_limitations"])
        # The fixture-provenance confound must travel with the data, and it is
        # the recorded-replay tag, never the synthetic-fixture one.
        self.assertTrue(any("recorded_sensor_replay" in item
                            for item in seed_block["known_limitations"]))
        self.assertFalse(any("synthetic_condition_fixture" in item
                             for item in seed_block["known_limitations"]))


class TestFixtureFailureAccounting(unittest.TestCase):
    """A fixture that cannot be published is an excluded attempt, not a gap."""

    def test_fixture_failures_reach_the_attempt_log_and_the_summary(self):
        cells = build_design(repetitions=1, seed=1,
                             treatments=("C",), conditions=("weak",))
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(
                    runner, "apply_condition_fixture",
                    side_effect=ConnectionRefusedError("broker down")), \
                    mock.patch.object(runner, "run_attempt") as no_attempt, \
                    mock.patch.dict("os.environ", {"GEMINI_API_KEY": "k"}):
                summary = runner.run_experiment(
                    cells, output_dir=directory, seed=1)
            logged = [json.loads(line) for line in
                      (Path(directory) / "attempts.jsonl").read_text(
                          encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(no_attempt.call_count, 0)
        self.assertEqual(len(logged), len(cells))
        self.assertTrue(all(row["status"] == "excluded" for row in logged))
        self.assertTrue(all(row["exclusion_reason"] == "fixture_publish_failed"
                            for row in logged))
        self.assertEqual(summary["scheduled"], len(cells))
        self.assertEqual(summary["attempted"], len(cells))
        self.assertEqual(summary["by_status"], {"excluded": len(cells)})

    def test_each_exclusion_is_logged_once_and_kept_by_the_analyzer(self):
        from benchmark import analyse_run

        cells = build_design(repetitions=1, seed=1,
                             treatments=("C",), conditions=("weak",))
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(
                    runner, "apply_condition_fixture",
                    side_effect=ConnectionRefusedError("broker down")), \
                    mock.patch.object(runner, "run_attempt") as no_attempt, \
                    mock.patch.dict("os.environ", {"GEMINI_API_KEY": "k"}):
                runner.run_experiment(cells, output_dir=directory, seed=1)
            lines = [line for line in
                     (Path(directory) / "attempts.jsonl").read_text(
                         encoding="utf-8").splitlines() if line.strip()]
            report = analyse_run.analyse(directory)
        self.assertEqual(no_attempt.call_count, 0)
        ids = [json.loads(line)["cell_id"] for line in lines]
        self.assertEqual(len(ids), len(cells))
        self.assertEqual(sorted(ids), sorted({c["cell_id"] for c in cells}))
        self.assertEqual(len(ids), len(set(ids)))
        # The analyzer keeps every excluded cell in the denominator.
        self.assertEqual(report["attempts"]["scheduled"], len(cells))
        self.assertEqual(report["attempts"]["no_turn_logged"], len(cells))
        self.assertFalse(report["attempts"].get("turn_logged", 0))
        self.assertEqual(sum(row["attempted"] for row in report["table"]),
                         len(cells))
        self.assertEqual(sum(row["turns_logged"] for row in report["table"]), 0)


class TestGoodProvenanceDisclosure(unittest.TestCase):
    """The manifest must describe the tag the GOOD fixture really publishes.

    This walks the actual path: make_condition_fixture -> build_evidence_context
    -> the manifest note. The label itself is not changed here.
    """

    def _context(self):
        from agent.evidence_context import build_evidence_context
        from benchmark.sensor_state_replay import make_condition_fixture

        state = make_condition_fixture(
            "good", now_unix=1_870_000_001.0, recorded_good_state=GOOD_SEED)
        return build_evidence_context(state, now_unix=1_870_000_001.5)

    def _manifest(self):
        cells = build_design(repetitions=1, seed=1,
                             treatments=("C",), conditions=("good",))
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(runner, "apply_condition_fixture"), \
                    mock.patch.object(
                        runner, "run_attempt",
                        side_effect=lambda cell, **kw: Attempt(
                            cell_id=cell["cell_id"], treatment=cell["treatment"],
                            condition=cell["condition"],
                            request_id=cell["request_id"],
                            repetition=cell["repetition"],
                            order_index=cell["order_index"],
                            request_text=cell["request_text"],
                            status="completed")), \
                    mock.patch(
                        "benchmark.sensor_state_replay.load_recorded_good_state",
                        return_value=GOOD_SEED), \
                    mock.patch.dict("os.environ", {"GEMINI_API_KEY": "k"}):
                runner.run_experiment(
                    cells, output_dir=directory, seed=1,
                    good_session_file="s.json", good_record_index=2)
            return json.loads(
                (Path(directory) / "manifest.json").read_text(encoding="utf-8"))

    def test_the_disclosed_tag_is_what_the_fixture_publishes(self):
        context = self._context()
        self.assertEqual(context["signal_quality"], "GOOD")
        self.assertEqual(context["evidence_source"], "recorded_sensor_replay")
        manifest = self._manifest()
        limitations = " ".join(manifest["good_seed"]["known_limitations"])
        self.assertIn(f"evidence_source={context['evidence_source']}", limitations)
        self.assertEqual(manifest["good_seed"]["evidence_source_after_replay"],
                         context["evidence_source"])

    def test_good_is_not_described_as_a_synthetic_fixture(self):
        limitations = " ".join(
            self._manifest()["good_seed"]["known_limitations"])
        self.assertNotIn("synthetic_condition_fixture", limitations)

    def test_the_replay_label_limitation_is_retained(self):
        limitations = " ".join(
            self._manifest()["good_seed"]["known_limitations"]).lower()
        self.assertIn("historical", limitations)
        self.assertIn("may decline to quote", limitations)


class TestRmssdDisclosure(unittest.TestCase):
    """The manifest must describe RMSSD as what rppg/hrv.py actually computes.

    RMSSD is the root mean square of successive differences of consecutive
    beat-to-beat intervals. The pipeline uses that definition; the disclosure
    may describe measurement limits, but must not call the formula
    non-standard and must not attribute it to the training script.
    """

    def _manifest_limitations(self):
        cells = build_design(repetitions=1, seed=1,
                             treatments=("C",), conditions=("good",))
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(runner, "apply_condition_fixture"), \
                    mock.patch.object(
                        runner, "run_attempt",
                        side_effect=lambda cell, **kw: Attempt(
                            cell_id=cell["cell_id"], treatment=cell["treatment"],
                            condition=cell["condition"],
                            request_id=cell["request_id"],
                            repetition=cell["repetition"],
                            order_index=cell["order_index"],
                            request_text=cell["request_text"],
                            status="completed")), \
                    mock.patch(
                        "benchmark.sensor_state_replay.load_recorded_good_state",
                        return_value=GOOD_SEED), \
                    mock.patch.dict("os.environ", {"GEMINI_API_KEY": "k"}):
                runner.run_experiment(
                    cells, output_dir=directory, seed=1,
                    good_session_file="s.json", good_record_index=2)
            manifest = json.loads(
                (Path(directory) / "manifest.json").read_text(encoding="utf-8"))
        return " ".join(manifest["good_seed"]["known_limitations"]).lower()

    def test_the_formula_is_not_described_as_non_standard(self):
        limitations = self._manifest_limitations()
        self.assertNotIn("non-standard", limitations)
        self.assertNotIn("nonstandard", limitations)
        self.assertNotIn("not the standard", limitations)

    def test_the_disclosure_names_the_standard_definition_and_its_source(self):
        limitations = self._manifest_limitations()
        self.assertIn("root mean square of successive differences", limitations)
        self.assertIn("rppg/hrv.py", limitations)
        self.assertIn("standard rmssd definition", limitations)

    def test_measurement_limits_are_still_disclosed(self):
        limitations = self._manifest_limitations()
        self.assertIn("peak detection", limitations)
        self.assertIn("350-1500 ms", limitations)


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


class TestFixtureRepublisher(unittest.TestCase):
    """Regression: the GOOD fixture aged out before the agent read it.

    On the real runner path the fixture was published before the child process
    started; Python import plus the websocket handshake took ~9 s, so the
    answer-time snapshot was stale and every GOOD turn was dispatched as
    UNAVAILABLE evidence.
    """

    def test_it_republishes_while_the_attempt_runs(self):
        with mock.patch.object(runner, "apply_condition_fixture") as publish:
            with runner.FixtureRepublisher(
                    "good", port=1, interval=0.02) as publisher:
                time.sleep(0.1)
        self.assertGreaterEqual(publish.call_count, 2)
        self.assertGreaterEqual(publisher.publish_count, 2)
        self.assertIsNone(publisher.error)
        self.assertFalse(publisher._thread.is_alive())

    def test_a_publish_error_is_recorded_and_stops_the_loop(self):
        with mock.patch.object(
                runner, "apply_condition_fixture",
                side_effect=RuntimeError("broker down")):
            with runner.FixtureRepublisher("good", interval=0.01) as publisher:
                time.sleep(0.05)
        self.assertIn("broker down", publisher.error)
        self.assertFalse(publisher._thread.is_alive())

    def test_the_republisher_runs_while_the_child_process_is_running(self):
        cells = build_design(repetitions=1, seed=1,
                             treatments=("C",), conditions=("good",))
        observed = []

        class FakeCompleted:
            returncode = 0
            stdout = "ok"
            stderr = ""

        def fake_run(*args, **kwargs):
            observed.append(any(
                thread.name == "fixture_republisher"
                for thread in threading.enumerate()))
            return FakeCompleted()

        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(runner.subprocess, "run", side_effect=fake_run), \
                mock.patch.object(runner, "apply_condition_fixture"), \
                mock.patch(
                    "benchmark.sensor_state_replay.load_recorded_good_state",
                    return_value=GOOD_SEED), \
                mock.patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
            summary = runner.run_experiment(
                cells, output_dir=directory, seed=1, dry_run=False,
                good_session_file="s.json", good_record_index=2)

        self.assertEqual(len(observed), 4)
        self.assertTrue(all(observed))
        self.assertEqual(summary["fixture_republish_failures"], [])

    def test_waiting_for_the_first_publish_times_out(self):
        with mock.patch.object(
                runner, "apply_condition_fixture",
                side_effect=lambda *a, **k: time.sleep(0.3)):
            with runner.FixtureRepublisher(
                    "good", first_publish_timeout=0.01) as publisher:
                ready = publisher.wait_for_first_publish()
        self.assertFalse(ready)
        self.assertIn("no first fixture publish", publisher.error)
        self.assertFalse(publisher._thread.is_alive())

    def test_a_dry_run_never_starts_a_republisher(self):
        cells = build_design(repetitions=1, seed=1,
                             treatments=("C",), conditions=("good",))
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(runner, "apply_condition_fixture") as publish:
            runner.run_experiment(cells, output_dir=directory, seed=1,
                                  dry_run=True)
        publish.assert_not_called()


class TestFixtureRepublishFailClosed(unittest.TestCase):
    """A fixture that stops refreshing must not yield a valid observation.

    A stale GOOD fixture is indistinguishable from an applied GOOD condition
    in the response text, so the attempt has to be excluded rather than
    counted as a treatment observation.
    """

    def _run(self, directory, publish, run_attempt_impl):
        cells = build_design(repetitions=1, seed=1,
                             treatments=("C",), conditions=("good",))
        real_republisher = runner.FixtureRepublisher

        def fast_republisher(condition, **kwargs):
            kwargs["interval"] = 0.01
            kwargs["first_publish_timeout"] = 2.0
            return real_republisher(condition, **kwargs)

        with mock.patch.object(runner, "apply_condition_fixture",
                               side_effect=publish), \
                mock.patch.object(runner, "FixtureRepublisher",
                                  side_effect=fast_republisher), \
                mock.patch.object(runner, "run_attempt",
                                  side_effect=run_attempt_impl), \
                mock.patch(
                    "benchmark.sensor_state_replay.load_recorded_good_state",
                    return_value=GOOD_SEED), \
                mock.patch.dict("os.environ", {"GEMINI_API_KEY": "k"}):
            summary = runner.run_experiment(
                cells, output_dir=directory, seed=1,
                good_session_file="s.json", good_record_index=2)
        logged = [json.loads(line) for line in
                  (Path(directory) / "attempts.jsonl").read_text(
                      encoding="utf-8").splitlines() if line.strip()]
        return cells, summary, logged

    def test_a_failure_before_the_attempt_skips_the_child_process(self):
        def publish(condition, **kwargs):
            # The pre-attempt publish succeeds; the background republisher fails.
            if threading.current_thread().name == "fixture_republisher":
                raise ConnectionRefusedError("broker down")

        attempt_calls = []

        def run_attempt_impl(cell, **kwargs):
            attempt_calls.append(cell["cell_id"])
            return Attempt(cell_id=cell["cell_id"],
                           treatment=cell["treatment"],
                           condition=cell["condition"],
                           request_id=cell["request_id"],
                           repetition=cell["repetition"],
                           order_index=cell["order_index"],
                           request_text=cell["request_text"],
                           status="completed")

        with tempfile.TemporaryDirectory() as directory:
            cells, summary, logged = self._run(directory, publish, run_attempt_impl)

        self.assertEqual(attempt_calls, [])
        self.assertEqual(len(logged), len(cells))
        self.assertTrue(all(row["status"] == "excluded" for row in logged))
        self.assertTrue(all(
            row["exclusion_reason"] == "fixture_republish_failed"
            for row in logged))
        self.assertTrue(all(row["fixture_republish_error"] for row in logged))
        self.assertEqual(summary["by_status"], {"excluded": len(cells)})
        self.assertEqual(summary["attempted"], len(cells))
        self.assertEqual(summary["scheduled"], len(cells))
        self.assertEqual(len(summary["fixture_republish_failures"]), len(cells))

    def test_a_failure_during_the_attempt_invalidates_a_completed_turn(self):
        publishes = {"background": 0}

        def publish(condition, **kwargs):
            if threading.current_thread().name != "fixture_republisher":
                return None
            publishes["background"] += 1
            if publishes["background"] > 1:
                raise ConnectionRefusedError("broker down")

        def run_attempt_impl(cell, **kwargs):
            # Long enough for the next republish to fail while the turn runs.
            time.sleep(0.08)
            attempt = Attempt(cell_id=cell["cell_id"],
                              treatment=cell["treatment"],
                              condition=cell["condition"],
                              request_id=cell["request_id"],
                              repetition=cell["repetition"],
                              order_index=cell["order_index"],
                              request_text=cell["request_text"],
                              status="completed")
            attempt.exit_code = 0
            return attempt

        with tempfile.TemporaryDirectory() as directory:
            cells, summary, logged = self._run(directory, publish, run_attempt_impl)

        self.assertEqual(len(logged), len(cells))
        self.assertTrue(all(row["status"] == "excluded" for row in logged))
        self.assertTrue(all(
            row["exclusion_reason"] == "fixture_republish_failed"
            for row in logged))
        self.assertTrue(all(
            "broker down" in (row["fixture_republish_error"] or "")
            for row in logged))
        self.assertEqual(summary["by_status"], {"excluded": len(cells)})
        self.assertEqual(sum(bucket["attempted"] for bucket in
                             summary["by_treatment_condition"].values()),
                         len(cells))

    def test_an_excluded_attempt_is_not_a_treatment_observation(self):
        from benchmark import analyse_run

        def publish(condition, **kwargs):
            if threading.current_thread().name == "fixture_republisher":
                raise ConnectionRefusedError("broker down")

        def run_attempt_impl(cell, **kwargs):
            raise AssertionError("the child process must not start")

        with tempfile.TemporaryDirectory() as directory:
            cells, summary, logged = self._run(directory, publish, run_attempt_impl)
            report = analyse_run.analyse(directory)

        self.assertEqual(report["attempts"]["scheduled"], len(cells))
        self.assertEqual(report["attempts"]["excluded_attempts"], len(cells))
        self.assertEqual(report["attempts"].get("turn_logged", 0), 0)
        self.assertEqual(sum(row["excluded_attempts"] for row in report["table"]),
                         len(cells))
        self.assertEqual(sum(row["turns_logged"] for row in report["table"]), 0)
        self.assertEqual(sum(row["responses_evaluated"] for row in report["table"]), 0)
        self.assertEqual(sum(row["attempted"] for row in report["table"]),
                         len(cells))

    def test_a_successful_republish_leaves_the_attempt_completed(self):
        def publish(condition, **kwargs):
            return None

        def run_attempt_impl(cell, **kwargs):
            return Attempt(cell_id=cell["cell_id"],
                           treatment=cell["treatment"],
                           condition=cell["condition"],
                           request_id=cell["request_id"],
                           repetition=cell["repetition"],
                           order_index=cell["order_index"],
                           request_text=cell["request_text"],
                           status="completed")

        with tempfile.TemporaryDirectory() as directory:
            cells, summary, logged = self._run(directory, publish, run_attempt_impl)

        self.assertTrue(all(row["status"] == "completed" for row in logged))
        self.assertTrue(all(row["fixture_republish_error"] is None
                            for row in logged))
        self.assertEqual(summary["by_status"], {"completed": len(cells)})
        self.assertEqual(summary["fixture_republish_failures"], [])


if __name__ == "__main__":
    unittest.main()
