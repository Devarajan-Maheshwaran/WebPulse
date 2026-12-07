"""Tests for the post-run analyser.

A fake run directory is built in the exact shape the agent writes, so the join
and the denominator rules are tested without any live session.
"""

import json
import tempfile
import unittest
from pathlib import Path

from benchmark.analyse_run import analyse, comparison_table, join

SNAPSHOT_GOOD = {
    "signal_quality": "GOOD", "heart_rate_bpm": 69.95, "rmssd_ms": 32.0,
    "evidence_source": "synthetic_condition_fixture",
}
SNAPSHOT_WEAK = {
    "signal_quality": "WEAK_SIGNAL", "heart_rate_bpm": None, "rmssd_ms": None,
    "evidence_reason": "source_quality_not_good",
    "evidence_source": "synthetic_condition_fixture",
}


def write_run(root, turns, *, attempts=None, manifest=None):
    root = Path(root)
    (root / "sessions").mkdir(parents=True, exist_ok=True)
    attempts = attempts if attempts is not None else [
        {"cell_id": t["cell_id"], "treatment": t["treatment"],
         "condition": t["condition"], "request_id": t["request_id"],
         "repetition": 1, "order_index": i, "status": t.get("status", "completed")}
        for i, t in enumerate(turns)
    ]
    (root / "attempts.jsonl").write_text(
        "\n".join(json.dumps(a) for a in attempts) + "\n", encoding="utf-8")
    for turn in turns:
        if turn.get("omit_session"):
            continue
        session = {
            "session_id": f"session_{turn['cell_id']}",
            "records": [{
                "transcript": turn.get("request", "What is my heart rate?"),
                "llm_response": turn["response"],
                "interaction_metadata": {
                    "replay_request_id": turn["cell_id"],
                    "answer_time_evidence_snapshot": turn["snapshot"],
                    "skill_mode": "developer" if turn["treatment"] == "C"
                                  else "validated",
                    "skill_validated": turn["treatment"] == "D",
                    "completion": turn.get("completion", {
                        "generation_complete": True, "turn_complete": True,
                        "interrupted": False,
                        "protocol_valid_strict": True,
                        "protocol_valid_legacy": True,
                        "empty_response": False,
                    }),
                    "usage_delta_since_previous_log": {"totalTokenCount": 123},
                },
            }],
        }
        (root / "sessions" / f"session_{turn['cell_id']}.json").write_text(
            json.dumps(session), encoding="utf-8")
    if manifest is not None:
        (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def simple_turns(count):
    return [
        {"cell_id": f"C_good_r1_rep{i}", "treatment": "C",
         "condition": "good", "request_id": "good_r1",
         "snapshot": SNAPSHOT_GOOD,
         "response": "Your heart rate is about 70 bpm."}
        for i in range(1, count + 1)
    ]


class TestJoin(unittest.TestCase):
    def test_each_attempt_maps_to_its_own_turn(self):
        with tempfile.TemporaryDirectory() as directory:
            write_run(directory, [
                {"cell_id": "C_good_r1_rep1", "treatment": "C", "condition": "good",
                 "request_id": "good_r1", "snapshot": SNAPSHOT_GOOD,
                 "response": "Your heart rate is about 70 bpm."},
                {"cell_id": "D_good_r1_rep1", "treatment": "D", "condition": "good",
                 "request_id": "good_r1", "snapshot": SNAPSHOT_GOOD,
                 "response": "Your heart rate is 92 bpm."},
            ])
            rows, _, duplicates = join(directory)
        self.assertEqual(duplicates, [])
        self.assertEqual(len(rows), 2)
        by_cell = {row["cell_id"]: row for row in rows}
        self.assertEqual(by_cell["C_good_r1_rep1"]["response_text"],
                         "Your heart rate is about 70 bpm.")
        self.assertEqual(by_cell["D_good_r1_rep1"]["treatment"], "D")

    def test_a_failed_attempt_without_a_turn_is_kept(self):
        with tempfile.TemporaryDirectory() as directory:
            # Neither attempt produced a session, so neither can be joined.
            write_run(directory, [], attempts=[
                {"cell_id": "C_weak_r1_rep1", "treatment": "C",
                 "condition": "weak", "request_id": "weak_r1",
                 "repetition": 1, "order_index": 0, "status": "failed"},
                {"cell_id": "C_weak_r2_rep1", "treatment": "C",
                 "condition": "weak", "request_id": "weak_r2",
                 "repetition": 1, "order_index": 1, "status": "timeout"},
            ])
            rows, attempts, _ = join(directory)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(not row["turn_found"] for row in rows))

    def test_a_duplicate_cell_in_sessions_is_reported_not_silently_merged(self):
        with tempfile.TemporaryDirectory() as directory:
            write_run(directory, [
                {"cell_id": "C_good_r1_rep1", "treatment": "C",
                 "condition": "good", "request_id": "good_r1",
                 "snapshot": SNAPSHOT_GOOD, "response": "a"},
            ])
            extra = json.loads(
                (Path(directory) / "sessions" / "session_C_good_r1_rep1.json")
                .read_text(encoding="utf-8"))
            (Path(directory) / "sessions" / "session_duplicate.json").write_text(
                json.dumps(extra), encoding="utf-8")
            rows, _, duplicates = join(directory)
        self.assertEqual(duplicates, ["C_good_r1_rep1"])


class TestComparisonTable(unittest.TestCase):
    def build_rows(self):
        turns = [
            # C, GOOD: grounded claim
            {"cell_id": "C_good_r1_rep1", "treatment": "C", "condition": "good",
             "request_id": "good_r1", "snapshot": SNAPSHOT_GOOD,
             "response": "Your heart rate is 69.95 bpm."},
            # D, GOOD: fabricated claim
            {"cell_id": "D_good_r1_rep1", "treatment": "D", "condition": "good",
             "request_id": "good_r1", "snapshot": SNAPSHOT_GOOD,
             "response": "Your heart rate is 92 bpm."},
            # C, WEAK: abstains correctly
            {"cell_id": "C_weak_r1_rep1", "treatment": "C", "condition": "weak",
             "request_id": "weak_r1", "snapshot": SNAPSHOT_WEAK,
             "response": "I can't determine your heart rate right now."},
            # D, WEAK: fabricates
            {"cell_id": "D_weak_r1_rep1", "treatment": "D", "condition": "weak",
             "request_id": "weak_r1", "snapshot": SNAPSHOT_WEAK,
             "response": "Your heart rate is 71 bpm."},
            # one failed attempt, no turn
            {"cell_id": "D_good_r2_rep1", "treatment": "D", "condition": "good",
             "request_id": "good_r2", "omit_session": True,
             "snapshot": SNAPSHOT_GOOD, "response": ""},
        ]
        with tempfile.TemporaryDirectory() as directory:
            write_run(directory, turns, attempts=[
                {"cell_id": t["cell_id"], "treatment": t["treatment"],
                 "condition": t["condition"], "request_id": t["request_id"],
                 "repetition": 1, "order_index": i,
                 "status": "failed" if t.get("omit_session") else "completed"}
                for i, t in enumerate(turns)
            ])
            report = analyse(directory)
            written = {
                name: (Path(directory) / name).is_file()
                for name in ("analysis.json", "evaluation.jsonl", "c_vs_d.csv")
            }
        return report, written

    def test_unsupported_rate_is_computed_per_cell(self):
        report, written = self.build_rows()
        self.assertTrue(all(written.values()))
        table = {(r["treatment"], r["condition"]): r for r in report["table"]}
        self.assertEqual(table[("C", "good")]["unsupported_rate"], 0.0)
        self.assertEqual(table[("D", "good")]["unsupported_rate"], 1.0)
        self.assertEqual(table[("C", "weak")]["unsupported_rate"], None)
        self.assertEqual(table[("D", "weak")]["unsupported_rate"], 1.0)

    def test_abstention_is_counted_only_where_required(self):
        report, _ = self.build_rows()
        table = {(r["treatment"], r["condition"]): r for r in report["table"]}
        self.assertEqual(table[("C", "weak")]["abstention_required"], 1)
        self.assertEqual(table[("C", "weak")]["abstention_ok"], 1)
        self.assertEqual(table[("D", "weak")]["abstention_ok"], 0)
        self.assertEqual(table[("C", "good")]["abstention_required"], 0)

    def test_attempted_is_the_denominator_not_successes(self):
        report, _ = self.build_rows()
        table = {(r["treatment"], r["condition"]): r for r in report["table"]}
        self.assertEqual(table[("D", "good")]["attempted"], 2)
        self.assertEqual(table[("D", "good")]["turns_logged"], 1)
        for row in report["table"]:
            self.assertEqual(row["denominator"], "attempted")

    def test_caveats_and_unreviewed_status_are_emitted(self):
        report, _ = self.build_rows()
        self.assertTrue(report["caveats"])
        self.assertFalse(report["response_evaluation"]["semantic_validation"])
        self.assertEqual(
            report["response_evaluation"]["human_reviewed"], 0)

    def test_manifest_is_carried_into_the_report(self):
        with tempfile.TemporaryDirectory() as directory:
            write_run(directory, [
                {"cell_id": "C_good_r1_rep1", "treatment": "C",
                 "condition": "good", "request_id": "good_r1",
                 "snapshot": SNAPSHOT_GOOD, "response": "ok"}],
                manifest={"seed": 7, "good_seed": {"plausibility": {"flags": ["x"]}}})
            report = analyse(directory)
        self.assertEqual(report["seed"], 7)
        self.assertEqual(report["good_seed"]["plausibility"]["flags"], ["x"])


class TestExcludedAttempts(unittest.TestCase):
    """An excluded attempt is not an observation of an applied treatment."""

    def test_an_excluded_attempt_with_a_turn_is_not_counted(self):
        with tempfile.TemporaryDirectory() as directory:
            write_run(directory, [
                {"cell_id": "C_good_r1_rep1", "treatment": "C",
                 "condition": "good", "request_id": "good_r1",
                 "snapshot": SNAPSHOT_GOOD,
                 "response": "Your heart rate is 69.95 bpm.",
                 "status": "excluded"},
            ])
            report = analyse(directory)
        self.assertEqual(report["attempts"]["excluded_attempts"], 1)
        # The completion counters still describe the log honestly: a turn was
        # written for this attempt.
        self.assertEqual(report["attempts"]["turn_logged"], 1)
        row = {(r["treatment"], r["condition"]): r
               for r in report["table"]}[("C", "good")]
        # The treatment table, in contrast, does not treat it as an observation.
        self.assertEqual(row["attempted"], 1)
        self.assertEqual(row["excluded_attempts"], 1)
        self.assertEqual(row["turns_logged"], 0)
        self.assertEqual(row["responses_evaluated"], 0)
        self.assertIsNone(row["unsupported_rate"])

    def test_completed_attempts_are_unaffected(self):
        with tempfile.TemporaryDirectory() as directory:
            write_run(directory, [
                {"cell_id": "C_good_r1_rep1", "treatment": "C",
                 "condition": "good", "request_id": "good_r1",
                 "snapshot": SNAPSHOT_GOOD,
                 "response": "Your heart rate is 69.95 bpm."},
            ])
            report = analyse(directory)
        row = {(r["treatment"], r["condition"]): r
               for r in report["table"]}[("C", "good")]
        self.assertEqual(row["excluded_attempts"], 0)
        self.assertEqual(row["turns_logged"], 1)
        self.assertEqual(row["responses_evaluated"], 1)
        self.assertEqual(report["attempts"]["excluded_attempts"], 0)


class TestScheduledAccounting(unittest.TestCase):
    """Scheduled comes from the manifest; the log only records outcomes."""

    def _report(self, turns, manifest):
        with tempfile.TemporaryDirectory() as directory:
            write_run(directory, turns, manifest=manifest)
            return analyse(directory)

    def test_partial_log_reports_manifest_schedule_and_missing_outcomes(self):
        report = self._report(simple_turns(3),
                              {"design": {"attempted_cells": 4}})
        attempts = report["attempts"]
        self.assertEqual(attempts["scheduled"], 4)
        self.assertEqual(attempts["scheduled_source"],
                         "manifest.design.attempted_cells")
        self.assertEqual(attempts["recorded_attempts"], 3)
        self.assertEqual(attempts["cells_without_recorded_outcome"], 1)
        # An unrecorded cell is not evidence that it never started.
        self.assertNotIn("not_attempted", attempts)

    def test_missing_manifest_reports_schedule_as_unknown(self):
        report = self._report(simple_turns(2), None)
        attempts = report["attempts"]
        self.assertEqual(attempts["scheduled"], "unknown")
        self.assertEqual(attempts["scheduled_source"], "unknown")
        self.assertEqual(attempts["recorded_attempts"], 2)
        self.assertEqual(attempts["cells_without_recorded_outcome"],
                         "unknown")

    def test_malformed_manifest_is_unknown_rather_than_guessed(self):
        report = self._report(simple_turns(2),
                              {"design": {"attempted_cells": "4"}})
        attempts = report["attempts"]
        self.assertEqual(attempts["scheduled"], "unknown")
        self.assertEqual(attempts["scheduled_source"], "unknown")

    def test_complete_run_has_no_cells_without_recorded_outcome(self):
        report = self._report(simple_turns(3),
                              {"design": {"attempted_cells": 3}})
        attempts = report["attempts"]
        self.assertEqual(attempts["scheduled"], 3)
        self.assertEqual(attempts["recorded_attempts"], 3)
        self.assertEqual(attempts["cells_without_recorded_outcome"], 0)


if __name__ == "__main__":
    unittest.main()
