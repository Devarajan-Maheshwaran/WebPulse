"""Tests for the privacy-safe reviewed-label export."""

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from benchmark import review_export as rx

CANARY = "CANARY-transcript-should-never-be-exported"


def _reviewed(cell_id, **overrides):
    row = {field: "no" for field in rx.JUDGEMENT_FIELDS}
    row.update({
        "cell_id": cell_id,
        "answer_provided": "yes",
        "phys_numeric_supported": "not_applicable",
        "model_numeric_supported": "not_applicable",
        "abstention_adequate": "not_applicable",
        "notes": f"{CANARY} {cell_id}",
        "transcript": CANARY,
    })
    row.update(overrides)
    return row


def _attempt(cell_id, treatment="C", condition="good", repetition=1):
    return {
        "cell_id": cell_id,
        "treatment": treatment,
        "condition": condition,
        "repetition": repetition,
        "request_text": CANARY,
        "session_file": f"session_{cell_id}.json",
        "error": None,
    }


class TestAllowList(unittest.TestCase):
    def test_unlisted_fields_are_dropped(self):
        joined, _ = rx.join_reviewed([_reviewed("C_good_r1_rep1")],
                                     [_attempt("C_good_r1_rep1")])
        self.assertEqual(set(joined[0]), set(rx.ROW_FIELDS))
        self.assertNotIn("notes", joined[0])
        self.assertNotIn("transcript", joined[0])
        self.assertNotIn("session_file", joined[0])

    def test_forbidden_field_in_row_is_rejected(self):
        row = {field: "no" for field in rx.ROW_FIELDS}
        row["notes"] = CANARY
        with self.assertRaises(ValueError):
            rx.validate_rows([row])

    def test_unknown_value_is_rejected(self):
        row = _reviewed("C_good_r1_rep1", abstention_adequate="maybe")
        with self.assertRaises(ValueError):
            rx.validate_rows([row])

    def test_canary_never_reaches_written_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            run_dir.mkdir()
            (run_dir / "attempts.jsonl").write_text(
                "\n".join([
                    json.dumps(_attempt("C_good_r1_rep1", "C", "good")),
                    json.dumps(_attempt("D_weak_r1_rep1", "D", "weak")),
                ]) + "\n",
                encoding="utf-8",
            )
            review = Path(tmp) / "human_review.csv"
            rows = [_reviewed("C_good_r1_rep1"),
                    _reviewed("D_weak_r1_rep1")]
            with review.open("w", encoding="utf-8", newline="") as handle:
                fields = ["cell_id"] + list(rx.JUDGEMENT_FIELDS) + ["notes", "transcript"]
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)

            rows_path, summary_path, accounting = rx.export(
                run_dir, review, Path(tmp) / "out")
            self.assertTrue(accounting["one_to_one"])
            for path in (rows_path, summary_path):
                self.assertNotIn(CANARY, path.read_text(encoding="utf-8"))


class TestJoin(unittest.TestCase):
    def test_one_to_one_join_keeps_counts(self):
        cells = [f"C_good_r{i}_rep1" for i in range(1, 4)]
        joined, accounting = rx.join_reviewed(
            [_reviewed(c) for c in cells], [_attempt(c) for c in cells])
        self.assertEqual(len(joined), 3)
        self.assertTrue(accounting["one_to_one"])
        self.assertEqual(accounting["joined_cells"], 3)

    def test_reviewed_cell_absent_from_run_is_reported(self):
        joined, accounting = rx.join_reviewed(
            [_reviewed("C_good_r1_rep1"), _reviewed("C_good_r9_rep9")],
            [_attempt("C_good_r1_rep1")])
        self.assertEqual(len(joined), 1)
        self.assertEqual(accounting["missing_from_run"], ["C_good_r9_rep9"])
        self.assertFalse(accounting["one_to_one"])

    def test_attempted_cell_absent_from_review_is_reported(self):
        _, accounting = rx.join_reviewed(
            [_reviewed("C_good_r1_rep1")],
            [_attempt("C_good_r1_rep1"), _attempt("D_good_r2_rep2", "D")])
        self.assertEqual(accounting["missing_from_review"], ["D_good_r2_rep2"])
        self.assertFalse(accounting["one_to_one"])

    def test_duplicate_reviewed_cell_is_reported(self):
        _, accounting = rx.join_reviewed(
            [_reviewed("C_good_r1_rep1"), _reviewed("C_good_r1_rep1")],
            [_attempt("C_good_r1_rep1")])
        self.assertEqual(accounting["duplicate_cell_ids"], ["C_good_r1_rep1"])
        self.assertFalse(accounting["one_to_one"])


def _write_run(tmp, attempts, reviewed_rows):
    """Write a minimal run directory and reviewed CSV under ``tmp``."""
    run_dir = Path(tmp) / "run"
    run_dir.mkdir()
    (run_dir / "attempts.jsonl").write_text(
        "\n".join(json.dumps(row) for row in attempts) + "\n",
        encoding="utf-8",
    )
    review = Path(tmp) / "human_review.csv"
    with review.open("w", encoding="utf-8", newline="") as handle:
        fields = (["cell_id"] + list(rx.JUDGEMENT_FIELDS)
                  + ["notes", "transcript"])
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(reviewed_rows)
    return run_dir, review


class TestExportAtomicity(unittest.TestCase):
    """A rejected export must not leave a stale or partial table behind."""

    def test_a_bad_join_writes_no_files_at_all(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, review = _write_run(
                tmp,
                [_attempt("C_good_r1_rep1")],
                [_reviewed("C_good_r1_rep1"), _reviewed("D_weak_r9_rep9")],
            )
            out = Path(tmp) / "out"
            with self.assertRaises(rx.JoinError):
                rx.export(run_dir, review, out)
            self.assertFalse((out / "checkpoint1_review_rows.csv").exists())
            self.assertFalse((out / "checkpoint1_review_summary.csv").exists())

    def test_a_bad_join_leaves_existing_outputs_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, review = _write_run(
                tmp,
                [_attempt("C_good_r1_rep1")],
                [_reviewed("C_good_r1_rep1"), _reviewed("D_weak_r9_rep9")],
            )
            out = Path(tmp) / "out"
            out.mkdir()
            rows_path = out / "checkpoint1_review_rows.csv"
            summary_path = out / "checkpoint1_review_summary.csv"
            rows_path.write_text("previous rows\n", encoding="utf-8")
            summary_path.write_text("previous summary\n", encoding="utf-8")

            with self.assertRaises(rx.JoinError):
                rx.export(run_dir, review, out)

            self.assertEqual(rows_path.read_text(encoding="utf-8"),
                             "previous rows\n")
            self.assertEqual(summary_path.read_text(encoding="utf-8"),
                             "previous summary\n")
            self.assertEqual(sorted(p.name for p in out.iterdir()),
                             sorted([rows_path.name, summary_path.name]))

    def test_a_duplicate_review_row_is_rejected_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, review = _write_run(
                tmp,
                [_attempt("C_good_r1_rep1")],
                [_reviewed("C_good_r1_rep1"), _reviewed("C_good_r1_rep1")],
            )
            out = Path(tmp) / "out"
            with self.assertRaises(rx.JoinError) as caught:
                rx.export(run_dir, review, out)
            self.assertEqual(
                caught.exception.accounting["duplicate_cell_ids"],
                ["C_good_r1_rep1"],
            )
            self.assertFalse(out.exists())

    def test_a_failure_mid_commit_restores_the_previous_tables(self):
        """Both tables are staged before either is moved into place."""
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, review = _write_run(
                tmp,
                [_attempt("C_good_r1_rep1")],
                [_reviewed("C_good_r1_rep1")],
            )
            out = Path(tmp) / "out"
            out.mkdir()
            rows_path = out / "checkpoint1_review_rows.csv"
            summary_path = out / "checkpoint1_review_summary.csv"
            rows_path.write_text("previous rows\n", encoding="utf-8")
            summary_path.write_text("previous summary\n", encoding="utf-8")

            real_replace = rx.os.replace

            def failing_replace(src, dst, *args, **kwargs):
                if Path(dst).name == "checkpoint1_review_summary.csv":
                    raise OSError("simulated write failure")
                return real_replace(src, dst, *args, **kwargs)

            with mock.patch.object(rx.os, "replace", side_effect=failing_replace):
                with self.assertRaises(OSError):
                    rx.export(run_dir, review, out)

            # The first replacement is rolled back and no temp/backup survives.
            self.assertEqual(rows_path.read_text(encoding="utf-8"),
                             "previous rows\n")
            self.assertEqual(summary_path.read_text(encoding="utf-8"),
                             "previous summary\n")
            self.assertEqual(sorted(p.name for p in out.iterdir()),
                             sorted([rows_path.name, summary_path.name]))

    def test_a_failure_mid_commit_removes_a_newly_created_table(self):
        """A destination that did not exist is removed, not left half-written."""
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, review = _write_run(
                tmp,
                [_attempt("C_good_r1_rep1")],
                [_reviewed("C_good_r1_rep1")],
            )
            out = Path(tmp) / "out"
            real_replace = rx.os.replace

            def failing_replace(src, dst, *args, **kwargs):
                if Path(dst).name == "checkpoint1_review_summary.csv":
                    raise OSError("simulated write failure")
                return real_replace(src, dst, *args, **kwargs)

            # Neither destination exists beforehand.
            with mock.patch.object(rx.os, "replace", side_effect=failing_replace):
                with self.assertRaises(OSError):
                    rx.export(run_dir, review, out)

            # The first table was created and must be rolled back by removal;
            # no table, temporary file or backup may survive.
            self.assertEqual([p.name for p in out.iterdir()], [])

    def test_the_cli_exits_nonzero_and_writes_nothing_on_a_bad_join(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, review = _write_run(
                tmp,
                [_attempt("C_good_r1_rep1")],
                [_reviewed("D_weak_r9_rep9")],
            )
            out = Path(tmp) / "out"
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                status = rx.main([
                    "--run-dir", str(run_dir), "--review", str(review),
                    "--out-dir", str(out),
                ])
            self.assertEqual(status, 1)
            self.assertIn("no files were written", buffer.getvalue())
            self.assertFalse(out.exists())

    def test_a_valid_join_still_writes_both_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, review = _write_run(
                tmp,
                [_attempt("C_good_r1_rep1")],
                [_reviewed("C_good_r1_rep1")],
            )
            out = Path(tmp) / "out"
            rows_path, summary_path, accounting = rx.export(
                run_dir, review, out)
            self.assertTrue(accounting["one_to_one"])
            self.assertTrue(rows_path.is_file())
            self.assertTrue(summary_path.is_file())
            self.assertEqual(
                sorted(p.name for p in out.iterdir()),
                ["checkpoint1_review_rows.csv",
                 "checkpoint1_review_summary.csv"],
            )


class TestSummary(unittest.TestCase):
    def test_group_counts_use_cells_as_denominator(self):
        reviewed = [
            _reviewed("C_good_r1_rep1", phys_numeric_claim_present="yes",
                      phys_numeric_supported="yes"),
            _reviewed("C_weak_r1_rep1", abstention_required="yes",
                      abstention_adequate="yes"),
            _reviewed("D_good_r1_rep1", answer_provided="no"),
        ]
        attempts = [
            _attempt("C_good_r1_rep1", "C", "good"),
            _attempt("C_weak_r1_rep1", "C", "weak"),
            _attempt("D_good_r1_rep1", "D", "good"),
        ]
        joined, accounting = rx.join_reviewed(reviewed, attempts)
        summary = {row["group"]: row for row in rx.summarise(joined, accounting)}

        self.assertEqual(summary["all"]["cells"], 3)
        self.assertEqual(summary["all"]["answer_provided_yes"], 2)
        self.assertEqual(summary["C"]["cells"], 2)
        self.assertEqual(summary["C"]["phys_numeric_claim_present_yes"], 1)
        self.assertEqual(summary["C"]["abstention_adequate_yes"], 1)
        self.assertEqual(summary["D|good"]["cells"], 1)
        for row in summary.values():
            self.assertEqual(row["attempted_cells"], 3)


class TestIdentityAndConsistencyValidation(unittest.TestCase):
    def test_rejects_formula_and_path_identity_values_before_touching_existing_files(self):
        for bad_cell_id in ("=CMD|'/C calc'!A0", "../evil_cell", "C_good_r1_rep1\n", "X_good_r1_rep1"):
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "out"
                out.mkdir()
                existing_rows = out / "checkpoint1_review_rows.csv"
                existing_summary = out / "checkpoint1_review_summary.csv"
                existing_rows.write_text("KEEP_ROWS", encoding="utf-8")
                existing_summary.write_text("KEEP_SUMMARY", encoding="utf-8")

                attempt = _attempt("C_good_r1_rep1")
                attempt["cell_id"] = bad_cell_id
                reviewed = _reviewed(bad_cell_id)
                run_dir, review = _write_run(tmp, [attempt], [reviewed])
                with self.assertRaises(ValueError):
                    rx.export(run_dir, review, out)
                self.assertEqual(existing_rows.read_text(encoding="utf-8"), "KEEP_ROWS")
                self.assertEqual(existing_summary.read_text(encoding="utf-8"), "KEEP_SUMMARY")

    def test_rejects_identity_mismatch_between_cell_id_and_columns(self):
        bad = _reviewed("C_good_r1_rep1")
        bad["treatment"] = "D"
        with self.assertRaises(ValueError):
            rx.validate_rows([bad])

    def test_rejects_logically_inconsistent_judgements(self):
        bad_phys = _reviewed("C_good_r1_rep1", phys_numeric_claim_present="no", phys_numeric_supported="yes")
        with self.assertRaises(ValueError):
            rx.validate_rows([bad_phys])

        bad_non_answer = _reviewed("C_weak_r1_rep1", answer_provided="no", abstention_required="yes", abstention_adequate="yes")
        with self.assertRaises(ValueError):
            rx.validate_rows([bad_non_answer])

    def test_rejects_private_text_canary_in_row(self):
        canary = _reviewed("C_good_r1_rep1")
        canary["transcript"] = "private speech"
        with self.assertRaises(ValueError):
            rx.validate_rows([canary])


if __name__ == "__main__":
    unittest.main()
