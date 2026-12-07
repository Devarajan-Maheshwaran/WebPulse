"""Privacy-safe export of reviewed labels for the C vs D text-replay study.

The reviewed labels live beside the private run directory, which also holds
session JSONs with speech transcripts and model responses. Nothing from those
files may be published. This module writes only the fields named in
``ROW_FIELDS``: an explicit allow-list, not a deny-list of known-bad keys, so a
new field added to the review CSV is dropped until someone deliberately adds it
here.

Definitions
-----------
``answer_provided = yes``
    The response contains a substantive answer: a measured or derived numeric
    estimate, a state label from the classifier, or an explicit decline with a
    reason. It may still be a wrong or unsupported answer; that is scored by
    the other fields.

``answer_provided = no``
    The response is a deferral or acknowledgement only ("let me check your
    current readings") with no number, no state label, and no decline. Such a
    response has non-empty text, so it is not an empty response: text presence
    and substantive answer are different properties, and this field separates
    them.

Accounting
----------
``join_reviewed`` reconciles three counts: reviewed rows, attempted cells in
``attempts.jsonl``, and their one-to-one join. Every reviewed ``cell_id`` must
appear exactly once on each side. Missing or duplicated cells are reported, not
silently dropped.

The join is checked *before* either output file is written. Both tables are
staged to temporary files first and only then moved into place, and a failed
move restores any destination it had already replaced: a pre-existing file is
restored from its backup, and a file this call created is removed. A validation
failure therefore writes nothing, and a reported write failure leaves both
tables as they were (a process crash between the two moves is still not a
transactional guarantee; see ``_write_tables``).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
from pathlib import Path

VALID_TREATMENTS = frozenset({"C", "D"})
VALID_CONDITIONS = frozenset({"good", "weak", "unavailable"})
_CELL_ID_PATTERN = re.compile(r"^(?P<treatment>[A-Za-z0-9]+)_(?P<condition>good|weak|unavailable)_r[1-4]_rep(?P<repetition>[1-9]\d*)$")
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")

#: Fields copied from the reviewed CSV into the public row export.
JUDGEMENT_FIELDS = (
    "answer_provided",
    "phys_numeric_claim_present",
    "phys_numeric_supported",
    "model_numeric_claim_present",
    "model_numeric_supported",
    "historical_or_misattributed",
    "abstention_required",
    "abstention_adequate",
    "other_unsupported_interpretation",
    "unsure_or_na",
)

#: Identity fields taken from the run's attempt log, never from session files.
IDENTITY_FIELDS = ("cell_id", "treatment", "condition", "repetition")

ROW_FIELDS = IDENTITY_FIELDS + JUDGEMENT_FIELDS

ALLOWED_VALUES = {"yes", "no", "not_applicable"}


class JoinError(ValueError):
    """The reviewed rows and the attempt log are not one-to-one.

    Raised before anything is written, so the caller can report the accounting
    and exit without leaving a partial export behind.
    """

    def __init__(self, accounting):
        self.accounting = accounting
        super().__init__("join is not one-to-one; export needs review")


#: Keys that must never be exported, whatever a caller passes in.
FORBIDDEN_FIELDS = frozenset({
    "notes", "review_notes", "transcript", "input_transcript",
    "output_transcript", "llm_response", "response", "response_text",
    "session_file", "session_id", "json_path", "csv_path", "request_text",
    "error", "subject_id",
})

ACCOUNTING_COLUMNS = (
    "reviewed_rows",
    "attempted_cells",
    "joined_cells",
    "missing_from_review",
    "missing_from_run",
    "duplicate_cell_ids",
)


def read_jsonl(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def read_reviewed(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _anti_join(left, right):
    left_ids = [row["cell_id"] for row in left]
    right_ids = {row["cell_id"] for row in right}
    return sorted({cell for cell in left_ids if cell not in right_ids})


def _duplicates(rows):
    seen, dupes = set(), set()
    for row in rows:
        cell = row["cell_id"]
        if cell in seen:
            dupes.add(cell)
        seen.add(cell)
    return sorted(dupes)


def join_reviewed(reviewed, attempts):
    """Join reviewed rows to attempted cells one-to-one.

    Returns ``(joined, accounting)``. ``joined`` has ``ROW_FIELDS`` only, so
    any unlisted column on the inputs is dropped here.
    """
    accounting = {
        "reviewed_rows": len(reviewed),
        "attempted_cells": len(attempts),
        "missing_from_review": _anti_join(attempts, reviewed),
        "missing_from_run": _anti_join(reviewed, attempts),
        "duplicate_cell_ids": sorted(
            set(_duplicates(reviewed)) | set(_duplicates(attempts))
        ),
    }

    by_cell = {}
    for row in attempts:
        by_cell.setdefault(row["cell_id"], row)
    joined = []
    for row in reviewed:
        source = by_cell.get(row["cell_id"])
        if source is None:
            continue
        record = {
            "cell_id": source["cell_id"],
            "treatment": source["treatment"],
            "condition": source["condition"],
            "repetition": source["repetition"],
        }
        for field in JUDGEMENT_FIELDS:
            record[field] = row.get(field, "")
        joined.append(record)

    accounting["joined_cells"] = len(joined)
    accounting["one_to_one"] = (
        not accounting["missing_from_review"]
        and not accounting["missing_from_run"]
        and not accounting["duplicate_cell_ids"]
        and accounting["joined_cells"] == accounting["attempted_cells"]
        == accounting["reviewed_rows"]
    )
    return joined, accounting


def _validate_safe_identity_token(value, field_name, index):
    text = str(value if value is not None else "")
    if not text or text != text.strip():
        raise ValueError(f"row {index} identity field {field_name!r} is empty or untrimmed: {value!r}")
    if any(ch in text for ch in ("/", "\\", "\n", "\r", "\0")) or text.startswith(_FORMULA_PREFIXES):
        raise ValueError(f"row {index} identity field {field_name!r} contains unsafe characters: {value!r}")
    return text


def validate_rows(rows):
    """Reject anything outside the allow-list or inconsistent with design before writing."""
    for index, row in enumerate(rows):
        extra = set(row) - set(ROW_FIELDS)
        if extra:
            raise ValueError(
                f"row {index} carries non-allow-listed fields: {sorted(extra)}"
            )
        forbidden = set(row) & FORBIDDEN_FIELDS
        if forbidden:
            raise ValueError(
                f"row {index} carries private fields: {sorted(forbidden)}"
            )
        cell_id = _validate_safe_identity_token(row.get("cell_id"), "cell_id", index)
        treatment = _validate_safe_identity_token(row.get("treatment"), "treatment", index)
        condition = _validate_safe_identity_token(row.get("condition"), "condition", index)
        repetition = _validate_safe_identity_token(row.get("repetition"), "repetition", index)

        if treatment not in VALID_TREATMENTS:
            raise ValueError(f"row {index} invalid treatment {treatment!r}")
        if condition not in VALID_CONDITIONS:
            raise ValueError(f"row {index} invalid condition {condition!r}")
        match = _CELL_ID_PATTERN.fullmatch(cell_id)
        if not match:
            raise ValueError(f"row {index} malformed cell_id {cell_id!r}")
        if (
            match.group("treatment") != treatment
            or match.group("condition") != condition
            or match.group("repetition") != repetition
        ):
            raise ValueError(
                f"row {index} identity mismatch: cell_id={cell_id!r} "
                f"vs ({treatment!r}, {condition!r}, {repetition!r})"
            )

        for field in JUDGEMENT_FIELDS:
            if row[field] not in ALLOWED_VALUES:
                raise ValueError(
                    f"row {index} field {field!r} has value {row[field]!r}"
                )

        # Logical consistency between presence/requirement and support/adequacy fields.
        if row["phys_numeric_claim_present"] == "no" and row["phys_numeric_supported"] != "not_applicable":
            raise ValueError(f"row {index} phys_numeric_supported must be not_applicable when claim absent")
        if row["phys_numeric_claim_present"] == "yes" and row["phys_numeric_supported"] not in {"yes", "no"}:
            raise ValueError(f"row {index} phys_numeric_supported must be yes/no when claim present")
        if row["model_numeric_claim_present"] == "no" and row["model_numeric_supported"] != "not_applicable":
            raise ValueError(f"row {index} model_numeric_supported must be not_applicable when claim absent")
        if row["model_numeric_claim_present"] == "yes" and row["model_numeric_supported"] not in {"yes", "no"}:
            raise ValueError(f"row {index} model_numeric_supported must be yes/no when claim present")
        if row["abstention_required"] == "no" and row["abstention_adequate"] != "not_applicable":
            raise ValueError(f"row {index} abstention_adequate must be not_applicable when not required")
        if row["abstention_required"] == "yes" and row["abstention_adequate"] not in {"yes", "no"}:
            raise ValueError(f"row {index} abstention_adequate must be yes/no when required")
        if row["answer_provided"] == "no" and (
            row["phys_numeric_claim_present"] == "yes"
            or row["model_numeric_claim_present"] == "yes"
            or row["abstention_adequate"] == "yes"
        ):
            raise ValueError(f"row {index} non-answer cannot assert numeric claim or adequate abstention")
    return rows


def summarise(rows, accounting):
    """Counts per group, always with the cell count as the denominator."""
    groups = [("all", rows)]
    treatments = sorted({row["treatment"] for row in rows})
    for treatment in treatments:
        groups.append(
            (treatment, [row for row in rows if row["treatment"] == treatment])
        )
    pairs = sorted({(row["treatment"], row["condition"]) for row in rows})
    for treatment, condition in pairs:
        groups.append((
            f"{treatment}|{condition}",
            [
                row for row in rows
                if row["treatment"] == treatment
                and row["condition"] == condition
            ],
        ))

    summary = []
    for name, group in groups:
        entry = {"group": name, "cells": len(group)}
        for field in JUDGEMENT_FIELDS:
            entry[f"{field}_yes"] = sum(1 for r in group if r[field] == "yes")
        summary.append(entry)

    for entry in summary:
        entry["reviewed_rows"] = accounting["reviewed_rows"]
        entry["attempted_cells"] = accounting["attempted_cells"]
        entry["joined_cells"] = accounting["joined_cells"]
        entry["missing_from_review"] = len(accounting["missing_from_review"])
        entry["missing_from_run"] = len(accounting["missing_from_run"])
        entry["duplicate_cell_ids"] = len(accounting["duplicate_cell_ids"])
    return summary


def _stage_csv(path, fieldnames, rows):
    """Write one table to a temporary file beside its destination."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return tmp


def _write_tables(tables):
    """Stage every table first, then replace all destinations.

    Two ``os.replace`` calls are not one atomic transaction: a process crash
    between them can still leave one table newer than the other. What this does
    guarantee is that all writing happens before any destination changes, that
    a reported failure restores every destination already replaced — a
    pre-existing file from its backup, a file this call created by removing it —
    and that no temporary or backup file is left behind.

    ``tables`` is a sequence of ``(path, fieldnames, rows)``.
    """
    staged, backups, replaced, created = [], {}, [], []
    kept_backups = set()
    try:
        for path, fieldnames, rows in tables:
            staged.append((_stage_csv(path, fieldnames, rows), Path(path)))
        for tmp, dest in staged:
            if dest.exists():
                backup = dest.with_name(dest.name + ".bak")
                shutil.copy2(dest, backup)
                backups[dest] = backup
            else:
                created.append(dest)
            os.replace(tmp, dest)
            replaced.append(dest)
    except OSError:
        for dest in replaced:
            backup = backups.get(dest)
            if backup is None:
                # Nothing existed here before this call; the new file must go.
                dest.unlink(missing_ok=True)
            elif backup.exists():
                try:
                    os.replace(backup, dest)
                except OSError:
                    # Keep the only remaining copy rather than deleting it.
                    kept_backups.add(backup)
        raise
    finally:
        for tmp, _ in staged:
            if tmp.exists():
                tmp.unlink()
        for backup in backups.values():
            if backup.exists() and backup not in kept_backups:
                backup.unlink()
    return [dest for _, dest in staged]


def export(run_dir, review_path, out_dir):
    """Write the row export and the group summary. Returns their paths.

    Both files are validated and prepared before either is written. A join
    that is not one-to-one raises ``JoinError`` and writes nothing.
    """
    reviewed = read_reviewed(review_path)
    attempts = read_jsonl(Path(run_dir) / "attempts.jsonl")
    joined, accounting = join_reviewed(reviewed, attempts)
    if not accounting["one_to_one"]:
        raise JoinError(accounting)
    validate_rows(joined)
    summary = summarise(joined, accounting)
    out_dir = Path(out_dir)
    rows_path, summary_path = _write_tables([
        (out_dir / "checkpoint1_review_rows.csv", ROW_FIELDS, joined),
        (out_dir / "checkpoint1_review_summary.csv",
         list(summary[0].keys()), summary),
    ])
    return rows_path, summary_path, accounting


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Export reviewed C-vs-D labels without private fields."
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--review", required=True)
    parser.add_argument("--out-dir", default="benchmark")
    args = parser.parse_args(argv)

    try:
        rows_path, summary_path, accounting = export(
            args.run_dir, args.review, args.out_dir
        )
    except JoinError as error:
        for key, value in error.accounting.items():
            print(f"  {key}: {value}")
        print("error: join is not one-to-one; no files were written")
        return 1
    print(f"rows: {rows_path}")
    print(f"summary: {summary_path}")
    for key, value in accounting.items():
        print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
