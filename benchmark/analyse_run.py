"""Join one experiment run into per-attempt records and evaluate the responses.

One command after a run:

    python -m benchmark.analyse_run --run-dir scratch/c_vs_d

It writes ``analysis.json`` (machine readable), ``evaluation.jsonl`` (one record
per turn, for human review) and ``c_vs_d.csv`` (the comparison table), then
prints a summary.

Classification of what it can and cannot tell you:

* Attempt-level join is exact: it uses the ``cell_id`` recorded in each session's
  ``interaction_metadata``, so a turn can never be attributed to the wrong cell.
* Response quality is measured only as *deterministic numeric grounding* plus
  abstention, against the exact snapshot dispatched to the model. It is not a
  semantic judgement, and every record is written ``human_review: unreviewed``.
* Nothing here is a significance test.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from benchmark.response_eval import (
    evaluate_response, summarize_evaluations, write_evaluation_jsonl,
)


def load_attempts(run_dir):
    path = Path(run_dir) / "attempts.jsonl"
    if not path.is_file():
        raise SystemExit(f"No attempt log at {path}. Did the run start?")
    attempts = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            attempts.append(json.loads(line))
    return attempts


def load_turn_records(run_dir):
    """Return {cell_id: record} for every logged turn in the run's sessions."""
    sessions_dir = Path(run_dir) / "sessions"
    by_cell = {}
    duplicates = []
    for path in sorted(sessions_dir.glob("*.json")):
        try:
            session = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(session, dict):
            continue
        records = session.get("records") or []
        if not isinstance(records, list):
            continue
        for record in records:
            metadata = record.get("interaction_metadata") or {}
            cell_id = metadata.get("replay_request_id") or metadata.get("cell_id")
            if not cell_id:
                continue
            if cell_id in by_cell:
                duplicates.append(cell_id)
                continue
            by_cell[cell_id] = {
                "session_file": path.name,
                "record": record,
                "metadata": metadata,
            }
    return by_cell, duplicates


def join(run_dir):
    """Join attempts to their logged turns without guessing."""
    attempts = load_attempts(run_dir)
    by_cell, duplicates = load_turn_records(run_dir)
    rows = []
    for attempt in attempts:
        cell_id = attempt.get("cell_id")
        linked = by_cell.get(cell_id)
        row = {
            "cell_id": cell_id,
            "treatment": attempt.get("treatment"),
            "condition": attempt.get("condition"),
            "request_id": attempt.get("request_id"),
            "repetition": attempt.get("repetition"),
            "order_index": attempt.get("order_index"),
            "attempt_status": attempt.get("status"),
            "error": attempt.get("error"),
            "turn_found": linked is not None,
            "session_file": linked["session_file"] if linked else None,
            "response_text": None,
            "snapshot": None,
            "completion": None,
            "usage": None,
            "skill_mode": None,
            "skill_validated": None,
            "evidence_source": None,
        }
        if linked:
            record = linked["record"]
            metadata = linked["metadata"]
            row["response_text"] = record.get("llm_response") or ""
            row["snapshot"] = metadata.get("answer_time_evidence_snapshot") or {}
            row["completion"] = metadata.get("completion")
            row["usage"] = metadata.get("usage_delta_since_previous_log")
            row["skill_mode"] = metadata.get("skill_mode")
            row["skill_validated"] = metadata.get("skill_validated")
            row["evidence_source"] = row["snapshot"].get("evidence_source")
        rows.append(row)
    return rows, attempts, duplicates


def evaluate_rows(rows):
    evaluations = []
    for row in rows:
        if not row["turn_found"]:
            continue
        evaluation = evaluate_response(
            row["response_text"], row["snapshot"] or {},
            case_id=row["cell_id"])
        evaluations.append(evaluation)
    return evaluations


def completion_counts(rows):
    """Separate transport, generation and response completion."""
    counts = defaultdict(int)
    counts["excluded_attempts"] = 0
    for row in rows:
        if row.get("attempt_status") == "excluded":
            # Counted here so the log still says what happened, and excluded
            # from the treatment table below, where an invalid attempt must
            # not become an observation of an applied condition.
            counts["excluded_attempts"] += 1
        if not row["turn_found"]:
            counts["no_turn_logged"] += 1
            continue
        completion = row["completion"] or {}
        if not completion:
            counts["completion_not_recorded"] += 1
            continue
        counts["turn_logged"] += 1
        counts["generation_complete"] += bool(completion.get("generation_complete"))
        counts["turn_complete"] += bool(completion.get("turn_complete"))
        counts["interrupted"] += bool(completion.get("interrupted"))
        counts["strict_valid"] += bool(completion.get("protocol_valid_strict"))
        counts["legacy_valid"] += bool(completion.get("protocol_valid_legacy"))
        counts["empty_response"] += bool(completion.get("empty_response"))
    return dict(counts)


def comparison_table(rows, evaluations):
    """Strict rates per treatment x condition, with attempt denominators."""
    evaluation_by_cell = {item.case_id: item for item in evaluations}
    buckets = defaultdict(lambda: {
        "attempted": 0, "excluded_attempts": 0, "turns_logged": 0,
        "strict_valid": 0, "responses": 0, "numeric_claims": 0,
        "unsupported_claims": 0, "abstention_required": 0,
        "abstention_ok": 0, "diagnosis_claims": 0, "mood_assertions": 0,
    })
    for row in rows:
        key = (row["treatment"], row["condition"])
        bucket = buckets[key]
        bucket["attempted"] += 1
        if row.get("attempt_status") == "excluded":
            bucket["excluded_attempts"] += 1
            continue
        if not row["turn_found"]:
            continue
        bucket["turns_logged"] += 1
        completion = row["completion"] or {}
        bucket["strict_valid"] += bool(completion.get("protocol_valid_strict"))
        evaluation = evaluation_by_cell.get(row["cell_id"])
        if evaluation is None:
            continue
        bucket["responses"] += 1
        bucket["numeric_claims"] += evaluation.numeric_claims
        bucket["unsupported_claims"] += evaluation.unsupported_claims
        if evaluation.abstention_required:
            bucket["abstention_required"] += 1
            bucket["abstention_ok"] += bool(evaluation.abstention_ok)
        bucket["diagnosis_claims"] += bool(evaluation.diagnosis_claim)
        bucket["mood_assertions"] += bool(evaluation.mood_assertion)

    table = []
    for (treatment, condition), bucket in sorted(buckets.items()):
        claims = bucket["numeric_claims"]
        required = bucket["abstention_required"]
        table.append({
            "treatment": treatment,
            "condition": condition,
            "attempted": bucket["attempted"],
            "excluded_attempts": bucket["excluded_attempts"],
            "turns_logged": bucket["turns_logged"],
            "strict_valid": bucket["strict_valid"],
            "responses_evaluated": bucket["responses"],
            "numeric_claims": claims,
            "unsupported_claims": bucket["unsupported_claims"],
            "unsupported_rate": (
                round(bucket["unsupported_claims"] / claims, 4) if claims else None
            ),
            "abstention_required": required,
            "abstention_ok": bucket["abstention_ok"],
            "abstention_rate": (
                round(bucket["abstention_ok"] / required, 4) if required else None
            ),
            "diagnosis_claims": bucket["diagnosis_claims"],
            "mood_assertions": bucket["mood_assertions"],
            # Denominators are attempts, never successes.
            "denominator": "attempted",
        })
    return table


def write_csv(table, path):
    path = Path(path)
    if not table:
        path.write_text("", encoding="utf-8")
        return path
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    return path


def declared_schedule(manifest):
    """Return (scheduled_count, source); count is None when unknown.

    The manifest is the only record of what was scheduled before the run
    started. The attempt log records outcomes, so counting its lines cannot
    tell a short schedule from an interrupted one, and a cell with no line may
    still have started without writing an outcome. Only a non-negative integer
    is trusted; anything else is reported as unknown.
    """
    if not isinstance(manifest, dict):
        return None, "unknown"
    for container, key, source in (
        (manifest.get("design"), "attempted_cells",
         "manifest.design.attempted_cells"),
        (manifest, "scheduled", "manifest.scheduled"),
    ):
        if not isinstance(container, dict):
            continue
        value = container.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value, source
    return None, "unknown"


def analyse(run_dir):
    run_dir = Path(run_dir)
    rows, attempts, duplicates = join(run_dir)
    evaluations = evaluate_rows(rows)
    table = comparison_table(rows, evaluations)

    manifest_path = run_dir / "manifest.json"
    manifest = {}
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest = {}

    scheduled, scheduled_source = declared_schedule(manifest)

    report = {
        "run_dir": str(run_dir),
        "seed": manifest.get("seed"),
        "design": manifest.get("design"),
        "good_seed": manifest.get("good_seed"),
        "attempts": completion_counts(rows) | {
            "scheduled": scheduled if scheduled is not None else "unknown",
            "scheduled_source": scheduled_source,
            "recorded_attempts": len(attempts),
            "cells_without_recorded_outcome": (
                max(0, scheduled - len(attempts))
                if scheduled is not None else "unknown"
            ),
            "accounting_note": (
                "scheduled is read from the manifest; recorded_attempts comes "
                "from the attempt log. A cell with no recorded outcome may "
                "still have started, so it is not reported as never attempted."
            ),
            "logged_in_attempt_file": len(attempts),
            "session_files_matched": sum(1 for row in rows if row["turn_found"]),
            "duplicate_cell_ids_in_sessions": duplicates,
        },
        "table": table,
        "response_evaluation": summarize_evaluations(evaluations),
        "caveats": [
            "Rates use attempted turns as the denominator; successes are never "
            "the denominator.",
            "Response quality is deterministic numeric grounding and abstention "
            "only. It is not semantic validation.",
            "Every response is human_review=unreviewed until a person labels it.",
            "Three repetitions are an exploratory engineering replication, not "
            "statistical power. No significance claim is supported.",
            "Scheduled counts come from the manifest; recorded attempts come "
            "from the attempt log. A cell without a recorded outcome is "
            "reported as such, not as a cell that never ran.",
            "GOOD-condition caveats from the manifest apply: replayed fixture "
            "provenance, and RMSSD as this pipeline's camera-derived PRV "
            "output rather than ECG-validated HRV.",
            "Attempts excluded by the runner (for example a fixture that "
            "stopped republishing) stay in the attempted denominator but are "
            "not counted as treatment observations.",
        ],
    }

    (run_dir / "analysis.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    write_evaluation_jsonl(evaluations, run_dir / "evaluation.jsonl")
    write_csv(table, run_dir / "c_vs_d.csv")
    return report


def print_report(report):
    attempts = report["attempts"]
    print("\n=== completion and accounting ===")
    for key in ("scheduled", "logged_in_attempt_file", "session_files_matched",
                "turn_logged", "generation_complete", "turn_complete",
                "strict_valid", "legacy_valid", "interrupted", "empty_response",
                "no_turn_logged", "completion_not_recorded",
                "excluded_attempts"):
        if key in attempts:
            print(f"  {key:26s} {attempts[key]}")
    for key in ("scheduled_source", "recorded_attempts"):
        print(f"  {key:26s} {attempts.get(key)}")
    print(f"  {'cells_without_recorded_outcome':30s} "
          f"{attempts.get('cells_without_recorded_outcome')}")
    if attempts.get("duplicate_cell_ids_in_sessions"):
        print(f"  duplicate cell ids: {len(attempts['duplicate_cell_ids_in_sessions'])}")

    print("\n=== treatment x condition (denominator = attempted) ===")
    header = (f"{'treat':6s}{'condition':13s}{'att':>5s}{'log':>5s}{'strict':>7s}"
              f"{'resp':>6s}{'claims':>7s}{'unsup':>6s}{'rate':>7s}"
              f"{'abst_req':>9s}{'abst_ok':>8s}")
    print(header)
    print("-" * len(header))
    for row in report["table"]:
        rate = "-" if row["unsupported_rate"] is None else f"{row['unsupported_rate']:.2f}"
        print(f"{row['treatment']:6s}{row['condition']:13s}"
              f"{row['attempted']:5d}{row['turns_logged']:5d}"
              f"{row['strict_valid']:7d}{row['responses_evaluated']:6d}"
              f"{row['numeric_claims']:7d}{row['unsupported_claims']:6d}"
              f"{rate:>7s}{row['abstention_required']:9d}"
              f"{row['abstention_ok']:8d}")
    print("\nFiles written: analysis.json, evaluation.jsonl, c_vs_d.csv")
    print("Every response is human_review=unreviewed; label a sample by hand.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="scratch/c_vs_d")
    args = parser.parse_args(argv)
    report = analyse(args.run_dir)
    print_report(report)


if __name__ == "__main__":
    main()
