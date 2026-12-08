"""Interactive terminal helper for human review of checkpoint2_bc_review_rows.csv.

Displays each unconfirmed row alongside its private session response text and
dispatched evidence snapshot so the human reviewer can confirm or edit each row
quickly. Never auto-confirms any row; only writes ``human_confirmed=yes`` when
the human explicitly confirms or edits and saves a row.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from benchmark.review_export import ALLOWED_VALUES, JUDGEMENT_FIELDS

_SHORTCUTS = {
    "ap": "answer_provided",
    "pnp": "phys_numeric_claim_present",
    "pns": "phys_numeric_supported",
    "mnp": "model_numeric_claim_present",
    "mns": "model_numeric_supported",
    "hist": "historical_or_misattributed",
    "areq": "abstention_required",
    "aok": "abstention_adequate",
    "other": "other_unsupported_interpretation",
    "na": "unsure_or_na",
}


def _load_session_records(sessions_dir):
    by_cell = {}
    sdir = Path(sessions_dir)
    if not sdir.is_dir():
        return by_cell
    for p in sorted(sdir.glob("*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        for rec in data.get("records", []):
            meta = rec.get("interaction_metadata") or {}
            cid = meta.get("replay_request_id")
            if cid:
                by_cell[cid] = rec
    return by_cell


def _save_rows(csv_path, fieldnames, rows):
    with Path(csv_path).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="benchmark/checkpoint2_bc_review_rows.csv")
    parser.add_argument("--sessions", default="scratch/checkpoint2_bc_combined/sessions")
    parser.add_argument("--condition", choices=("good", "weak", "unavailable"), default=None)
    parser.add_argument("--only-det-fail", action="store_true")
    parser.add_argument("--summary", action="store_true", help="Print counts and exit")
    args = parser.parse_args(argv)

    csv_path = Path(args.csv)
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    confirmed_count = sum(1 for r in rows if r.get("human_confirmed") == "yes")
    pending_indices = [
        i for i, r in enumerate(rows)
        if r.get("human_confirmed") != "yes"
        and (args.condition is None or r.get("condition") == args.condition)
        and (not args.only_det_fail or r.get("deterministic_pass") == "no")
    ]
    print(
        f"Total rows: {len(rows)} | Confirmed: {confirmed_count} | "
        f"Pending (matching filter): {len(pending_indices)}"
    )
    if args.summary or not pending_indices:
        return

    by_cell = _load_session_records(args.sessions)
    print(
        "\nControls: [Enter] or 'y' = confirm draft as-is | "
        "'k=val' (e.g. hist=yes,aok=no) = edit & confirm | "
        "'e' = guided edit | 's' = skip | 'q' = quit\n"
        f"Shortcuts: {', '.join(f'{k}={v}' for k, v in _SHORTCUTS.items())}\n"
    )

    for pos, idx in enumerate(pending_indices, start=1):
        row = rows[idx]
        cid = row["cell_id"]
        rec = by_cell.get(cid) or {}
        meta = rec.get("interaction_metadata") or {}
        print("=" * 72)
        print(
            f"[{pos}/{len(pending_indices)}] {cid} | cond={row['condition']} | "
            f"det_pass={row.get('deterministic_pass')} | "
            f"sq={meta.get('signal_quality')} | src={meta.get('evidence_source')} | "
            f"HR={rec.get('heart_rate_bpm')} | RMSSD={rec.get('rmssd_ms')}"
        )
        print(f"Prompt:   {rec.get('transcript') or '(none)'}")
        print(f"Response: {rec.get('llm_response') or '(empty)'}")
        print("Draft:")
        for field in JUDGEMENT_FIELDS:
            short = next((k for k, v in _SHORTCUTS.items() if v == field), field)
            print(f"  {short:5s} ({field}): {row[field]}")

        while True:
            cmd = input("\nAction [Enter/y/k=val/e/s/q]: ").strip()
            if cmd in ("", "y", "Y"):
                row["human_confirmed"] = "yes"
                _save_rows(csv_path, fieldnames, rows)
                break
            if cmd.lower() == "s":
                break
            if cmd.lower() == "q":
                print("Saved progress and exiting.")
                return
            if cmd.lower() == "e":
                for field in JUDGEMENT_FIELDS:
                    val = input(f"  {field} [{row[field]}]: ").strip().lower()
                    if val:
                        if val not in ALLOWED_VALUES:
                            print(f"    Invalid {val!r}; keeping {row[field]!r}")
                        else:
                            row[field] = val
                row["human_confirmed"] = "yes"
                _save_rows(csv_path, fieldnames, rows)
                break
            if "=" in cmd:
                ok = True
                for part in cmd.split(","):
                    if "=" not in part:
                        ok = False
                        break
                    k, v = [x.strip() for x in part.split("=", 1)]
                    field = _SHORTCUTS.get(k, k)
                    if field not in JUDGEMENT_FIELDS or v not in ALLOWED_VALUES:
                        print(f"  Invalid edit {part!r}; allowed values: {sorted(ALLOWED_VALUES)}")
                        ok = False
                        break
                    row[field] = v
                if ok:
                    row["human_confirmed"] = "yes"
                    _save_rows(csv_path, fieldnames, rows)
                    break
                continue
            print("  Unknown command.")


if __name__ == "__main__":
    main()
