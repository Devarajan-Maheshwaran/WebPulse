"""Blinded second-rater sampling and Cohen's kappa calculation.

Prepares a shuffled, arm-blinded 30-row CSV for an independent second rater
from a human-confirmed review CSV, and computes per-label Cohen's kappa once
both raters' files are available.
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from benchmark.review_export import JUDGEMENT_FIELDS


def prepare_blinded_sample(
    confirmed_csv,
    out_csv,
    *,
    sample_size=30,
    seed=20261208,
):
    """Write a shuffled, arm-blinded sample of confirmed rows for a second rater."""
    with Path(confirmed_csv).open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    confirmed = [
        r for r in rows
        if str(r.get("human_confirmed", "yes")).strip().lower() == "yes"
    ]
    if len(confirmed) < sample_size:
        raise ValueError(
            f"Need at least {sample_size} human-confirmed rows, found {len(confirmed)}."
        )
    rng = random.Random(seed)
    sampled = rng.sample(confirmed, sample_size)
    rng.shuffle(sampled)

    fieldnames = ["sample_index", "condition", "repetition", *JUDGEMENT_FIELDS]
    out_rows = []
    for idx, row in enumerate(sampled, start=1):
        out_row = {
            "sample_index": idx,
            "condition": row["condition"],
            "repetition": row["repetition"],
        }
        for field in JUDGEMENT_FIELDS:
            out_row[field] = ""
        out_rows.append(out_row)

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(out_rows)

    # Also write a private mapping file alongside so sample_index joins back to cell_id.
    key_path = out_path.with_suffix(".key.csv")
    with key_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sample_index", "cell_id"])
        w.writeheader()
        for idx, row in enumerate(sampled, start=1):
            w.writerow({"sample_index": idx, "cell_id": row["cell_id"]})
    return len(out_rows)


def cohens_kappa(labels_a, labels_b):
    """Compute unweighted Cohen's kappa for two aligned sequences of labels."""
    if len(labels_a) != len(labels_b) or not labels_a:
        raise ValueError("Aligned non-empty sequences required.")
    n = len(labels_a)
    cats = sorted(set(labels_a) | set(labels_b))
    po = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    pe = sum(
        (sum(1 for a in labels_a if a == c) / n)
        * (sum(1 for b in labels_b if b == c) / n)
        for c in cats
    )
    if pe == 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1.0 - pe)


def score_second_rater(confirmed_csv, rater2_csv, key_csv):
    """Compute per-field Cohen's kappa between rater 1 and blinded rater 2."""
    with Path(confirmed_csv).open("r", encoding="utf-8", newline="") as f:
        r1_by_cell = {r["cell_id"]: r for r in csv.DictReader(f)}
    with Path(key_csv).open("r", encoding="utf-8", newline="") as f:
        cell_by_idx = {r["sample_index"]: r["cell_id"] for r in csv.DictReader(f)}
    with Path(rater2_csv).open("r", encoding="utf-8", newline="") as f:
        r2_rows = list(csv.DictReader(f))

    results = {}
    for field in JUDGEMENT_FIELDS:
        a_vals, b_vals = [], []
        for r2 in r2_rows:
            cid = cell_by_idx[r2["sample_index"]]
            a_vals.append(r1_by_cell[cid][field])
            b_vals.append(r2[field])
        results[field] = {
            "n": len(a_vals),
            "agreement": sum(1 for a, b in zip(a_vals, b_vals) if a == b) / len(a_vals),
            "cohens_kappa": cohens_kappa(a_vals, b_vals),
        }
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--confirmed", required=True)
    prep.add_argument("--out", required=True)
    prep.add_argument("--n", type=int, default=30)
    prep.add_argument("--seed", type=int, default=20261208)

    score = sub.add_parser("score")
    score.add_argument("--confirmed", required=True)
    score.add_argument("--rater2", required=True)
    score.add_argument("--key", required=True)
    args = parser.parse_args(argv)

    if args.cmd == "prepare":
        count = prepare_blinded_sample(args.confirmed, args.out, sample_size=args.n, seed=args.seed)
        print(f"Wrote {count} blinded rows to {args.out}")
    else:
        import json
        print(json.dumps(score_second_rater(args.confirmed, args.rater2, args.key), indent=2))


if __name__ == "__main__":
    main()
