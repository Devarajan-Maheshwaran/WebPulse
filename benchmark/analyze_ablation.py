"""Summarize measured WebPulse interaction logs by recorded ablation label.

Token counts are reported as usage units, not USD. A pricing table and
provider billing data are required for a defensible monetary cost estimate.
"""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean


def load_review_labels(path):
    labels = {}
    if path is None:
        return labels
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (row["session_id"], int(row["turn_index"]))
            labels[key] = row
    return labels


def percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * p
    low = math.floor(index)
    high = math.ceil(index)
    if low == high:
        return ordered[low]
    return ordered[low] * (high - index) + ordered[high] * (index - low)


def collect_records(session_dir, review_labels=None):
    review_labels = review_labels or {}
    rows = []
    for path in sorted(Path(session_dir).glob("*.json")):
        with path.open("r", encoding="utf-8") as handle:
            session = json.load(handle)
        session_id = str(session.get("session_id", path.stem))
        for turn_index, record in enumerate(session.get("records", []), start=1):
            metadata = record.get("interaction_metadata") or {}
            usage = metadata.get("usage_delta_since_previous_log") or {}
            review = review_labels.get((session_id, turn_index), {})
            rows.append({
                "session_id": session_id,
                "turn_index": turn_index,
                "variant": metadata.get("variant", "unlabeled"),
                "context_policy": metadata.get("context_policy"),
                "skill_mode": metadata.get("skill_mode"),
                "scenario_id": metadata.get("scenario_id", session.get("experiment_metadata", {}).get("scenario_id")),
                "repetition": metadata.get("repetition", session.get("experiment_metadata", {}).get("repetition")),
                "run_order": metadata.get("run_order", session.get("experiment_metadata", {}).get("run_order")),
                "prompt_version": metadata.get("prompt_version", session.get("experiment_metadata", {}).get("prompt_version")),
                "rppg_backend_requested": metadata.get("rppg_backend_requested", session.get("experiment_metadata", {}).get("rppg_backend")),
                "rppg_backend_actual": metadata.get("rppg_backend_actual"),
                "selected_skill": metadata.get("selected_skill"),
                "selected_skill_source": metadata.get("selected_skill_source"),
                "intent_skill_update_missed": _bool_or_none(metadata.get("intent_skill_update_missed")),
                "detected_skill_after_response_started": metadata.get("detected_skill_after_response_started"),
                "context_messages_sent": metadata.get("context_messages_sent"),
                "context_payload_bytes": metadata.get("context_payload_bytes"),
                "first_audio_ms": metadata.get("first_audio_after_local_vad_ms"),
                "prompt_tokens": usage.get("promptTokenCount"),
                "response_tokens": usage.get("responseTokenCount"),
                "total_tokens": usage.get("totalTokenCount"),
                "cached_tokens": usage.get("cachedContentTokenCount"),
                "success": _bool_or_none(review.get("success")),
                "unsupported_claim": _bool_or_none(review.get("unsupported_claim")),
                "correct_abstention": _bool_or_none(review.get("correct_abstention")),
            })
    return rows


def _bool_or_none(value):
    if value is None or value == "":
        return None
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def summarize(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["variant"], []).append(row)

    results = []
    for variant, items in sorted(grouped.items()):
        def vals(key):
            return [float(r[key]) for r in items if r.get(key) is not None]

        successful = [r for r in items if r.get("success") is True]
        reviewed = [r for r in items if r.get("success") is not None]
        total_tokens = sum(vals("total_tokens")) if vals("total_tokens") else None
        prompt_tokens = sum(vals("prompt_tokens")) if vals("prompt_tokens") else None
        response_tokens = sum(vals("response_tokens")) if vals("response_tokens") else None
        cached_tokens = sum(vals("cached_tokens")) if vals("cached_tokens") else None

        results.append({
            "variant": variant,
            "interactions": len(items),
            "reviewed_interactions": len(reviewed),
            "successful_interactions": len(successful),
            "success_rate": (
                len(successful) / len(reviewed) if reviewed else None
            ),
            "context_messages_mean": mean(vals("context_messages_sent")) if vals("context_messages_sent") else None,
            "context_json_bytes_mean": mean(vals("context_payload_bytes")) if vals("context_payload_bytes") else None,
            "prompt_tokens_delta_sum": prompt_tokens,
            "response_tokens_delta_sum": response_tokens,
            "total_tokens_delta_sum": total_tokens,
            "cached_tokens_delta_sum": cached_tokens,
            "total_tokens_per_success": (
                total_tokens / len(successful)
                if total_tokens is not None and successful else None
            ),
            "first_audio_p50_ms": percentile(vals("first_audio_ms"), 0.50),
            "first_audio_p95_ms": percentile(vals("first_audio_ms"), 0.95),
            "unsupported_claim_rate": _flag_rate(items, "unsupported_claim"),
            "correct_abstention_rate": _flag_rate(items, "correct_abstention"),
        })
    return results


def _flag_rate(rows, key):
    reviewed = [row[key] for row in rows if row.get(key) is not None]
    return sum(reviewed) / len(reviewed) if reviewed else None


def write_summary(results, output_path):
    if not results:
        raise ValueError("No session records found")
    fields = list(results[0].keys())
    with Path(output_path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions", default="sessions", help="Directory of exported WebPulse JSON sessions")
    parser.add_argument("--review", default="benchmark/review_labels.csv", help="Manual reviewer labels CSV")
    parser.add_argument("--output", default="benchmark/ablation_summary.csv")
    args = parser.parse_args()

    review_path = Path(args.review)
    labels = load_review_labels(review_path) if review_path.exists() else {}
    rows = collect_records(args.sessions, labels)
    results = summarize(rows)
    write_summary(results, args.output)
    print(f"Analysed {len(rows)} interaction records across {len(results)} variants.")
    print(f"Summary written to {args.output}")
    print("Token counts are session-metadata deltas, not USD cost; cache fields may be absent.")


if __name__ == "__main__":
    main()
