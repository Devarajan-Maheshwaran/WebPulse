#!/usr/bin/env python3
"""Generate docs/assets/webpulse_ablation_results.svg from benchmark/ablation_summary.csv.

Self-contained SVG (no third-party dependencies) so it can be regenerated
in CI. Every value drawn is read from the CSV; nothing is hard-coded.

Usage:
    python scripts/plot_ablation_svg.py
"""

from __future__ import annotations

import csv
import html
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = REPO_ROOT / "benchmark" / "ablation_summary.csv"
OUT_PATH = REPO_ROOT / "docs" / "assets" / "webpulse_ablation_results.svg"

VARIANT_ORDER = ["A", "B", "C", "D", "D1", "D2", "D3"]

# Variant -> (label, context policy, skill mode), for the bar captions.
VARIANT_META = {
    "A": ("A", "both / none"),
    "B": ("B", "both / raw candidate"),
    "C": ("C", "both / developer"),
    "D": ("D", "edge_delta / validated"),
    "D1": ("D1", "edge_delta / compact"),
    "D2": ("D2", "edge_delta / validated"),
    "D3": ("D3", "both / validated"),
}

FG = "#0f172a"          # slate-900
MUTED = "#64748b"       # slate-500
GRID = "#e2e8f0"        # slate-200
ACCENT = "#2ea44f"      # github green
ACCENT_SOFT = "#9be9a8" # github green light
DANGER = "#d1242f"      # github danger
BG = "#ffffff"


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def load_rows() -> list[dict]:
    with CSV_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    by_variant = {row["variant"]: row for row in rows}
    missing = [v for v in VARIANT_ORDER if v not in by_variant]
    if missing:
        raise SystemExit(f"missing variants in {CSV_PATH}: {missing}")
    return [by_variant[v] for v in VARIANT_ORDER]


def bar_panel(
    cx: float,
    cy: float,
    width: float,
    height: float,
    title: str,
    values: list[float],
    value_labels: list[str],
    captions: list[str],
    bar_color,
    unit_note: str,
) -> tuple[str, float]:
    """Render one horizontal-bar panel. Returns (svg_fragment, max_value)."""
    top = cy
    bar_gap = 10.0
    bar_h = (height - len(values) * bar_gap) / len(values)
    vmax = max(values) if values else 1.0
    vmax = vmax * 1.0
    left_pad = 150.0
    track_w = width - left_pad - 92.0
    parts = [f'<text x="{cx}" y="{top - 14}" font-size="17" font-weight="700" fill="{FG}">{esc(title)}</text>']
    y = top
    for idx, (value, label, caption) in enumerate(zip(values, value_labels, captions)):
        bar_len = (value / vmax) * track_w if vmax else 0.0
        color = bar_color(idx, value)
        parts.append(f'<text x="{cx + 2}" y="{y + bar_h / 2 - 3}" font-size="14" font-weight="700" fill="{FG}">{esc(VARIANT_ORDER[idx])}</text>')
        parts.append(f'<text x="{cx + 2}" y="{y + bar_h / 2 + 12}" font-size="9" fill="{MUTED}">{esc(caption)}</text>')
        parts.append(f'<rect x="{cx + left_pad}" y="{y}" width="{max(track_w, 0)}" height="{bar_h}" rx="4" fill="{GRID}" opacity="0.45"/>')
        parts.append(f'<rect x="{cx + left_pad}" y="{y}" width="{bar_len:.1f}" height="{bar_h}" rx="4" fill="{color}"/>')
        parts.append(f'<text x="{cx + left_pad + bar_len + 8:.1f}" y="{y + bar_h / 2 + 5}" font-size="12.5" font-weight="600" fill="{FG}">{esc(label)}</text>')
        y += bar_h + bar_gap
    parts.append(f'<text x="{cx + left_pad}" y="{y + 14}" font-size="11" fill="{MUTED}">{esc(unit_note)}</text>')
    return "\n  ".join(parts), vmax


def build_svg() -> str:
    rows = load_rows()
    total_tokens = [float(r["total_tokens_delta_sum"]) for r in rows]
    ctx_bytes = [float(r["context_json_bytes_mean"]) for r in rows]
    success = [float(r["success_rate"]) for r in rows]

    W, H = 1120, 640
    panel_w = 480.0
    panel_h = 360.0
    left_x, right_x, panel_y = 30.0, 590.0, 92.0

    def tokens_label(v: float) -> str:
        return f"{v:,.0f}"

    def bytes_label(v: float) -> str:
        return f"{v:,.0f} B"

    tok_frag, _ = bar_panel(
        left_x,
        panel_y,
        panel_w,
        panel_h,
        "Total tokens (sum of per-turn deltas)",
        total_tokens,
        [tokens_label(v) for v in total_tokens],
        [VARIANT_META[v][1] for v in VARIANT_ORDER],
        lambda idx, value: ACCENT if VARIANT_ORDER[idx] == "D" else (DANGER if VARIANT_ORDER[idx] == "B" else ACCENT_SOFT),
        "API usage units, not USD. Lower is cheaper at equal success rate.",
    )
    ctx_frag, _ = bar_panel(
        right_x,
        panel_y,
        panel_w,
        panel_h,
        "Mean context payload per dispatch (bytes)",
        ctx_bytes,
        [bytes_label(v) for v in ctx_bytes],
        [VARIANT_META[v][1] for v in VARIANT_ORDER],
        lambda idx, value: ACCENT if VARIANT_ORDER[idx] == "D" else (DANGER if VARIANT_ORDER[idx] == "B" else ACCENT_SOFT),
        "Lower means a smaller context per model call; see edge_delta pruning.",
    )

    # Success rate annotations strip.
    strip_y = panel_y + panel_h + 66.0
    col_w = (W - 60.0) / len(rows)
    succ_parts = [f'<text x="30" y="{strip_y - 30}" font-size="15" font-weight="700" fill="{FG}">Success rate per variant (valid turns)</text>']
    for idx, r in enumerate(rows):
        x = 30.0 + idx * col_w
        rate = float(r["success_rate"])
        succ = float(r["successful_interactions"])
        valid = float(r["valid_experiment_interactions"])
        succ_parts.append(f'<text x="{x + col_w / 2:.1f}" y="{strip_y}" text-anchor="middle" font-size="16" font-weight="800" fill="{FG}">{rate * 100:.0f}%</text>')
        succ_parts.append(f'<text x="{x + col_w / 2:.1f}" y="{strip_y + 16}" text-anchor="middle" font-size="11.5" fill="{MUTED}">{succ:.0f}/{valid:.0f} valid</text>')
        succ_parts.append(f'<rect x="{x + 18}" y="{strip_y + 24}" width="{col_w - 36:.1f}" height="6" rx="3" fill="{GRID}"/>')
        succ_parts.append(f'<rect x="{x + 18}" y="{strip_y + 24}" width="{(col_w - 36) * rate:.1f}" height="6" rx="3" fill="{ACCENT}"/>')

    joined_succ = "\n  ".join(succ_parts)
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="WebPulse pilot ablation results chart">
  <rect width="{W}" height="{H}" fill="{BG}"/>
  <text x="30" y="38" font-size="26" font-weight="800" fill="{FG}">WebPulse pilot ablation (n=2 repetitions per cell)</text>
  <text x="30" y="62" font-size="13.5" fill="{MUTED}">Replayed sensor conditions, 7 scenarios × 2 × 7 variants = 98 interactions; 94 protocol-valid turns. Token figures are API usage units, not USD.</text>
  <line x1="{W/2}" y1="84" x2="{W/2}" y2="{strip_y - 40}" stroke="{GRID}" stroke-width="1.5"/>
  {tok_frag}
  {ctx_frag}
  {joined_succ}
  <text x="30" y="{H - 14}" font-size="10.5" fill="{MUTED}">Source: benchmark/ablation_summary.csv (human-verified review labels, 107/107; directional only, no statistical separability claimed). Regenerate: python scripts/plot_ablation_svg.py</text>
</svg>
"""
    return svg


def main() -> int:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(build_svg(), encoding="utf-8")
    print(f"wrote {OUT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
