#!/usr/bin/env bash
set -euo pipefail

# Offline reproducibility check: spends zero API credit.
PYTHON_BIN="${PYTHON_BIN:-python}"

echo "=== 1. Full deterministic test suite ==="
"$PYTHON_BIN" -m unittest discover -s tests -t .

echo "=== 2. Skill mutation gate ==="
"$PYTHON_BIN" -m agent.skill_mutations

echo "=== 3. Regenerate committed ablation SVG ==="
"$PYTHON_BIN" scripts/plot_ablation_svg.py

echo "=== 4. Dry-run all experiment schedules (zero API credit) ==="
"$PYTHON_BIN" -m benchmark.experiment_runner --schedule checkpoint1_cd --dry-run --output-dir scratch/reproduce_cd
"$PYTHON_BIN" -m benchmark.experiment_runner --schedule checkpoint2_bc --dry-run --output-dir scratch/reproduce_bc
"$PYTHON_BIN" -m benchmark.experiment_runner --schedule checkpoint3_fault --dry-run --output-dir scratch/reproduce_fault

echo "All offline reproducibility checks passed."
