# WebPulse — Agent Guide

See [`.cursorrules`](.cursorrules) for the full layout and temporary-script policy. Quick summary for agents:

- Live entry points: `app.py`, `live_emotion_agent.py`, `state_broker.py`.
- Live packages: `agent/`, `audio/`, `fusion/`, `logging_/`, `rppg/`.
- Formal tests: `tests/` only (`python -m unittest discover -s tests -t .`). Never create `test_*.py` at the repo root.
- Research/experiments: `benchmark/`, `scripts/`, `experiments/`. Nothing there may be imported by live code.
- Throwaway verification scripts: `scratch/` only (gitignored); delete after use, never commit.
- Pilot ablation numbers are directional (n=2 per cell) — keep claims hedged.
- `sessions/` artifacts are never committed.

If you believe a rule must be broken, ask first.
