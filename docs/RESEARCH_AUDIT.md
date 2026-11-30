# WebPulse research implementation audit

Branch: `research/webpulse-honest-skill-gate`

## Implemented in this branch

1. Four-state signal evidence gate: `CALIBRATING`, `WEAK_SIGNAL`,
   `UNAVAILABLE`, `GOOD`.
2. Short rPPG histories are no longer accepted as SNR=0 dB good evidence.
3. EfficientPhys and classical fallback paths suppress physiological values
   whenever evidence is insufficient, partial, stale, or poorly lit.
4. Face loss clears relevant signal history and publishes explicit
   `UNAVAILABLE` rather than reusing old readings.
5. Agent-side evidence sanitizer checks timestamps and ROI coverage again.
6. Gemini context messages carry evidence quality, reasons, and only genuine
   measurement values; absent measurements are JSON null.
7. Session logs now preserve interaction metadata, serialized context message
   bytes, first-audio-after-local-VAD latency, and Live API usage metadata
   snapshots/deltas where supplied.
8. Added skill definitions, offline candidate loading, compaction, and
   deterministic policy checks; added a conservative response red-flag filter.
9. Added an ablation log analyzer and manual review-label template.
10. Removed synthesized SDNN and default HR values from WESAD classifier
    feature construction; runtime now computes SDNN from actual pulse intervals.

## Important interpretation limits

- Unit tests of the deterministic gate establish software behavior, not that
  `-5 dB` or any other SNR threshold is physiologically optimal. Threshold
  selection requires real reference data.
- A `GOOD` label requires complete three-ROI coverage in this conservative
  implementation. This is a design choice to evaluate, not a universal rPPG
  requirement.
- The WESAD runtime classifier is inherited from the original prototype.
  The current repository does not include raw `data/WESAD` subject files.
  Its training script can generate synthetic population-reference samples if
  no raw files are found, and the current script uses a random window split.
  It therefore does not establish subject-independent generalization.
- The training extractor prioritizes chest ECG, while WebPulse runtime uses
  camera-derived BVP/PRV. Even with measured runtime SDNN, this is a modality
  and domain shift that requires a dedicated subject-independent evaluation.
- The checked-in WESAD model card's 72.17% accuracy and 0.5921 macro-F1 cannot
  be independently reproduced from the current repository snapshot. Do not
  cite these as new results of this research branch.
- Skill Gate 2 currently checks the declared policy contract. The response
  red-flag filter is a conservative heuristic and still requires human
  review. No automatic LLM skill generation from local session logs has been
  run in this branch; candidate JSONs must be synthesized from real,
  consented, local session traces.
- Gemini Live usage metadata is logged as provider-reported snapshots. Where
  cumulative, deltas are intervals between logged snapshots, not exact
  per-turn billed USD. The byte metric covers the serialized context JSON
  handed to the websocket client, not TLS/WebSocket wire overhead.
- The first-audio latency begins at local VAD detection, not the exact
  physical onset of the user's speech or cloud request dispatch.
- No CAST-Phys/WESAD/CleanerPPG held-out dataset benchmark has been run in
  this branch. Webcam, ONNX hardware, API quota, participant data, and
  reference sensors are not available in the GitHub connector environment.

## Research claim that this branch can support after local tests

The branch implements and unit-tests a reliability gate and provides
instrumentation and controls for a controlled agent ablation. It does not yet
support a claim that the full agent is cheaper, that generated skills
generalize, or that physiological accuracy improved. Those require the
recorded A/B/C/D/D1/D2/D3 runs and human-reviewed held-out responses described
in `benchmark/README.md`.
