# WebPulse research implementation audit

Status: merged into `main` through PR #2; Phase 1 integrity work is tracked separately until reviewed.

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
7. GOOD biometric context now carries the stress classifier method, raw label,
   model probability only for the trained WESAD RF, and the separately smoothed
   CALM/NORMAL/STRESSED stress proxy. The threshold fallback's fixed constant
   is not reported as a probability.
8. Voice-tone availability is explicit, separately timestamped, and drawn
   only from microphone chunks accepted while the user is speaking and model
   playback is idle. Missing/stale voice tone is null, not neutral.
9. Spoken task routing distinguishes HR, PRV, stress assessment, affect-signal
   assessment, self-reported emotional support, and general conversation.
7. Session logs now preserve interaction metadata, serialized context message
   bytes, first-audio-after-local-VAD latency, and Live API usage metadata
   snapshots/deltas where supplied.
8. Added skill definitions, checked-in offline candidate loading, optional-
   reference compaction, structural invariant checks, and deterministic
   policy-contract cases; added a conservative response red-flag filter.
   These are not automatic skill generation, a persistent memory-promotion
   pipeline, full natural-language functional validation, or a SkillReducer
   reproduction.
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
  Its training script refuses missing-data synthetic training unless a
  development-only opt-in is explicit; the current script uses a random window split.
  It therefore does not establish subject-independent generalization.
- The training extractor prioritizes chest ECG, while WebPulse runtime uses
  camera-derived BVP/PRV. Even with measured runtime SDNN, this is a modality
  and domain shift that requires a dedicated subject-independent evaluation.
- The checked-in WESAD model card's 72.17% accuracy and 0.5921 macro-F1 cannot
  be independently reproduced from the current repository snapshot. Do not
  cite these as new results.
- The current HR FFT estimator searches 50–120 BPM. A peak at or near 120 BPM
  is potentially boundary-limited; preserve raw and per-ROI diagnostic values
  and do not interpret the clipped estimate as ground truth.
- The SNR threshold and the GOOD label are engineering gates, not empirically
  calibrated physiological accuracy guarantees.
- Usage metadata counters can be cumulative snapshots. Their deltas should be
  described as session-counter interval deltas, not exact per-turn billing.
- Context-dispatch telemetry is committed only after the context payload is
  successfully submitted through the local WebSocket send call. This records
  successful client-side dispatch, not an explicit server acknowledgment.
- The ablation analyzer excludes incomplete or interrupted turns and turns
  without a committed context dispatch from response-success and safety rates;
  raw attempt and token totals remain visible.
- Skill Gate 2 currently checks the declared policy contract. The response
  red-flag filter is a conservative heuristic and still requires human
  review. No automatic LLM skill generation from local session logs is implemented;
  candidate JSONs need a documented provenance ledger before being described
  as trace-generated.
- Gemini Live usage metadata is logged as provider-reported snapshots. Where
  cumulative, deltas are intervals between logged snapshots, not exact
  per-turn billed USD. The byte metric covers the serialized context JSON
  handed to the websocket client, not TLS/WebSocket wire overhead.
- The first-audio latency begins at local VAD detection, not the exact
  physical onset of the user's speech or cloud request dispatch.
- No CAST-Phys/WESAD/CleanerPPG held-out dataset benchmark has been run in
  this branch. Webcam, ONNX hardware, API quota, participant data, and
  reference sensors are not available in the GitHub connector environment.

- The WESAD stress proxy is not a validated psychological stress measurement.
  The trained classifier was trained on chest-derived WESAD features, whereas
  WebPulse supplies camera-derived pulse intervals. Its output is a
  cross-modality experimental proxy. The fallback is a simple RMSSD threshold
  rule, not a trained classifier; its fixed internal constant is not a
  calibrated confidence probability.
- Voice valence is a heuristic pitch/energy score, not semantic emotion
  recognition. The new audio gate prevents Gemini playback from being added
  to the voice-analysis window, but the heuristic still requires human and
  held-out validation before claims of affect-recognition performance.
- User-reported feelings take precedence over physiological proxy labels.
  WebPulse can describe the signals independently; it must not diagnose or
  assert a person's subjective emotion from them.
- Task detection is deterministic transcript-pattern routing. Incomplete
  speech transcription can still make the intent ambiguous; late skill
  routing is logged and those skill-treatment runs are excluded by the
  experiment analyzer.

## Controlled sensor-state replay (Phase 2)

The controlled agent-ablation branch adds `benchmark/sensor_state_replay.py`.
Its GOOD input must be extracted from a completed, non-interrupted, committed
live-camera interaction containing a fresh GOOD answer-time snapshot, finite
heart-rate and RMSSD/PRV values, exact evidence timestamp, documented 3/3 ROI
coverage, and an actual non-replay backend. Replay refreshes the transport
timestamp but preserves source session/record/time/backend provenance.

CALIBRATING, WEAK_SIGNAL, and UNAVAILABLE conditions are synthetic gate
fixtures with all physiological values null. They exercise agent abstention;
they are not participant observations or sensor-model measurements. The
agent prompt explicitly identifies recorded GOOD replay values as historical
test estimates, not live readings. The analyzer checks scenario, quality,
fixture identity, source, feed mode, and replay origin.

This harness controls the input to the agent. It does not measure EfficientPhys
accuracy, re-run the original camera model, or provide ground truth. The live
camera pipeline still requires a separate local smoke test.

## Research claim the current repository can support after local tests

The branch implements and unit-tests a reliability gate and provides
instrumentation and controls for a controlled agent ablation. It does not yet
support a claim that the full agent is cheaper, that generated skills
generalize, or that physiological accuracy improved. Those require the
recorded A/B/C/D/D1/D2/D3 runs and human-reviewed held-out responses described
in `benchmark/README.md`.
