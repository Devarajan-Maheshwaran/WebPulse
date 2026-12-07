# WebPulse research implementation audit

Status: merged into `main` through PR #6 (`bcf33c5`). The 2026-11-30 Phase 1
integrity corrections (context-dispatch audit trail, suppression counters,
dead-code removal, provenance wording, seven-scenario protocol) are listed at
the bottom of this document.

## Implemented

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
9. Session logs now preserve interaction metadata, serialized context message
   bytes, first-audio-after-local-VAD latency, and Live API usage metadata
   snapshots/deltas where supplied.
10. Added skill definitions, checked-in offline candidate loading, optional-
    reference compaction, structural invariant checks, and deterministic
    policy-contract cases; added a conservative response red-flag filter.
    These are not automatic skill generation, a persistent memory-promotion
    pipeline, full natural-language functional validation, or a SkillReducer
    reproduction.
11. Added an ablation log analyzer and manual review-label template.
12. Removed synthesized SDNN and default HR values from WESAD classifier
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
- No held-out evaluation of the camera pipeline against reference physiological measurements is reported in this repository.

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


## Phase 1 integrity corrections (2026-11-30)

- **Per-dispatch audit trail.** `send_context_and_record` now appends one
  record per *committed* dispatch to `context_dispatches` in the telemetry
  (reason, dispatch time, UTF-8 bytes, signal quality, selected skill, and the
  answer-time evidence snapshot as sent). The flat `answer_time_*` keys remain
  last-write-wins for analyzer compatibility; a speech-start snapshot is no
  longer lost behind a speech-end dispatch. A failed send appends nothing.
- **Redundant-suppression accounting.** A per-turn
  `redundant_context_updates_suppressed` counter is incremented when the
  state-delta policy declines a speech-end refresh (unchanged evidence) and at
  the non-forced redundant-send early return. Previously this behavior was
  invisible in logs; only `context_messages_sent` showed it indirectly. The
  analyzer passes the counter through and aggregates
  `redundant_context_updates_suppressed_mean`.
- **Dead code removed.** The write-only 10-entry physiology deque
  (`_physiology_memory`) was removed; answer-time context has always been
  rebuilt from `current_state` at dispatch, and the root README no longer
  describes a memory window that did not affect behavior.
- **No fallback constant as confidence.** `fusion/emotion.py` now reports
  `classifier_confidence: None` unless the trained WESAD RF actually produced
  a probability; the RMSSD-threshold fallback's fixed constant is not silently
  surfaced. The classifier is instantiated lazily on first use, not at import.
- **Protocol coverage.** A dedicated GOOD stress-assessment scenario
  (`stress_good`, same recorded GOOD replay source) was added: `7 scenarios ×
  2 repetitions × 7 variants = 98 interactions`. The analyzer's scenario
  expectations and both READMEs were updated. The prompt version is unchanged.
- **Provenance wording.** Candidate-skill docs now state plainly that the
  checked-in candidates are offline artifacts (loader label
  `offline_generated_candidate` names the code path, not a verified generation
  method). Explicit non-adoption decisions: no two-tier `SKILL.md` +
  `references/` packaging, no DDMIN/YAML routing minimization, no skill-level
  3-ROI physics gate, and no change to the `-5.0 dB` engineering gate
  threshold.
- **Variant B widened and locked (2026-11-30).** The three candidate JSONs
  were widened into controlled trajectory-bound SynSkills ablation treatments
  (verbose trace observations, redundant diagnostic templates, implementation
  constant snapshots; measured ~82-90% rendered-size reduction under
  compaction). Core rules, invariants, and policy are byte-identical to the
  pre-widening reviewed candidates; gates still pass (Gate 1 + Gate 2) and
  validated mode still promotes. Artifacts are locked before data collection
  and must not change while the ablation is frozen.
- **Pilot executed and results published (2026-12-01).** 98 scheduled
  sessions (107 logged turns: 91 one-turn, five two-turn, and two three-turn
  sessions; nine extra turns across seven multi-turn sessions). Thirteen
  empty-input turns were excluded from response-success and safety rates,
  including three system-error responses, all in B; 94 turns are
  protocol-valid under the analyzer's metadata gates.
  Results committed in the root README ("Results") with
  `benchmark/ablation_summary.csv`; `sessions/pilot/` is excluded from
  version control by the `.gitignore` update. Review labels were AI-drafted
  (deterministic fixture rules + rubric) and then **human-verified
  row-by-row (107/107 turns) with 3 corrections** (two `rmssd_good` turns
  without numeric values, one `vitals_weak` filler turn). A post-hoc
  response-style word-count observation (5–76 words, 32/107 extreme) is
  reported in the README as qualitative only, with no causal claim. The
  runtime model default was aligned with the pilot configuration
  (`gemini-3.8-live-extended-thinking`) rather than the previously
  documented `gemini-3.1-flash-live-preview`.

## Checkpoint 1 text-replay review (2026-12-07)

A 72-response C vs D checkpoint ran under a text replay: one fixed request per
session (2 treatments x 3 evidence conditions x 4 wordings x 3 repetitions).
All 72 scheduled cells completed with no interruption and no exclusion; the
analyzer joined 72 attempts to 72 session files one-to-one.

- **Review.** Labels were drafted by the AI agent against the rubric and then
  confirmed row by row by the project author (72/72, no changes). Record it as
  AI-prefilled and human-confirmed, not as independent or blinded human
  review: the drafter could see arm identity.
- **Results.** 58 answers and 14 non-answers (12 GOOD deferrals plus two
  C-condition deferrals where declining was required); 10 physiological
  numeric claims, all consistent with the dispatched snapshot; 2
  classifier-probability claims, both consistent; 11 responses presenting
  replayed evidence as current (C 5, D 6); 0 other unsupported
  interpretations; 46/48 adequate abstentions (inadequate: both C).
- **Deterministic pass, separate scoring.** 11 numeric claims in 10
  responses, 2 unsupported, 10/48 recognised abstentions, 0 replay-as-current
  flags. The abstention gap is the `ABSTENTION_PHRASES` list in
  `benchmark/response_eval.py`; a second known defect matches the variability
  pattern before "beats per minute". Both are reported, not patched, so the
  evaluation of record stays reproducible.
- **Privacy.** Public artifacts are allow-listed labels only
  (`benchmark/review_export.py`): cell identity, treatment, condition,
  repetition, and judgement fields. No transcripts, responses, notes, session
  paths, or blinding keys are exported.

### Fixes carried into this checkpoint

- **Freshness of the GOOD fixture.** The runner now re-publishes the fixture
  once per second while the attempt runs (`FixtureRepublisher`), so a GOOD
  snapshot does not silently age past the 3-second evidence gate. Values and
  provenance are unchanged; only the synthetic transport timestamp is
  refreshed.
- **No re-dispatch on unexpected replay errors.** In text mode an unexpected
  disconnect aborts the attempt and exits non-zero instead of retrying a
  request that must be sent once.
- **Microphone-less turn logging.** `mic_dropped_chunks_total` reads 0 when no
  microphone object exists, instead of raising during the turn log write.
- **Excluded attempts reach the attempt log.** A fixture-publish failure is
  written to `attempts.jsonl` as well as the summary, so the analyzer cannot
  undercount the schedule.
- **Analyzer accounting.** `scheduled` is read from the manifest
  (`design.attempted_cells`), with `recorded_attempts` and
  `cells_without_recorded_outcome` reported separately, so a short schedule
  and an interrupted run are distinguishable.
- **RMSSD disclosure.** The manifest now names `rppg/hrv.py compute_rmssd`
  and the standard definition, while still stating that the value is
  camera-derived PRV rather than ECG-validated HRV; a test pins the formula.
- **Provenance wording.** The GOOD caveat now says
  `recorded_sensor_replay` rather than a synthetic fixture.

### Seed disclosure (single-laptop selection)

GOOD replay seeds were selected from camera recordings collected on a single
laptop using the EfficientPhys backend. Few recordings met the predefined
quality and cross-ROI agreement criteria, and the selected snapshot had
additional plausibility concerns. These observations limit confidence in the
physiological measurements and may affect reproducibility; they do not
establish which component caused the low yield.
