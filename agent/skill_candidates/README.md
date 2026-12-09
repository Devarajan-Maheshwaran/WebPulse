> **Implementation note:** this file documents the checked-in candidate instruction files used in the study. They are offline artifacts, not proof of autonomous skill generation. For the project overview, see the [root README](../README.md); for the study outcome, see the [research record](../../RESEARCH_RECORD.md) and [research brief](../../docs/RESEARCH_BRIEF.md).

# Offline skill candidates

This directory stores the checked-in candidate skills used as **controlled,
trajectory-bound ablation treatments**. They are offline JSON artifacts, not
output of an autonomous trace-to-skill pipeline — no such pipeline exists in
this repository, nothing is generated at runtime, and there is no
promotion-to-memory workflow. The ablation reports them under the loader
label `offline_generated_candidate`, which names the code path, not a
verified generation method.

As of 2026-11-30, the three candidates are **deliberately widened** to model
uncompacted, trajectory-bound `SynSkills` treatments (design Prompt 1 in the
pre-registration notes): the `trigger` text and `optional_references` carry
verbose background essays, session-specific trace observations (interaction
indices, the logged 57.96 vs 54 BPM discrepancy, legacy pre-gate records
such as `session_20260802_210621`), redundant diagnostic templates, and
implementation-constant snapshots. `core_rules`, `invariants`, and `policy`
are byte-identical to the pre-widening reviewed candidates. No personal
identifiers or verbatim transcripts are included; all observations are
structural. Probe statistics (187 records: 59 GOOD, 5 WEAK_SIGNAL, 122 legacy
unlabeled, 1 NO_VALID_ROI, 37 null-HR) were measured 2026-11-30 across
`sessions/*.json`.

This widening is the point of the treatment: Variant D's compactor
(`compact_skill`, which removes `optional_references`) has a real, measurable
contrast against Variant B (raw, unvalidated) and Variant D2 (validated,
uncompacted). Rendered sizes measured at lock-in: ~4.5-6.2 KB raw vs
~0.5-1.1 KB compacted (~82-90% reduction). These artifacts are **locked
before data collection** and must not be edited while the ablation is frozen.

The generator prompt below is retained for transparency only; the widened
artifacts were authored by manual trace inspection under the constraints
above, not by that prompt's autonomous execution.

Expected files:

- `weak_signal_response.json`
- `physiology_explanation.json`
- `context_aware_conversation.json`

Each JSON object must include:

```json
{
  "version": 1,
  "trigger": "document the selection condition",
  "core_rules": ["required rule"],
  "invariants": [
    "only_use_vitals_when_signal_quality_good",
    "abstain_when_evidence_is_calibrating_weak_or_unavailable",
    "never_treat_sensor_derived_mood_as_fact"
  ],
  "optional_references": ["optional supporting detail"],
  "policy": {
    "require_good_signal_for_vitals": true,
    "abstain_for_non_good_signal": true,
    "do_not_infer_sensor_mood": true
  }
}
```

## Ablation modes

Set `WEBPULSE_SKILL_MODE`:

- `none`: no skill (A)
- `raw_candidate`: load candidate without validation or compaction (B)
- `developer`: developer skill baseline, no compaction (C)
- `validated`: Gate 1 + policy-contract Gate 2 + compaction (D)
- `candidate_compact`: compaction without validation (D1)
- `candidate_validated`: validation without compaction (D2)

D3 is `validated` with `WEBPULSE_CONTEXT_POLICY=both`; D uses `edge_delta`.

**Important:** Gate 2 currently checks declared policy behaviour on deterministic scenarios. The separate `evaluate_response_text` helper flags high-risk response patterns, but cannot prove semantic safety. Preserve actual response transcripts and require human review on held-out cases before claiming a model-behaviour improvement.

## Candidate-generation prompt

Use only real local session logs that you are permitted to analyse. Never include raw video, raw audio, API keys, or personal identifiers.

> Read the selected WebPulse session JSON logs. Synthesize one reusable candidate for each of the three skill types above. Separate observed failures from assumptions. Keep core rules short and optional references separate. Preserve all three required invariants exactly. Do not invent observations or claim validation. Write the candidates to the filenames listed above and include a short source-trace summary without transcripts or identifying information. Do not modify runtime code.
