# Offline skill candidates

This directory stores candidate skills synthesized from **real, consented WebPulse session traces**.
No candidate is generated automatically from a live conversation. Do not use fabricated traces.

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
- `developer`: human-authored skill, no compaction (C)
- `validated`: Gate 1 + policy-contract Gate 2 + compaction (D)
- `candidate_compact`: compaction without validation (D1)
- `candidate_validated`: validation without compaction (D2)

D3 is `validated` with `WEBPULSE_CONTEXT_POLICY=both`; D uses `edge_delta`.

**Important:** Gate 2 currently checks declared policy behaviour on deterministic scenarios. The separate `evaluate_response_text` helper flags high-risk response patterns, but cannot prove semantic safety. Preserve actual response transcripts and require human review on held-out cases before claiming a model-behaviour improvement.

## Candidate-generation prompt

Use only real local session logs that you are permitted to analyse. Never include raw video, raw audio, API keys, or personal identifiers.

> Read the selected WebPulse session JSON logs. Synthesize one reusable candidate for each of the three skill types above. Separate observed failures from assumptions. Keep core rules short and optional references separate. Preserve all three required invariants exactly. Do not invent observations or claim validation. Write the candidates to the filenames listed above and include a short source-trace summary without transcripts or identifying information. Do not modify runtime code.
