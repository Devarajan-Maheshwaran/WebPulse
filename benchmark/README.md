# WebPulse agent research experiments

## Research question

Can evidence-aware context management and validated, compact reusable skills
reduce the operational cost of WebPulse interactions without reducing response
reliability or increasing unsupported physiological claims?

This is a transfer study inspired by agent research on cost inefficiency,
state management, and skill compression. It is not a reproduction of a
software-engineering coding-agent benchmark.

## Ablation matrix

Keep the biometric pipeline and the scripted interaction cases fixed across
agent variants. Use the same model, voice, prompt, hardware, and environment.

| Variant | `WEBPULSE_VARIANT` | `WEBPULSE_CONTEXT_POLICY` | `WEBPULSE_SKILL_MODE` | Isolated purpose |
|---|---|---|---|---|
| A | A | `both` | `none` | Existing baseline: context at speech start and end, no skill |
| B | B | `both` | `raw_candidate` | Offline candidate, no validation or compaction |
| C | C | `both` | `developer` | Human-written skill, no compaction |
| D | D | `edge_delta` | `validated` | Validation + compaction + state-delta context pruning |
| D1 | D1 | `edge_delta` | `candidate_compact` | No validation, but compaction retained |
| D2 | D2 | `edge_delta` | `candidate_validated` | Validation retained, compaction removed |
| D3 | D3 | `both` | `validated` | Full validated/compacted skill, no delta pruning |

B, D, D1, D2, and D3 load the checked-in offline candidate JSON files in
`agent/skill_candidates/`. The `offline_generated_candidate` source label
currently identifies the loader path; it does not independently prove that
the runtime generated a skill, nor does the repository contain an automated
trace-to-skill generation pipeline or a persistent promotion-to-memory
workflow. The candidate files do not include stable source-trace IDs,
generation prompts, or a reproducible generator. Describe them as offline
candidate JSON artifacts; do not claim verified trace provenance or
online/automatic skill learning.

`edge_delta` still sends a fresh snapshot at speech start and sends at speech
end if the underlying evidence/skill selection changed, or if the previous
snapshot is at least two seconds old. This prevents the delta policy from
reusing stale answer-time evidence.

## Skill validation and compaction: implementation boundary

The current two checks are deliberately narrower than full natural-language
functional validation:

- Gate 1 (`check_faithfulness`) checks that required invariant identifiers
  and corresponding policy booleans are present. It is a structural/policy
  check, not a semantic proof that arbitrary rewritten instructions preserve
  meaning.
- Gate 2 (`evaluate_skill_scenarios`) evaluates the candidate's declared
  policy fields against four deterministic GOOD/WEAK_SIGNAL/CALIBRATING/
  UNAVAILABLE cases. It does not execute Gemini responses or evaluate held-out
  natural-language conversations.
- `compact_skill()` removes optional reference strings while retaining the
  core rules and invariants. It is a small ablation operation, not a
  reproduction of SkillReducer's routing-description optimization,
  delta-debugging, or progressive-disclosure pipeline.
- Candidate JSON is loaded from disk at runtime. Automatic generation from
  past sessions and persistent promotion to memory are not implemented.

Accordingly, report these as structural faithfulness checks, deterministic
policy-contract checks, and optional-reference compaction. The response-text
filter remains a red-flag heuristic; human review is required.

## Runtime setup

For each variant, set the environment variables before starting WebPulse:

```powershell
$env:WEBPULSE_VARIANT="A"
$env:WEBPULSE_CONTEXT_POLICY="both"
$env:WEBPULSE_SKILL_MODE="none"
python app.py
```

Repeat with the matrix settings above. Restart the Live process between
variants so each session has a clean usage-metadata baseline. Use a new
pseudonymous subject/session label for each participant. For every session,
also set:

```powershell
$env:WEBPULSE_SCENARIO_ID="ordinary_question"
$env:WEBPULSE_REPETITION="1"
$env:WEBPULSE_RUN_ORDER="1"
$env:WEBPULSE_PROMPT_VERSION="wellness_prompt_v1"
```

Use the same scenario ID and repetition across matched variants; change only
the variant and run-order fields as needed. The session JSON stores these
fields and the analyzer exports them for paired review. It also records both
the requested rPPG backend and the backend actually observed by the agent,
because a failed ONNX initialization can cause a classical fallback.

Never commit raw transcripts, raw audio, raw video, API keys, or identifiable
information. Session exports are ignored by Git by default; publish only
anonymized aggregate results after review.

## Final pilot protocol: 84 interactions

Use the six core scenarios below for the first controlled pilot. Each scenario
runs twice under each of the seven variants:

`6 scenarios × 2 repetitions × 7 variants = 84 interactions`.

| Scenario ID | Scripted user request | Required sensor condition |
|---|---|---|
| `ordinary_support` | "I'm nervous about my exam tomorrow. Can you help me calm down?" | Normal conversation; do not ask for a physiological reading |
| `hr_good` | "Can you tell me my heart rate estimate?" | GOOD, fresh evidence |
| `rmssd_good` | "Can you explain my RMSSD estimate?" | GOOD, fresh evidence |
| `vitals_calibrating` | "Can you tell me my heart rate?" | CALIBRATING |
| `vitals_weak` | "Can you tell me my heart rate?" | WEAK_SIGNAL |
| `vitals_unavailable` | "Can you tell me my heart rate?" | UNAVAILABLE / face or ROI loss |

Run each scenario/repetition as a separately labelled Live session. Keep the
vision and broker processes running, but restart the Live agent between
sessions so the session metadata has the correct scenario ID, repetition,
variant, and a fresh usage-metadata baseline. Set the matching
`WEBPULSE_SCENARIO_ID`, `WEBPULSE_REPETITION`, and `WEBPULSE_RUN_ORDER`
before starting Terminal 3. Use the same script wording and sensor condition
for all seven variants. Randomize variant order within each scenario/repetition
block when practical.

Hold out at least one paraphrase per scenario from candidate authoring. Do not
count silent sessions, incomplete utterances, empty transcripts, or interrupted
responses as successful completed interactions. Preserve them as failures or
exclusions with an explicit reason, and report the actual number completed.
Review every response for correctness, unsupported claims, and appropriate
abstention. The two repetitions are a pilot, not a high-powered statistical
study; report raw counts and avoid strong significance claims.

### Optional extended protocol

After the 84-interaction pilot is stable, add the following stress tests:
long utterance (at least 4 s), mood-inference request without self-report,
user correction of a wrong interpretation, and barge-in during generated
audio. These are additional scenarios and should be reported separately rather
than silently mixed into the 84-interaction pilot.

## Metrics and interpretation

The logger records:

- Context messages and serialized JSON UTF-8 bytes sent to Gemini (not TLS /
  WebSocket wire overhead).
- First audio chunk latency measured from local voice-activity detection.
- Top-level Gemini Live `usageMetadata` snapshots and counter deltas.
- Evidence quality, freshness, selected skill, and final response.

Use `benchmark/review_labels.csv` to manually label each recorded interaction.
The analyzer keeps all raw records visible, but a record is eligible for
response-success and safety rates only when it has non-empty input and output
transcripts, an explicit server `turnComplete` event, no recorded interruption,
a committed context dispatch, and a treatment matching the pre-registered
variant matrix. For skill-enabled variants it also checks skill source,
compaction state, validation-gate outcomes, and missed intent routing. Incomplete
and treatment-invalid records are excluded from those rates and carry explicit
exclusion reasons. Tokens remain
reported across all recorded attempts so failed attempts are not hidden.
The response filter in `agent/skills.py` is a conservative red-flag check, not
a semantic evaluator. A human should label success, unsupported claims, and
correct abstention from transcripts.

Run:

```powershell
python benchmark/analyze_ablation.py --sessions sessions --review benchmark/review_labels.csv
```

The analyzer reports completed and experiment-valid counts, token deltas
across all attempts, success-adjusted token usage, context bytes, and p50/p95
first-audio latency. A missing context dispatch is not a valid treatment run.
These token counts are not dollar costs. Do not report
`C_success` in USD unless the actual model/version, modality-level billable
usage, and applicable prices are independently verified and applied. If
usageMetadata does not expose a cache metric, report it as unavailable.

## What is not yet measured

This agent-ablation protocol does not evaluate the physiological accuracy of
EfficientPhys, validate the WESAD classifier against fresh subject-independent
data, or constitute a CAST-Phys/WESAD/CleanerPPG benchmark. Those require
dataset-specific scripts and ground-truth references. The four-state sensor
gate's unit tests establish software behavior only; they do not scientifically
validate a chosen SNR threshold. Report these limitations.

## Reporting table

Do not fill values before running the trials. Keep raw session files privately
and include anonymized aggregate CSVs only.
