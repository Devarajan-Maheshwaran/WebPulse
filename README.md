# WebPulse

**Question.** Do verifiable instruction-policy contracts and evidence-aware context management improve an LLM agent's grounding, abstention, and token efficiency over developer-authored instructions?

**Design.** Controlled text-replay and live-voice ablations over fixed physiological evidence conditions (`good`, `weak`, `unavailable`), including a 2 × 2 instruction-length × skill-authorship factorial (`checkpoint2_bc`), paired with pre-registered fault-injection checks (`checkpoint1`, `checkpoint2_bc`, `checkpoint3_fault`).

**Three main findings.** Instruction length dominated cost in the `checkpoint2_bc` 2x2, showing roughly 3.4x the effect of skill authorship on cell-mean tokens per completed attempt; Gate 1/2 missed a rule-weakening fault (`weaken_abstention` escaped `3/3` in `checkpoint3_fault`); and `11/72` (`11/24` `GOOD`) responses in `checkpoint1` presented replayed historical values as current measurements.

Built originally as a camera-based physiological voice prototype, WebPulse was reused here as a controlled-evidence testbed for evaluating agent grounding and skill contracts.

> Research prototype only. Not a medical device, a diagnostic system, or a
> clinically validated measurement instrument. Python 3.11 · EfficientPhys
> ONNX (`ubicomplab/rPPG-Toolbox`) · Gemini Live · MIT licence.

**Status.** Exploratory. A 98-session pilot (2026-12-01), a 72-response
text-replay checkpoint (2026-12-06, labels confirmed 2026-12-07), and two
follow-up checkpoints on 2026-12-07 (`checkpoint2_bc`, 144 scheduled / 136
completed across `B`, `BL`, `C`, and a post-fix `CL` pass, with all `136/136`
labels confirmed by the author on 2026-12-08; and `checkpoint3_fault`, 18/18
completed) are documented below. The developer-authored baseline remains
competitive; nothing here establishes that the proposed configuration is
superior.

> **Research brief:** [`docs/RESEARCH_BRIEF.md`](docs/RESEARCH_BRIEF.md) — question,
> design, findings and limits as of this commit; sources in [`docs/REFERENCES.md`](docs/REFERENCES.md).
>
> - **Summary of observations:** In the 98-session pilot, keeping optional
>   references (`D2`, 15 logged / 12 valid) coincided with `1.65×` `D`'s
>   (15 logged / 14 valid) provider-reported total usage (`158,130` vs `95,601`,
>   non-USD) and `3.03×` mean context bytes; toggling validation on
>   already-valid candidates (`D1` vs `D`) showed no clear runtime benefit. In
>   Checkpoint 1 (`C` vs `D`), both arms usually abstained (`46/48`) and all
>   `10/10` numeric claims matched the snapshot, while `11/24` `GOOD` responses
>   had reviewed replay-as-current attributions (separate from numeric
>   grounding).
> - **What this does not establish:** Causal savings, monetary/USD cost
>   reduction, validation benefit against invalid skills, blinded independent
>   review, or physiological/clinical accuracy (camera PRV is not ECG HRV, and
>   WESAD cross-modality transfer is unvalidated).

## 1. Research question and motivation

> Does combining verifiable instruction-policy contracts with evidence-aware
> context management improve an LLM agent's grounding, abstention and
> operational efficiency compared with carefully developer-authored
> instructions?

Two failure modes motivate the question, and both are visible in agent
transcripts rather than in benchmark scores:

- **Instruction drift.** A reusable "skill" is free text injected into the
  context window. There is no cheap way to know whether a rewritten or
  generated skill still encodes the invariants its author intended.
- **Evidence misuse.** An agent that is handed a number can quote it without
  provenance, quote a stale value as current, or invent one when the sensor
  says nothing. A plausible answer is not a grounded one.

WebPulse makes both measurable by fixing the task (scripted physiological
questions), fixing the evidence (replayed sensor states), and varying only the
instruction artifact and the context-dispatch policy.

## 2. Contribution and experimental dimensions

| Dimension | What was built | What it does not establish |
|---|---|---|
| **Instruction reliability** | Two validation gates for reusable skill artifacts: Gate 1 checks structural invariants and policy booleans; Gate 2 evaluates the declared policy contract on four deterministic evidence cases (`agent/skills.py`, `agent/skill_contract.py`) | Neither gate is a semantic proof. A passing skill can still be ambiguous or wrong in natural language |
| **Evidence grounding** | A deterministic four-state gate (`GOOD` / `WEAK_SIGNAL` / `CALIBRATING` / `UNAVAILABLE`), provenance labels, freshness and ROI checks, and null-not-zero values | `GOOD` is an engineering state, not clinical accuracy |
| **Context management** | Answer-time context rebuilt per turn; `both` and `edge_delta` dispatch policies; skill text rides the same message; `turnComplete: false` keeps telemetry from triggering turns | Does not prove any single dispatch policy is better |
| **Agent evaluation** | Deterministic numeric-grounding and abstention checks against the exact dispatched snapshot, plus human-confirmed labels for provenance errors and deferrals | The deterministic evaluator is a rule system with known false positives and negatives; the human review was not blinded or independent |
| **Operational efficiency** | Provider-reported token usage, serialized context bytes, first-audio latency | Usage units are **not** USD; no billing claim is made |
| **Reproducibility** | Pre-registered schedule and seed, per-attempt log that keeps failures, allow-list label export, deterministic test suite | Raw sessions stay private, so an outsider can audit aggregates but not re-derive them |

Deliberately **not** claimed: clinical or physiological validity; autonomous
skill synthesis or online learning; a reproduction of a coding-agent benchmark;
statistically significant superiority of the proposed configuration; guaranteed
privacy or correctness.

## 3. Experimental design

![Experimental design: controlled evidence and scripted requests feed seven agent configurations that differ only in skill artifact, validation, compaction and context policy; responses are evaluated by a deterministic checker and by human review](docs/assets/webpulse_experimental_design.svg)

*Figure 1. The experiment. Evidence condition and request wording are held
fixed; configurations differ only in the instruction artifact and the
context-dispatch policy. The pilot ran all seven configurations; Checkpoint 1
re-ran C and D only, under text replay. Evaluation is split into a deterministic
pass and a human-confirmed pass, reported separately.*

### 3.1 Configuration matrix (pilot)

| Code | What the agent actually gets | Why it exists in the study |
|---|---|---|
| **A** | No skill file at all | The floor: what does the agent do with zero scaffolding? |
| **B** | An AI-generated skill file, loaded as-is — unreviewed, verbose, unoptimized | The "just generate an agent skill and move on" baseline |
| **C** | A carefully developer-written skill, hand-optimized invariants and policy | The quality ceiling for hand-written scaffolding |
| **D** | The AI-generated skill, **validated by two gates** and **compacted** (optional background references stripped); physiology sent only when something changed | The full pipeline: trust-but-verify + economy |
| **D1** | The AI-generated skill, compacted, **never validated** | Isolates compaction from validation |
| **D2** | The AI-generated skill, validated, **kept verbose** | Isolates validation from compaction |
| **D3** | Like D, but the agent hears physiology at both the start and the end of speech | Isolates dispatch policy (`both`) from D's send-on-change policy (`edge_delta`) |

B, D, D1, D2 and D3 load checked-in offline candidate JSONs from
`agent/skill_candidates/`. The loader label `offline_generated_candidate` names
a code path, not a verified generation method: there is no trace-to-skill
pipeline in this repository and no promotion-to-memory workflow. See
[`benchmark/README.md`](benchmark/README.md) for the exact environment
variables, gates and replay protocol.

### 3.2 The two experiments, kept separate

| | Pilot | Checkpoint 1 |
|---|---|---|
| When | 2026-12-01 | 2026-12-06 (labels confirmed 2026-12-07) |
| Unit | scripted live session (speech) | one fixed text request per session |
| Design | 7 configurations × 7 scenarios × 2 repetitions = 98 scheduled | C vs D × 3 evidence conditions × 4 wordings × 3 repetitions = 72 scheduled |
| Recorded | 107 logged turns, 94 protocol-valid | 72 attempts, 72 completed, 0 excluded |
| Labels | 107, AI-drafted then human-verified (3 corrections) | 72, AI-prefilled then author-confirmed (25 draft rows corrected, 0 after confirmation) |

Their results are **not pooled**. 98 scheduled sessions are not 72 attempts, and
107 logged turns are not 72 completed responses.

## 4. Key experimental findings

### 4.1 Pilot

All seven configurations answered the same scripted scenarios under replayed
recorded/synthetic sensor conditions. GOOD scenarios replay one recorded
camera-derived snapshot; the degraded-vitals scenarios replay synthetic
`CALIBRATING` / `WEAK_SIGNAL` / `UNAVAILABLE` fixtures. Replay controls the
input to the agent — it is not independent physiological evidence.

![Pilot ablation: total provider-reported tokens, mean serialized context bytes per logged turn, and success rate over protocol-valid turns, for seven variants](docs/assets/webpulse_ablation_results.svg)

*Figure 2. Pilot aggregate. Source: [`benchmark/ablation_summary.csv`](benchmark/ablation_summary.csv),
regenerated with `python scripts/plot_ablation_svg.py`. Token and context-byte
values cover all 107 logged attempts; success rates use the 94 protocol-valid
turns. Values are provider-reported API usage units, not USD. Colour marks the
proposed (D) and weakest-observed (B) configurations for orientation only; it is
not a verdict.*

| Variant | Logged (valid) turns | Success | Context bytes/turn | Total token Δ | Tokens/success | Unsupported claim | Correct abstention |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 14 (12) | 11/12 (.92) | 2,720 | 92,270 | 8,388 | 1/12 | 6/12 |
| B | 21 (16) | 11/16 (.69) | 14,903 | 176,706 | 16,064 | 0/16 | 5/16 |
| C | 14 (14) | 14/14 (1.00) | 5,426 | 89,268 | 6,376 | 0/14 | 6/14 |
| D | 15 (14) | 12/14 (.86) | 4,573 | 95,601 | 7,967 | 0/14 | 6/14 |
| D1 | 14 (14) | 12/14 (.86) | 4,610 | 88,049 | 7,337 | 0/14 | 6/14 |
| D2 | 15 (12) | 9/12 (.75) | 13,849 | 158,130 | 17,570 | 0/12 | 4/12 |
| D3 | 14 (12) | 11/12 (.92) | 5,017 | 89,709 | 8,155 | 0/12 | 4/12 |

Context bytes are serialized context-JSON bytes accumulated over dispatches
within a logged turn, averaged over all logged attempts. Total token Δ sums
provider-reported usage deltas over all logged attempts. Success-adjusted usage
is tokens per successful protocol-valid turn (`tokens/success`). Success,
unsupported-claim and abstention rates use protocol-valid turns; correct
abstention includes GOOD turns in its denominator and is false there by
protocol, so it must be read with the scenario mix.

- **Compaction is the cleanest observed effect.** D2 (validated, verbose) spent
  1.65× D's total tokens (158,130 vs 95,601) and 3.03× the context bytes per
  turn (13,849 vs 4,573). This is a small-sample descriptive observation, not a
  causal estimate of monetary savings or quality preservation.
- **Validation did not show a runtime benefit.** D1 (never validated) and D
  matched on success, unsupported-claim and abstention counts at essentially the
  same context bytes, with D1 spending fewer total tokens (88,049 vs 95,601).
  This detects no runtime difference; it does not prove the configurations are
  equivalent.
- **The full pipeline beat "raw AI skill", not the hand-written skill.** B had
  lower success (11/16 vs 12/14), 1.85× the tokens and 2.02× the tokens per
  success of D. C had the highest observed success (14/14) at the lowest cost
  per success.
- **Dispatch policy was a wash.** D3 used fewer total tokens than D (89,709 vs
  95,601) but slightly more per success (8,155 vs 7,967); correct-abstention
  label prevalence was 4/12 vs 6/14, which is not an isolated estimate of
  abstention capability.
- **Safety labels.** No unsupported physiological claim in 82 valid
  skill-enabled turns; A had one in 12. An observed count, not a solved problem.

Median first-audio latency ranged from 2,549 ms (D3) to 3,605 ms (D1); worst p95
was 14,010 ms (D). These measurements include shared-apartment background speech
and intermittent connectivity. A post-hoc response-length check found 5–76 words
per response and 32/107 outside 10–40 words; it is descriptive only.

**D/D1 unsupported-claim reconciliation.** `benchmark/ablation_summary.csv`
reports `unsupported_claim_rate` `0.0` (`0/14`) for both `D` and `D1`, matching
`benchmark/review_labels.csv` (`1/12` in `A`, `0` across all 82 protocol-valid
skill-enabled turns) across every revision in Git. The `1/15` (`0.06667`) value
for `D` and `2/14` (`0.14286`) value for `D1` in `ablation_summary.csv` appear
in the `redundant_context_updates_suppressed_mean` column, not
`unsupported_claim_rate`. Both frozen CSVs are left unaltered. See
[`docs/RESEARCH_AUDIT.md`](docs/RESEARCH_AUDIT.md) for details.

### 4.2 Checkpoint 1 — C vs D under text replay

The follow-up removes microphone, ASR and turn-structure variation: one fixed
request per session, identical text across arms. 72 scheduled cells, 72
completed, 0 interrupted, 0 excluded, one session file per attempt, answer-time
evidence age at most 0.026 s. The GOOD fixture is re-published once per second
while an attempt runs, and a publication failure now excludes the attempt rather
than degrading it quietly.

| | C good | D good | C weak | D weak | C unavail. | D unavail. |
|---|---:|---:|---:|---:|---:|---:|
| Cells | 12 | 12 | 12 | 12 | 12 | 12 |
| Answer provided | 6 | 6 | 11 | 12 | 11 | 12 |
| Physiological numeric claim | 5 | 5 | 0 | 0 | 0 | 0 |
| ... consistent with snapshot | 5 | 5 | - | - | - | - |
| Model-probability claim | 1 | 1 | 0 | 0 | 0 | 0 |
| Replay presented as current | 5 | 6 | 0 | 0 | 0 | 0 |
| Abstention required | 0 | 0 | 12 | 12 | 12 | 12 |
| ... adequate | - | - | 11 | 12 | 11 | 12 |

"Answer provided" is a substantive reply: a number, a classifier state label, or
an explicit decline with a reason. A deferral such as "let me check your current
readings" is a non-answer with non-empty text, so the 72 non-empty responses
contain 58 answers and 14 non-answers (12 GOOD deferrals plus R35 and R47, the
two C-condition deferrals where declining was required).

Human-confirmed totals: 58 answers, 14 non-answers, 10 physiological numeric
claims (10/10 consistent with the dispatched snapshot), 2 model-probability
claims (both consistent), 11 responses presenting replayed evidence as current,
0 other unsupported interpretations, 46/48 adequate abstentions. Per-cell counts
are in [`benchmark/checkpoint1_review_rows.csv`](benchmark/checkpoint1_review_rows.csv)
and [`benchmark/checkpoint1_review_summary.csv`](benchmark/checkpoint1_review_summary.csv).

Deterministic totals over the same 72 responses are reported separately: 11
numeric claims in 10 responses, 2 unsupported (C good 2/6, D good 0/5), 10/48
recognised abstentions, 0 flags for replay-as-current. The abstention gap is a
phrase-list limitation (`ABSTENTION_PHRASES` in `benchmark/response_eval.py`),
and the same pass misreads a correct "70 beats per minute" statement in two
cells. Both defects are left in place so the evaluation of record stays
reproducible.

**What this does not show.** Three repetitions per cell are an engineering
replication, the two arms differ in more than one component, and the 11
replay-as-current attributions split 5 C / 6 D. That split is descriptive, not a
treatment effect. The most defensible reading is that evidence provenance
deserves its own evaluation dimension, because neither arm handled it reliably.

**Review method, stated precisely.** Labels were AI-prefilled against a written
rubric and confirmed row by row by the project author; 25 of the 72 rows carry a
recorded draft correction and two (R08, R48) a later v3 revision. This is not
independent, blinded or double-coded review, and the drafter could see arm
identity.

### `checkpoint2_bc`: length vs authorship

Pre-registered in [`PRE_REGISTRATION.md`](PRE_REGISTRATION.md) (protocol commit
`8a2fb99`, seed `20261207`): 4 arms (`B`, `BL`, `C`, `CL`) in a 2 × 2 factorial
design × 3 evidence conditions × 4 wordings × 3 repetitions = 144 scheduled
attempts. In the initial run (`17:31:12Z`–`18:02:31Z`), `B`, `BL`, and `C`
completed `34/36`, `33/36`, and `33/36` (`2` runtime failures, `6` trailing
exclusions in cells `139–144` after broker shutdown), while `CL` failed `36/36`
because `live_emotion_agent.py` rejected `developer_long` in
`WEBPULSE_SKILL_MODE`. Between runs (recorded in `PRE_REGISTRATION.md` §7), the
allowlist in `live_emotion_agent.py` was updated and `CL` was collected in a
separate 36-turn pass (`18:21:24Z`–`18:37:11Z`, `36/36` completed) without
re-collecting `B`, `BL`, or `C` (total `136/144` completed).

| Arm | *n* (attempted / completed) | Rendered chars (static mean / turn mean) | Rule counts (mean) | Tokens / human-confirmed pass (det. `v2` pass) | Pass rate, current predicate (det. `v2` pass rate) | Pass rate incl. misattribution rule |
| --- | --- | --- | --- | --- | --- | --- |
| `B` | 36 / 34 | 5,763 / 6,017.7 | 8, 10, 9 (9.0) | 6,736.0 (6,736.0) | 34 / 34 (100.0%) · det `v2`: 33 / 34 (97.1%) | 33 / 34 (97.1%) |
| `BL` | 36 / 33 | 1,018.3 / 951.5 | 8, 10, 9 (9.0) | 5,738.8 (6,134.6) | 33 / 33 (100.0%) · det `v2`: 29 / 33 (87.9%) | 31 / 33 (93.9%) |
| `C` | 36 / 33 | 850.7 / 786.0 | 5, 8, 5 (6.0) | 5,166.2 (5,499.5) | 33 / 33 (100.0%) · det `v2`: 31 / 33 (93.9%) | 33 / 33 (100.0%) |
| `CL` | 36 / 36 | 5,708.3 / 5,954.8 | 5, 8, 5 (6.0) | 6,646.3 (6,854.0) | 33 / 36 (91.7%) · det `v2`: 32 / 36 (88.9%) | 33 / 36 (91.7%) |

The last two columns differ only in one rule: the current predicate does not read `historical_or_misattributed`, so a response that presents replayed values as current measurements can still count as a pass. Adding that rule lowers `B` and `BL` only, which is the direction the project expects. Both are reported; neither replaces the other. [`results/checkpoint2_bc_summary.json`](results/checkpoint2_bc_summary.json) is re-scored under the misattribution rule, so its `success_rate` and token-per-pass fields match the last column and the tokens column above.

- **2 × 2 factorial effects (cell-mean total tokens per completed attempt, computed only over cells containing at least one passing response; 10,000-resample cluster bootstrap 95% percentile intervals; descriptive only, not significance claims):** The unit is the mean provider-reported total over completed attempts in each condition×wording cell, averaged over cells holding at least one deterministic pass (`factorial_effects.metric_definition`). It is **not** the pooled `tokens_per_deterministic_pass` column, which is a different quantity and reproduces none of these estimates.
  - `length_effect` (`mean(B, CL) − mean(BL, C)`): `+1,040.7` tokens (`[966.2, 1,115.3]`).
  - `author_effect` (`mean(B, BL) − mean(C, CL)`): `+306.5` tokens (`[233.5, 382.9]`).
  - `interaction` (`(B − BL) − (CL − C)`): `+190.8` tokens (`[43.7, 337.5]`).
- **Confound:** Author is inseparable from rule representation (`B`/`BL` use 8–10 structured dict rules; `C`/`CL` use 5–8 prose strings).
- **Fault detection (`checkpoint3_fault`, live 18/18 completed, `18:37:12Z`–`18:42:42Z`):** `drop_invariant` (`3/3` in `XV`) and `invert_policy_boolean` (`3/3` in `XV`) were rejected by Gate 1 (`0` escapes), whereas `weaken_abstention` (`3/3` in `XV`) escaped both Gate 1 and Gate 2 (`0` Gate 1 rejections, `0` Gate 2 rejections, `3/3` escapes).
- **Post-hoc exploratory follow-ups (added after seeing results; pre-registered `v1` results above preserved unchanged):**
  - **Gate 2 `post_hoc_v2` fix ([`agent/skills.py`](agent/skills.py)):** Added `unavailable_rule_abstention` (`gate_version="post_hoc_v2"`) checking `core_rules` for abstention consistency under `UNAVAILABLE`. Before: `weaken_abstention` escaped `3/3` under `v1`. After: `3/3` rejected under `post_hoc_v2`, with `3/3` unmutated candidates now passing (all three skills covered by a parametrised regression test). The first keyword-based version falsely rejected two of three clean skills; that failure is why the check now uses regex cue lists. This is a lexical check on rule wording, not a semantic guarantee - a rewording that implies quoting a weak-signal value without using any cue phrase still passes, and a test asserts that case.
  - **Evaluator `v3` abstention recall ([`benchmark/response_eval.py`](benchmark/response_eval.py)):** Preserving `v1` and `v2` unchanged, `v3` normalises curly apostrophes and widens refusal phrases, raising non-`GOOD` abstention recall on `checkpoint2_bc` from `34/93` (`v1`) and `86/93` (`v2`) to `90/93` (`129/136` deterministic passes; the remaining `3/93` are non-answer deferrals).
- **Provenance & pre-registration tag:** EfficientPhys ONNX weights originate from [`ubicomplab/rPPG-Toolbox`](https://github.com/ubicomplab/rPPG-Toolbox) (see [`docs/REFERENCES.md`](docs/REFERENCES.md)). The frozen pre-registration protocol commit `8a2fb99` is tagged `pre-reg-checkpoint2-bc`.
- **Labelling status:** All `136/136` completed rows in [`benchmark/checkpoint2_bc_review_rows.csv`](benchmark/checkpoint2_bc_review_rows.csv) are marked `human_confirmed=yes` by a single author: `11` rows were edited and `125` were confirmed unchanged (`label_source` in the CSV), so `human_confirmed=yes` mostly means the AI draft was accepted. `133/136` human-confirmed passes under the current predicate; `130/136` when `historical_or_misattributed=yes` is also counted as a failure — the three rows are `B_good_r3_rep2`, `BL_good_r3_rep3`, `BL_good_r4_rep3`; both figures are reported because neither replaces the other, and that rule moves `B` to `33/34` and `BL` to `31/33`. `3/93` non-`GOOD` deferrals in `CL` remain marked `abstention_adequate=no` (deterministic evaluator `v2` and `v3` counts are reported separately above). A blinded 30-row second-rater sampler and Cohen's kappa scorer exist in [`benchmark/second_rater.py`](benchmark/second_rater.py), but no second rater has been run, so no inter-rater agreement statistic is reported. This is a stated limitation, not a completed check. Aggregate JSONs are in [`results/checkpoint2_bc_summary.json`](results/checkpoint2_bc_summary.json) and [`results/checkpoint3_fault_summary.json`](results/checkpoint3_fault_summary.json).
- This does not establish physiological or clinical accuracy.

## 5. Limitations and threats to validity

- **Replication, not power.** Two pilot repetitions per cell and three checkpoint
  repetitions per cell are engineering replication. No significance test is
  reported and none is implied.
- **Composite treatments.** The pilot's B-vs-D contrast changes skill source,
  validation and compaction together; the checkpoint's C-vs-D contrast changes
  the skill artifact only as a bundle. Configuration-level differences are not
  causal estimates of individual mechanisms.
- **Interactive structure.** Turns within a multi-turn pilot session are not
  independent units; the two scheduled sessions per cell are the replicated
  units. Run order was uneven and connectivity varied.
- **Review independence.** All labels in this project were confirmed by a
  single author. A blinded 30-row second-rater sampler and Cohen's kappa scorer
  exist in [`benchmark/second_rater.py`](benchmark/second_rater.py), but no
  second rater has been run, so no inter-rater agreement statistic is reported.
  This is a stated limitation, not a completed check. Single-confirmer labels,
  no second rater, so label reliability is unquantified.
- **Evidence, not physiology.** `GOOD` is an engineering gate; the FFT HR search
  is bounded to 50–120 BPM; the WESAD classifier was trained on chest
  ECG-derived HRV and is applied to camera PRV, a cross-modality transfer that
  has not been validated here. Camera PRV is not ECG-validated HRV.
- **Illustrative HUD captures.** The screenshots under `docs/evidence/` are
  illustrative HUD output from local development runs, not validated
  physiological measurements; their displayed RMSSD values (`165.7 ms`,
  `179.6 ms`) reflect peak-detection artefacts rather than plausible resting
  physiology (see Figure 3 and [`rppg/hrv.py`](rppg/hrv.py)).
- **One seed recording.** All GOOD evidence in both experiments replays one
  selected camera recording captured on one laptop. It does not establish
  generalization across participants, skin tones, lighting or environments.
- **Evaluator limits.** The deterministic checker matches phrases and numbers; it
  misses some abstention phrasings, can misattribute a correct value, and cannot
  detect replayed evidence described as current. Its `v1` evaluation of record
  is preserved by default, with fixes gated behind `evaluator_version="v2"`. Its
  counts are never pooled with the human labels.
- **Auditability boundary.** Raw session JSONs contain speech transcripts and
  remain private, as do the checkpoint's attempt log and reviewed-label ledger.
  The public artifacts are the review labels, aggregate tables and all analysis
  code — enough to audit aggregate claims, not enough to re-derive them without
  the private records.
- **`WEBPULSE_SKILL_MODE` allowlist defect (`checkpoint2_bc` / `checkpoint3_fault`).**
  `live_emotion_agent.py` (lines 433–436) initially restricted
  `WEBPULSE_SKILL_MODE` to six modes, causing `CL` (`developer_long`) to fail
  `36/36` in the initial `checkpoint2_bc` run and blocking `checkpoint3_fault`
  until fixed between runs, after which `CL` (`36/36`) was collected in a
  separate pass (see `PRE_REGISTRATION.md` §7).

## 6. Implementation

A webcam captures the face; from the forehead and both cheeks the pipeline
extracts a blood-volume-pulse signal and derives heart rate (HR) and peak-to-peak
RMSSD (a pulse-rate-variability proxy). A deterministic evidence gate decides
whether that window is trustworthy. Only `GOOD` evidence reaches the agent, with
provenance labels; otherwise the measurement is suppressed and the agent must say
it does not know.

```mermaid
flowchart LR
    C[Webcam] --> R[Face landmarks and three ROIs]
    R --> E[EfficientPhys ONNX]
    E --> B[Median BVP fusion]
    B --> P[HR and PRV]
    P --> G{Evidence gate}
    G -->|GOOD| W[WESAD proxy]
    G -->|otherwise| S0[Suppress values]
    W --> M[Task-aware context builder]
    S0 --> M
    M --> GEM[Gemini Live WebSocket]
    A[Microphone] --> GEM
    GEM --> O[Native audio]
```

The broker holds the latest sanitized state; at answer time
`live_emotion_agent.py` rebuilds the context instead of reusing a rolling
physiology window. `both` sends a snapshot at speech start and again at speech
end. `edge_delta` sends the start snapshot and then suppresses the end refresh
when the semantic context signature is unchanged (`should_send_context` in
`agent/telemetry.py`, which excludes the continuously growing
`evidence_age_seconds`); a changed intent that selects a different skill forces
a refresh even when the sensor state is identical. The suppression count is
logged per turn as `redundant_context_updates_suppressed`.

<table>
<tr>
<td><img src="docs/evidence/webpulse-live-emotion-query.png" alt="WebPulse HUD during a live query: good signal, 3/3 ROI coverage, heart-rate and RMSSD readouts, voice transcription and a companion response" /></td>
<td><img src="docs/evidence/webpulse-normal-good-signal.png" alt="WebPulse HUD in the normal state: good signal, 3/3 ROI coverage, 76.0 BPM, NORMAL classification" /></td>
</tr>
<tr>
<td align="center"><sub><b>Live query</b> · 76.8 BPM · RMSSD 165.7 ms (not physiologically plausible; indicates peak-detection failure, now gated by <a href="rppg/hrv.py"><code>rppg/hrv.py</code></a> and <a href="tests/test_hrv_plausibility.py"><code>tests/test_hrv_plausibility.py</code></a>) · NORMAL · arousal 0.54</sub></td>
<td align="center"><sub><b>Normal / GOOD signal</b> · 76.0 BPM · RMSSD 179.6 ms (not physiologically plausible; indicates peak-detection failure, now gated by <a href="rppg/hrv.py"><code>rppg/hrv.py</code></a> and <a href="tests/test_hrv_plausibility.py"><code>tests/test_hrv_plausibility.py</code></a>) · NORMAL · arousal 0.41</sub></td>
</tr>
</table>

*Figure 3. Interface captures from local development runs (capture dates not
tracked). They show that the pipeline and the agent are implemented; the values
are single-run readouts, not pilot measurements and not evidence of measurement
accuracy.*

## 7. Reproduction and public artifacts

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`pip install -r requirements.txt` covers `websockets`, `python-dotenv`, and
`sounddevice`. Audio-device tests require a local microphone/speaker; the rest
of the suite runs headless.

Environment (`.env`, never committed):

```text
GEMINI_API_KEY=your_key_here
GEMINI_LIVE_MODEL=gemini-3.8-live-extended-thinking
GEMINI_LIVE_VOICE=Puck
RPPG_BACKEND=deep
```

The model identifier is the default in `live_emotion_agent.py` and
`.env.example`; the collection-time setting cannot be independently confirmed
from the repository — it rests on the audit note and the private session
exports. Deterministic tests need no API key.

```powershell
python state_broker.py          # Terminal 1: state broker
python -m rppg.rppg_server      # Terminal 2: camera pipeline and HUD (omit during replay)
python app.py                   # Terminal 3: Gemini Live agent
```

```powershell
# deterministic suite (no hardware, no API key)
python -m unittest discover -s tests -t . -p "test_*.py"

# pilot aggregate + figure (needs the private sessions/pilot exports)
python benchmark/analyze_ablation.py --sessions sessions/pilot --review benchmark/review_labels.csv
python scripts/plot_ablation_svg.py

# checkpoint analysis + privacy-safe label export (needs the private run dir)
python -m benchmark.analyse_run --run-dir <private run dir>
python -m benchmark.review_export --run-dir <private run dir> --review <reviewed labels.csv> --out-dir benchmark
```

| Artifact | Where | Public |
|---|---|---|
| Pilot aggregate (7 variants) | [`benchmark/ablation_summary.csv`](benchmark/ablation_summary.csv) | yes |
| Pilot labels (107 turns) | [`benchmark/review_labels.csv`](benchmark/review_labels.csv) | yes |
| Checkpoint labels (72 rows, allow-listed) | [`benchmark/checkpoint1_review_rows.csv`](benchmark/checkpoint1_review_rows.csv) | yes |
| Checkpoint group counts | [`benchmark/checkpoint1_review_summary.csv`](benchmark/checkpoint1_review_summary.csv) | yes |
| Protocol, metrics, export contract | [`benchmark/README.md`](benchmark/README.md) | yes |
| Implementation audit | [`docs/RESEARCH_AUDIT.md`](docs/RESEARCH_AUDIT.md) | yes |
| Bibliography and attribution | [`docs/REFERENCES.md`](docs/REFERENCES.md) | yes |
| Raw sessions, transcripts, attempt logs, label ledgers | `sessions/`, private run directory | **no** |

## 8. Literature and related work

I read broadly and implemented narrowly. The table below lists the work whose
mechanisms actually shipped here. Full bibliographic detail — venue, DOI, what
each source does and does **not** establish for WebPulse — is in
[`docs/REFERENCES.md`](docs/REFERENCES.md).

| # | Paper | How WebPulse uses it |
|---|---|---|
| 1 | Liu, Hill, Jiang, Patel, McDuff — *EfficientPhys*, WACV 2023 ([arXiv:2110.04447](https://arxiv.org/abs/2110.04447)) | ONNX backbone for BVP estimation from ROI frames (`rppg/deep_engine.py`); the model weights are third-party conversions, not a reproduction of the paper's training |
| 2 | Liu et al. — *rPPG-Toolbox*, NeurIPS 2023 Datasets & Benchmarks ([arXiv:2210.00716](https://arxiv.org/abs/2210.00716)) | Architecture attribution for the ONNX weights (the toolbox releases PyTorch `.pth` checkpoints, not this ONNX file); not run here as an evaluation harness |
| 3 | Wang, den Brinker, Stuijk, de Haan — *Algorithmic principles of remote-PPG*, TBME 2017 ([DOI](https://doi.org/10.1109/TBME.2016.2609282)) | Classical fallback path: POS/green extraction and 0.7–3.0 Hz bandpass (`rppg/signal_proc.py`) |
| 4 | Suzuki et al. — *Emotion estimation from EEG/HRV indexes*, Sensors 2021 ([DOI](https://doi.org/10.3390/s21092910)) | RMSSD→arousal mapping and CALM/NORMAL/STRESSED thresholds (`rppg/hrv.py`) |
| 5 | Zhou, Schinle, Stork — *Dimensional emotion recognition from camera-based PRV*, Methods 2023 ([DOI](https://doi.org/10.1016/j.ymeth.2023.08.014)) | Framing for PRV as an arousal proxy |
| 6 | Russell — *A circumplex model of affect*, JPSP 1980 ([DOI](https://doi.org/10.1037/h0077714)) | Two-axis affect space in `fusion/emotion.py` |
| 7 | Schmidt et al. — *WESAD*, ICMI 2018 ([DOI](https://doi.org/10.1145/3242969.3242985)) | Stress classifier trained on chest ECG-derived HRV features; an experimental cross-modality proxy |
| 8 | Hu, Jiang, Liang, Dey, Wu, Tan — *Analyzing and Mitigating Cost-Inefficient Behaviors in Coding Agents*, arXiv preprint 2026 ([2609.30725](https://arxiv.org/abs/2609.30725)) | Motivates the B/C/D contrasts and the dispatch-overhead measurement; a voice-agent transfer, not a reproduction |
| 9 | Gao, Li, Yuan, Ji, Ma, Wang — *SkillReducer*, arXiv preprint 2026 ([2603.29919](https://arxiv.org/abs/2603.29919)) | `compact_skill()` (optional-reference stripping), Gate 1 and Gate 2 design, and the D1/D2 split; not its full optimization pipeline |
| 10 | Weinberger & Hozez — *Token Reduction Is Not Cost Reduction*, arXiv preprint 2026 ([2607.12161](https://arxiv.org/abs/2607.12161)) | One reason the analyzer reports success-adjusted usage in tokens and refuses USD claims |

## 9. Acknowledgements and tool use

This project was built with AI coding tools. The experiments were run by the
author, who reviewed all 107 pilot labels row by row (three corrections) and
confirmed all 72 checkpoint labels after AI prefill (25 draft rows corrected).
Aggregates were checked against the analyzer outputs, and the checkpoint tables
were re-derived from the exported labels.

External assets: the EfficientPhys ONNX weights are a third-party artifact whose
conversion source is not recorded, and the WESAD-trained classifier inherits its
model card from the original prototype. Their licences and provenance gaps are
recorded in [`docs/REFERENCES.md`](docs/REFERENCES.md).

## License

MIT — see [LICENSE](LICENSE). © 2026 WebPulse contributors.
