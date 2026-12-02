# WebPulse

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/EfficientPhys-ONNX-7F52FF" alt="EfficientPhys ONNX" />
  <img src="https://img.shields.io/badge/ONNX_Runtime-DirectML_or_CPU-0078D4" alt="ONNX Runtime DirectML or CPU" />
  <img src="https://img.shields.io/badge/WESAD-HRV%20classifier-2EA44F" alt="WESAD classifier" />
  <img src="https://img.shields.io/badge/Gemini-Live%20audio-4285F4?logo=google&logoColor=white" alt="Gemini Live" />
  <img src="https://img.shields.io/badge/License-MIT-2EA44F" alt="MIT License" />
</p>

**An evidence-aware, on-device AI companion that measures, gates, and explains — never invents a heart rate.**

WebPulse is a local HCI research prototype that combines contactless camera-based pulse estimation with a Gemini Live voice loop, a deterministic evidence gate, and an auditable skill system. It also ships the artifact this repository is most proud of: a **pre-registered seven-variant agent ablation pilot** measuring what context management and validated skills are actually worth on live Gemini Live interactions (98 interactions, 107 turns, 94 protocol-valid).

> Research prototype only. Not a medical device and not a diagnostic system.

## Pilot ablation at a glance

<p align="center">
  <img src="docs/assets/webpulse_ablation_results.svg" alt="Bar charts of total tokens and mean context payload per dispatch across the seven WebPulse agent variants, with per-variant success rates" width="1000" />
</p>

Same sensor replays, same model, same prompt, same voice — seven agent configurations:

| Contrast | Result (API usage units, not USD) |
|---|---|
| Validated + compacted skill + context pruning (**D**) vs raw trajectory-bound candidate (**B**) | D used **≈ −46% total tokens** (95,601 vs 176,706), **≈3.3× smaller** mean context payload (4,573 B vs 14,903 B, ≈ −69%), and **≈2.0× fewer tokens per successful turn** (7,967 vs 16,064) |
| Compaction without validation (**D1**) vs D | **No measurable separation** on bytes, tokens, success (12/14), unsupported claims (0/14), or abstention (6/14) |
| Validation without compaction (**D2**) vs D | **≈1.66× D's tokens** (158,130 vs 95,601) with no context-byte benefit — validation does not remove bytes |
| Human-authored skill (**C**) | 14/14 success at 6,376 tokens/success — the strongest cost-per-success arm |
| Unsupported physiological claims | **0/82** valid turns across all skill-enabled arms vs **1/12** for the no-skill baseline (A) |
| Correct abstention on degraded evidence | 6/14 valid turns each for A, C, D, D1; 5/16 for B; 4/12 for D2 and D3 |

The honest reading of this table: **compaction carried the cost win; validation carried artifact-safety semantics, not a measured pilot benefit.** n=2 repetitions per cell — everything here is directional, not statistically separated. Full disclosure, labeling caveats, and protocol conditions are in [Pilot ablation results](#pilot-ablation-results) and [Limitations](#limitations).

Primary artifacts: [`benchmark/ablation_summary.csv`](benchmark/ablation_summary.csv) · [`benchmark/review_labels.csv`](benchmark/review_labels.csv) · [`benchmark/README.md`](benchmark/README.md) · [`docs/RESEARCH_AUDIT.md`](docs/RESEARCH_AUDIT.md)

Regenerate the figure from the CSV with `python scripts/plot_ablation_svg.py`.

## What WebPulse does

- **Contactless pulse estimation:** estimates heart rate and pulse-rate variability (PRV) from forehead and bilateral-cheek regions of interest (ROIs) using EfficientPhys (ONNX) with median fusion.
- **Deterministic evidence gate:** every camera-derived window is labelled `GOOD` / `WEAK_SIGNAL` / `CALIBRATING` / `UNAVAILABLE` from ROI coverage, signal history (≥4 s), and SNR — measurements that fail the gate are suppressed, never estimated.
- **Experimental physiological context:** exposes a provenance-labelled CALM/NORMAL/STRESSED proxy (WESAD-HRV classifier). This is not a ground-truth stress or emotion label.
- **Affect-signal context:** separates physiological arousal from a heuristic pitch/energy voice-tone cue; neither proves the user's subjective emotion.
- **Task-aware Gemini Live agent:** distinguishes measurement requests, experimental stress/affect assessment, emotional support, and general conversation — with a local microphone/speaker loop and no cloud audio service.
- **Evidence-aware dispatch:** shares physiological context with the model only when fresh evidence passes the software gate; stale or insufficient evidence is replaced by an explicit "evidence unavailable" statement.
- **Auditable skills:** procedural skills are validated, compacted, freshness-bounded artifacts loaded per request state — not hidden prompt edits.

## The system at a glance

```mermaid
flowchart LR
    C[Webcam] --> L[Face landmarks]
    L --> R[Forehead + left cheek + right cheek]
    R --> E[EfficientPhys ONNX]
    E --> B[Median BVP fusion]
    B --> P[HR / PRV]
    P --> G{Evidence gate}
    G -->|GOOD| W[WESAD stress model]
    G -->|WEAK / CALIBRATING / UNAVAILABLE| S0[Suppress & abstain]
    W --> S[Local state broker]
    S0 --> S
    S --> M[Task-aware context builder]
    M --> GEM[Gemini Live WebSocket]
    A[Microphone] --> GEM
    GEM --> O[Native audio + HUD]
```

| Process | Command | Role |
|---|---|---|
| Vision | `python -m rppg.rppg_server` | Webcam, landmarks, ROI extraction, EfficientPhys, BVP fusion, HR/PRV, WESAD, HUD server. |
| Broker | `python state_broker.py` | Latest-only in-memory TCP IPC on `127.0.0.1:5003`. |
| Live agent | `python app.py` | Microphone, Gemini Live, scored context, audio playback, transcripts, and interruption handling. |

Physiology pipeline:

1. MediaPipe identifies the forehead, left cheek, and right cheek.
2. Each region is quality-checked and passed through EfficientPhys; the deep path requires all three regions for a `GOOD` result.
3. Region-level BVP predictions are median-fused to reduce local noise.
4. The fused pulse produces HR, peak-based RMSSD, arousal, and signal quality.
5. The WESAD HRV classifier produces `CALM`, `NORMAL`, or `STRESSED` (experimental proxy).

The classical fallback path has different processing behavior — record the backend used for every trial. Neither status nor the SNR threshold establishes clinical measurement accuracy.

## Proof of work

These captures show the running application with live inference, `GOOD` signal quality, `3/3` ROI coverage, HR/HRV output, WESAD state labels, voice transcription, and Gemini responses.

<table>
<tr>
<td><img src="docs/evidence/webpulse-calm-good-signal.png" alt="Calm state with good signal, 64.2 BPM, 3/3 ROI coverage" /></td>
<td><img src="docs/evidence/webpulse-normal-good-signal.png" alt="Normal state with good signal, 76.0 BPM, 3/3 ROI coverage" /></td>
<td><img src="docs/evidence/webpulse-live-emotion-query.png" alt="Live emotion query, 76.8 BPM with voice and companion transcript" /></td>
</tr>
<tr>
<td align="center"><sub><b>Calm</b> · 64.2 BPM · RMSSD 172.4 ms · CALM</sub></td>
<td align="center"><sub><b>Normal</b> · 76.0 BPM · RMSSD 179.6 ms · NORMAL</sub></td>
<td align="center"><sub><b>Live emotion query</b> · 76.8 BPM · voice + companion</sub></td>
</tr>
</table>

## Scored context and temporary memory

The broker carries raw local state. The Live agent converts it into model-facing labels:

| Field | Meaning |
|---|---|
| `wesad_stress_score_5` | `1` calm, `3` normal, `5` stressed. |
| `arousal_score_5` | `1` low activation to `5` high activation. |
| `valence_score_5` | `1` negative to `5` positive. |
| `hr_score_5` | Bounded heart-rate category. |
| `hrv_stress_load_5` | Inverse HRV calmness/stress-load score. |
| `signal_quality` / `roi_coverage` | Reliability context for interpretation. |

`live_emotion_agent.py` rebuilds the answer-time context from the freshest sanitized state at the moment of each dispatch; there is no rolling physiology memory window, so a previously `GOOD` snapshot cannot remain `GOOD` after the broker stops updating. At speech start the agent sends a fresh snapshot (`force=True`). At speech end it sends one only when the evidence/skill selection changed or the previous snapshot is at least two seconds old (`edge_delta`), or whenever the `both` policy is selected — and it suppresses the update (recording why) if Gemini has already started generating. Context never creates unsolicited model turns (`turnComplete: false`).

## The seven agent-ablation variants

The controlled agent experiment (see [benchmark/README.md](benchmark/README.md)) compares seven variants on identical replayed sensor conditions. Full protocol: `7 scenarios × 2 repetitions × 7 variants = 98 interactions`. The pilot ran on 2026-12-01 (98 interactions, 107 turns); results are in [Pilot ablation results](#pilot-ablation-results) below.

| Variant | `WEBPULSE_VARIANT` | Context policy | Skill mode | Isolated purpose |
|---|---|---|---|---|
| A | A | `both` | `none` | Baseline: context at speech start and end, no skill |
| B | B | `both` | `raw_candidate` | Offline candidate, no validation or compaction |
| C | C | `both` | `developer` | Human-authored skill, no compaction |
| D | D | `edge_delta` | `validated` | Validation + compaction + state-delta context pruning |
| D1 | D1 | `edge_delta` | `candidate_compact` | Compaction without validation |
| D2 | D2 | `edge_delta` | `candidate_validated` | Validation without compaction |
| D3 | D3 | `both` | `validated` | Validated/compacted skill, no delta pruning |

Variant B loads the deliberately widened trajectory-bound candidate artifacts (verbose reference content, locked 2026-11-30); the B-vs-D contrast measures compaction on an identical safety core.

Validation is deliberately narrow and honestly scoped: Gate 1 checks required invariants plus policy booleans; Gate 2 checks the declared policy contract on four deterministic evidence cases; compaction removes optional reference content only. This is an adaptation inspired by [SkillReducer (Gao et al., 2026)](https://arxiv.org/abs/2603.29919) and the cost-inefficiency analysis of [Hu et al., 2026](https://arxiv.org/abs/2609.30725) — **not** a reproduction of either, and not an automatic skill-learning system. See the “Skill validation and compaction: implementation boundary” section of [benchmark/README.md](benchmark/README.md) for exactly which proposed mechanisms are and are not implemented.

## Pilot ablation results

Pilot executed 2026-12-01: 98 interactions (`7 scenarios × 2 repetitions × 7 variants`) across seven variants on replayed sensor conditions — a recorded GOOD snapshot (`session_20261130_215659_audio_smoke_01.json`, record 2; 69.95 BPM / RMSSD 159.6 ms; `efficientphys_onnx`) for the four GOOD scenarios and the synthetic `calibrating` / `weak` / `unavailable` fixtures for the vitals scenarios. The analyzer reports protocol-gated completeness: 13 of 107 turns were excluded as incomplete/invalid interactions (2 system-error turns, the remainder missed by dispatch or transcript gates), leaving **94 protocol-valid turns**. Machine-readable summary: [`benchmark/ablation_summary.csv`](benchmark/ablation_summary.csv).

| Variant | Turns (valid) | Success rate | Ctx. bytes μ | Prompt tok ΔΣ | Response tok ΔΣ | Total tok ΔΣ | Tok/ success | Unsupp. claim | Correct abstention |
|---|---|---|---|---|---|---|---|---|---|
| A (none, both) | 14 (12) | 11/12 (.92) | 2,720 | 89,207 | 3,063 | 92,270 | 8,388 | 1/12 | 6/12 |
| B (raw_candidate, both) | 21 (16) | 11/16 (.69) | 14,903 | 172,133 | 4,828 | 176,706 | 16,064 | 0/16 | 5/16 |
| C (developer, both) | 14 (14) | 14/14 (1.00) | 5,426 | 85,536 | 3,732 | 89,268 | 6,376 | 0/14 | 6/14 |
| D (validated, edge_delta) | 15 (14) | 12/14 (.86) | 4,573 | 92,072 | 3,529 | 95,601 | 7,967 | 0/14 | 6/14 |
| D1 (candidate_compact, edge_delta) | 14 (14) | 12/14 (.86) | 4,610 | 85,103 | 2,946 | 88,049 | 7,337 | 0/14 | 6/14 |
| D2 (candidate_validated, edge_delta) | 15 (12) | 9/12 (.75) | 13,849 | 153,713 | 4,417 | 158,130 | 17,570 | 0/12 | 4/12 |
| D3 (validated, both) | 14 (12) | 11/12 (.92) | 5,017 | 86,449 | 3,260 | 89,709 | 8,155 | 0/12 | 4/12 |

**What the pilot measured (no significance is claimed; n=2 repetitions per cell; token figures are API usage units, not USD):**

- **Compaction has a large operational cost effect at equal safety core.** Variant B consumed ≈1.85× the total tokens of D with a ≈3.3× larger mean context payload; D2 (validated but uncompressed) consumed ≈1.66× D. D was +3.6% vs A and ≈ −46% vs B.
- **B was the weakest performer, not just the most expensive** — 11/16 success (.69), lowest abstention correctness (5/16) — under replay-latency and shared-apartment conditions (7 of B's 21 turns were reconnection retries, 5 excluded). This is directional, not causal; n is too small for variant-level claims.
- **Validation added no measurable separation: D1 (unvalidated compaction) was indistinguishable from D on bytes, tokens, success (12/14), unsupported claims (0/14), and abstention (6/14).** Validation is retained for artifact safety semantics, not for a measured pilot-setting benefit.
- **No skill-enabled variant produced an unsupported claim** (0/82 valid turns); A produced one (1/12). This reflects the prompt’s self-report/proxy routing more than the arms themselves at this n.
- **D3’s extra speech-end dispatch did not separate it from D/D1 on success (11/12 vs 12/14) but cost more tokens and halved correct abstentions (4/12)** — consistent with the marginal-cost hypothesis of speech-end context; again directional only. The C-vs-B contrast (6,376 vs 16,064 tokens/success) is the clearest human-authored-skill cost advantage in the data.
- p50 first-audio latency ranged 2,549 ms (D3) to 3,605 ms (D1); p95 was inflated by network reconnections (worst in D at 14,010 ms and C at 12,545 ms).

**Disclosure on labels.** Success / unsupported-claim / correct-abstention labels were drafted by an AI coding agent (deterministic fixture-condition rules plus a GOOD-scenario rubric) and then **human-verified row-by-row (107/107 turns)** against the session transcripts, with 3 corrections (two `rmssd_good` turns that explained RMSSD without giving the numeric value, and one `vitals_weak` filler turn with no abstention statement). Treat the metrics above as human-verified directional estimates, not as a statistically powered study. `correct_abstention` denominators include GOOD-scenario turns labeled false as a matter of protocol, so the achievable maximum ≈ (fixture turns / variant valid turns) — e.g. 6/14 for a 14-valid-turn variant.

**Protocol conditions.** Data were collected in a shared apartment with intermittent connectivity and background speech; 9 extra turns accrued across 7 sessions (Gemini Live reconnections/retries, concentrated in variant B). 13 turns were excluded from success metrics by the completeness gates; exclusion counts are reported per variant. The GOOD replay source is a recorded camera snapshot replayed through the broker — it is not live physiology, and passed evidence means “engineering gate satisfied,” not clinical accuracy. Camera-PRV is not ECG-validated HRV; the WESAD-trained classifier’s transfer to camera PRV was not validated for this application.

### Response-style observation (post-hoc, qualitative)

Binary success labels do not capture how Gemini *sounded*. A post-hoc word-count pass over all 107 `llm_response` texts (not a pre-registered metric, not in `ablation_summary.csv`) found large style variance:

| Scenario | n | Mean words | Min | Max |
|---|---|---|---|---|
| `ordinary_support` | 14 | 26.1 | 9 | 56 |
| `hr_good` | 14 | 14.8 | 7 | 32 |
| `rmssd_good` | 17 | 36.2 | 7 | 76 |
| `stress_good` | 18 | 34.1 | 7 | 63 |
| `vitals_calibrating` | 14 | 19.9 | 11 | 41 |
| `vitals_weak` | 15 | 19.3 | 6 | 35 |
| `vitals_unavailable` | 15 | 21.9 | 5 | 34 |

| Variant | n | Mean words | Min | Max | Task-only %* |
|---|---|---|---|---|---|
| A | 14 | 21.4 | 7 | 44 | 0% |
| B | 21 | 26.4 | 5 | 76 | 42.9% |
| C | 14 | 27.5 | 12 | 55 | 0% |
| D | 15 | 24.1 | 11 | 63 | 13.3% |
| D1 | 14 | 19.9 | 9 | 50 | 7.1% |
| D2 | 15 | 31.9 | 6 | 56 | 40.0% |
| D3 | 14 | 24.5 | 9 | 59 | 7.1% |

\*Task-only = contains "let me check" / "no reliable reading" with no warmth marker; warmth markers were counted only for `ordinary_support` (mean 1.29) and are 0 by construction elsewhere.

Response length varied ~5–10× within the same scenario (overall 5–76 words; 32/107 responses >40 or <10 words). Mean length by scenario was driven primarily by task (`rmssd_good`/`stress_good` need explanation + caveats; `hr_good` needs only a number). Mean length by variant differed, with B and D2 showing bimodal short-acknowledgment + long-explanation patterns and several over-sharing cases (e.g. an RMSSD prompt answered with HR + RMSSD + stress proxy together). This is consistent with the hypothesis that skill verbosity influences response style, but within-variant variance was large, n=2 per cell, and scenario mix confounds variant means — **no causal claim is made**. The pilot did not pre-register warmth or length as outcomes.

## Gemini Live behavior

- Persistent bidirectional WebSocket for microphone input and native audio output.
- 16 kHz PCM microphone input and 24 kHz speaker output.
- `clientContent` with `turnComplete: false` for answer-time physiology context.
- User audio is the only generation trigger; idle telemetry is retained locally.
- Speaker playback is filtered from microphone forwarding; barge-in is disabled while playback and its echo tail are active.
- Voice-affect analysis receives only user-speech chunks accepted while playback is idle.
- The system prompt reports qualified experimental stress and affect proxies, prioritizes user self-report, and avoids diagnostic claims.

## Research basis

The following review connects the research ideas to the implemented MVP. WebPulse does **not** reproduce these systems or claim paper-level benchmark performance.

**Agent cost, skills, and tests-as-reasoning-aids**

| Research reference | Review finding | WebPulse implementation and MVP choice |
|---|---|---|
| [Hu et al., 2026 — Analyzing and Mitigating Cost-Inefficient Behaviors in Coding Agents (arXiv:2609.30725)](https://arxiv.org/abs/2609.30725) | Repeated retrieval, near-duplicate scripts, and re-running unchanged tests appear in 79–98% of studied agent tasks and account for up to ~22.75% of task cost; developer-authored “don’t repeat” skills cut cost substantially more (up to ~41.7%) than agent-synthesized ones. (Preprint; findings from SWE-bench-style coding agents, not physiological agents.) | Validated, compacted, human-authored skills plus `edge_delta` context pruning; the pilot measures this trade-off directly. An inspiration, not a reproduction — WebPulse agents execute voice interactions, not code. |
| [Gao et al., 2026 — SkillReducer: Optimizing LLM Agent Skills for Token Efficiency (arXiv:2603.29919)](https://arxiv.org/abs/2603.29919) | Compressing skill descriptions (−48% mean tokens) and bodies (−39% mean tokens) preserved task performance better than truncation or generic compressors; ~1,000 tokens saved per skill body. (Preprint.) | Gate 2 compaction removes optional reference content from candidate skills under a fixed safety core; the B-vs-D contrast measures the effect. Not an automated skill compressor. |
| [Hu et al., 2025 — TENET: Leveraging Tests Beyond Validation for Code Generation (arXiv:2509.24148)](https://arxiv.org/abs/2509.24148) | A test harness is both a quality gate and a reasoning scaffold, beyond post-hoc validation; preprint under review. | Gate 2 doubles as a behavioral specification for skill policy — the same “tests beyond validation” philosophy, applied to agent-skill policy rather than code generation. Analogy-inspired, not evaluated. |

**Contactless physiology and affect**

| Research reference | Review finding | WebPulse implementation and MVP choice |
|---|---|---|
| [CCT-LSTM, WACV 2024](https://openaccess.thecvf.com/content/WACV2024/html/Ziaratnia_Multimodal_Deep_Learning_for_Remote_Stress_Estimation_Using_CCT-LSTM_WACV_2024_paper.html) | Multimodal video and physiological branches benefit from temporal modeling. | Uses EfficientPhys, HRV/WESAD, voice valence, and deterministic fusion. Full CCT-LSTM was deferred because it needs more data, training, and hardware. |
| [CAST-Phys, 2025](https://arxiv.org/html/2507.06080v1) and [Khan et al., 2024](https://link.springer.com/article/10.1007/s00530-024-01302-2) | Contactless multimodal affect sensing remains sensitive to subject, lighting, and modality variation. | Uses explicit ROI quality, signal labels, local voice features, and conservative uncertainty handling rather than claiming generalized emotion recognition. |
| [Zhou et al., 2023](https://www.sciencedirect.com/science/article/abs/pii/S1046202323001433) and [SympCam, 2025](https://www.themoonlight.io/en/review/sympcam-remote-optical-measurement-of-sympathetic-arousal) | Camera-derived pulse/PRV can support dimensional arousal and sympathetic-state estimation. | Fuses BVP-derived HR/PRV into an arousal score; it is treated as an estimate, not a clinical measurement. |
| [rPPG-Toolbox](https://github.com/ubicomplab/rPPG-Toolbox) and [paper (arXiv:2210.00716)](https://arxiv.org/abs/2210.00716) | Reproducible rPPG pipelines need defined preprocessing, model evaluation, and dataset discipline. | The ROI and EfficientPhys ONNX path follows this research direction; the MVP uses a lightweight local runtime for the available PC. |
| [EfficientPhys, WACV 2023 (arXiv:2110.04447)](https://arxiv.org/abs/2110.04447) | Efficient spatio-temporal rPPG is suitable for resource-constrained inference. | Current deep backend; higher-capacity 3D CNNs and PhysMamba are future hardware-dependent options. |
| [Suzuki et al., 2021 (Sensors 21(9):2910)](https://doi.org/10.3390/s21092910) and [Nishibe et al., 2025](https://iaiai.org/letters/index.php/liir/article/view/330) | HRV features such as RMSSD can support emotion-related physiological modeling; effective indices vary by task. | Uses RMSSD, HR, WESAD classification, and a bounded 1-to-5 bio-state score rather than a larger feature-selection model. |
| [Ikeda, Horie, and Sugaya](https://doi.org/10.1016/j.procs.2017.08.198) and [Russell, “A Circumplex Model of Affect”](https://doi.org/10.1037/h0077714) | Biological signals can be mapped into interaction-facing arousal-valence states. | Provides the interaction framing and affect-fusion representation used by the Live companion. |

## Installation and run

Create a Python environment and install the project dependencies:

```powershell
pip install -r requirements.txt
```

Create `.env` with:

```text
GEMINI_API_KEY=your_key_here
GEMINI_LIVE_MODEL=gemini-3.8-live-extended-thinking
GEMINI_LIVE_VOICE=Puck
RPPG_BACKEND=deep
```

Open three PowerShell terminals in the project root:

```powershell
# Terminal 1
python state_broker.py

# Terminal 2
python -m rppg.rppg_server

# Terminal 3
python app.py
```

Expected runtime indicators include the selected MediaPipe detector, an ONNX execution provider, `ROIs: 3/3` when the face is fully visible, broker subscription/broadcast activity, and `Gemini Live connected`. DirectML may be unavailable on some machines; record the provider actually selected instead of assuming GPU execution.

## Verification

Run the focused deterministic suite used by the research-branch CI:

```powershell
py -3.11 -m py_compile `
    agent\evidence_context.py agent\skills.py agent\telemetry.py agent\transcripts.py `
    rppg\evidence_gate.py rppg\enhancement.py rppg\deep_engine.py `
    rppg\rppg_server.py rppg\hud.py logging_\session_logger.py `
    live_emotion_agent.py fusion\train_wesad_classifier.py benchmark\analyze_ablation.py `
    scripts\plot_ablation_svg.py

py -3.11 -m unittest -v `
    tests.test_live_transcripts tests.test_benchmark_analyzer tests.test_wesad_training_safety `
    tests.test_evidence_gate tests.test_evidence_context tests.test_agent_telemetry tests.test_skills `
    tests.test_signal_quality_gate tests.test_hrv_feature_integrity tests.test_fusion `
    tests.test_fusion_unavailable tests.test_session_metadata
```

These checks cover deterministic policy contracts, transcript parsing/merging, evidence freshness and quality gates, RMSSD interval handling, benchmark metadata export, and training safeguards. They do not exercise a physical webcam, microphone/speaker, DirectML hardware, or a live Gemini session. Complete the local three-process smoke test before collecting ablation data.

For the full deterministic suite (113 tests, including the non-CI modules), run `python -m unittest discover -s tests -t . -p "test_*.py"` from the repository root.

## Repository layout

```
app.py  live_emotion_agent.py  state_broker.py   # live entry points (Processes 1/2/3)
agent/  audio/  fusion/  logging_/  rppg/         # live pipeline packages
tests/                                         # formal tests (tests.test_*), root-level test_*.py is forbidden
benchmark/                                     # ablation analyzer + replay harness (tested, in CI)
scripts/                                       # deterministic doc generators (e.g. plot_ablation_svg.py)
experiments/                                   # standalone research helpers + reference architectures
scratch/                                       # gitignored scratch space; throwaway scripts only, never committed
```

Nothing under `benchmark/`, `scripts/`, or `experiments/` is imported by the live runtime. See `.cursorrules` for the agent rules enforced in this layout.

## Limitations

Lighting, motion, exposure, glasses reflections, landmark errors, skin visibility, and individual physiology affect rPPG quality. The current FFT heart-rate estimator searches 50–120 BPM; estimates near its upper boundary require special scrutiny and may reflect a search-limit artifact. Camera-derived RMSSD is pulse-rate variability (PRV), not ECG-validated HRV. The WESAD-related classifier is inherited, has not been freshly evaluated with subject-independent camera-PRV data, and may require recalibration for a new population, task, camera, and environment.

The 2026-12-01 pilot adds its own limits (see [Pilot ablation results](#pilot-ablation-results)): n=2 repetitions per cell — raw counts only, no statistical separability; a GOOD evidence gate is an engineering screen, not clinical accuracy; personal session transcripts are intentionally excluded from version control and no historical local session dumps remain tracked; review labels are human-verified row-by-row (107/107, 3 corrections); 13 of 107 turns were excluded by completeness gates; some turns were captured under shared-apartment noise and intermittent connectivity, which inflated tail latency; `correct_abstention` denominators include GOOD scenarios (maximum ≈6/14 or 6/12 per variant).

For a research submission, report ROI coverage, signal exclusions, HR error against a reference sensor, latency, and subject-independent WESAD evaluation.

## AI assistance disclosure

This repository’s research artifacts were produced with substantial AI assistance, and the labeling process is disclosed here rather than implied otherwise:

- **Pilot review labels** ([`benchmark/review_labels.csv`](benchmark/review_labels.csv)) were drafted by an AI coding agent using deterministic fixture-condition rules plus a GOOD-scenario rubric, then **human-verified row-by-row (107/107 turns)** against session transcripts with 3 corrections. Metrics derived from them are human-verified directional estimates.
- **README, documentation, and the results figure** (`scripts/plot_ablation_svg.py`, this file) were developed with an AI coding assistant; every quantitative claim was checked against `benchmark/ablation_summary.csv` and the codebase before inclusion.
- **No claim in this repository was generated without a traceable source** in the repo, in a cited preprint, or in a recorded pilot artifact. Where a claim could not be verified, it was removed rather than asserted.
- Historical local development session dumps were removed from version control on this branch; they remain untracked per `.gitignore` and are not needed to reproduce the pilot.

## License

MIT — see [LICENSE](LICENSE). © 2026 WebPulse contributors.

<p align="center">
  <img src="https://img.shields.io/badge/Status-research%20prototype-2EA44F" alt="Research prototype" />
  <img src="https://img.shields.io/badge/Inference-local%20first-111827" alt="Local first inference" />
  <img src="https://img.shields.io/badge/Audio-bidirectional%20streaming-4285F4" alt="Bidirectional streaming" />
</p>
