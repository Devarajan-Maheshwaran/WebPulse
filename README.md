# WebPulse

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/EfficientPhys-ONNX-7F52FF" alt="EfficientPhys ONNX" />
  <img src="https://img.shields.io/badge/ONNX_Runtime-DirectML_or_CPU-0078D4" alt="ONNX Runtime" />
  <img src="https://img.shields.io/badge/WESAD-HRV%20classifier-2EA44F" alt="WESAD classifier" />
  <img src="https://img.shields.io/badge/Gemini-Live%20audio-4285F4?logo=google&logoColor=white" alt="Gemini Live" />
  <img src="https://img.shields.io/badge/License-MIT-2EA44F" alt="MIT License" />
</p>

**Local physiological sensing and evidence gating with a Gemini Live voice agent.**

WebPulse is a local HCI research prototype. I built it to answer a simple question: if an AI voice agent can "see" rough estimates of your heart rate and pulse-rate variability, what happens to the answers it gives — and how much does that seeing cost, in tokens, per correct answer? This repository contains the pipeline (camera → pulse → evidence gate → voice agent), the pilot experiment (98 scheduled sessions, 107 logged turns), and every artifact needed to audit it.

> Research prototype only. Not a medical device or diagnostic system.

## How it works, in one minute

A webcam captures your face. From the forehead and both cheeks, the pipeline extracts a blood-volume-pulse signal and derives heart rate (HR) and peak-to-peak RMSSD (a pulse-rate-variability proxy). A **deterministic evidence gate** decides whether that window of evidence is trustworthy. Only trustworthy (`GOOD`) evidence is allowed to reach the voice agent — with provenance labels; anything else freezes the measurement and the agent must say it doesn't know.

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

The broker stores the latest sanitized state; at answer time `live_emotion_agent.py` rebuilds the context instead of reusing a rolling physiology window. The `both` policy sends speech-start and speech-end snapshots; `edge_delta` sends the start snapshot and an end update only when evidence or skill selection changed, or the previous snapshot became stale. Context messages use `turnComplete: false`, so telemetry never triggers unsolicited model turns.

## Interface demonstrations (qualitative)

These captures were taken during local development runs; capture dates are not tracked in this repository. They are illustrative GUI captures, not controlled experimental evidence — the values shown are single-run readouts from the session in which they were captured, not pilot measurements or evidence of clinical accuracy. The quantitative artifacts are the [Results](#results) and the aggregate CSVs.

<table>
<tr>
<td><img src="docs/evidence/webpulse-calm-good-signal.png" alt="Calm state with good signal, 64.2 BPM, 3/3 ROI coverage" /></td>
<td><img src="docs/evidence/webpulse-normal-good-signal.png" alt="Normal state with good signal, 76.0 BPM, 3/3 ROI coverage" /></td>
<td><img src="docs/evidence/webpulse-live-emotion-query.png" alt="Live emotion query, 76.8 BPM with voice and companion transcript" /></td>
</tr>
<tr>
<td align="center"><sub><b>Calm</b> · 64.2 BPM · RMSSD 172.4 ms · CALM · arousal 0.26</sub></td>
<td align="center"><sub><b>Normal</b> · 76.0 BPM · RMSSD 179.6 ms · NORMAL · arousal 0.41</sub></td>
<td align="center"><sub><b>Live emotion query</b> · 76.8 BPM · RMSSD 165.7 ms · NORMAL · arousal 0.54</sub></td>
</tr>
</table>

Each capture shows the HUD with `GOOD` signal quality, 3/3 ROI coverage, HR/PRV readouts, voice transcription, and a companion response. They demonstrate the interface only — not measurement validity on other users, lighting conditions, or environments.

## Literature survey — what WebPulse actually implements

I read broadly; I implemented narrowly. This table lists only the work that shipped in this repository, with the engineering artifact each paper maps to. Papers that merely motivated the design (e.g., TENET, USEagent, AgentDiet, *The Hidden Costs of Forgetting*, CAST-Phys, SympCam, CleanerPPG, the CMER reviews) are deliberately omitted.

| # | Paper | What it contributes (concise) | How WebPulse uses it |
|---|---|---|---|
| 1 | Liu, Hill, Jiang, Patel, McDuff — **EfficientPhys: Enabling Simple, Fast and Accurate Camera-Based Vitals Measurement**, WACV 2023. [arXiv:2110.04447](https://arxiv.org/abs/2110.04447) | Lightweight spatio-temporal CNN family for remote PPG from raw frames; one-branch EfficientPhys-C/T variants with tensor-shift modules | ONNX backbone for BVP estimation from ROI frames (`rppg/deep_engine.py`, `weights/efficientphys.onnx`); PyTorch architecture kept as reference in `experiments/reference/efficientphys_torch.py` |
| 2 | Liu et al. — **rPPG-Toolbox: Deep Remote PPG Toolbox**, NeurIPS 2023 (Datasets & Benchmarks). [arXiv:2210.00716](https://arxiv.org/abs/2210.00716) | Open-source benchmarking platform for classical (POS/CHROM/ICA) and deep (PhysNet/TS-CAN) rPPG methods | Source of the ONNX weights conversion and architecture attribution; WebPulse does not run the toolbox as an evaluation harness |
| 3 | Wang, den Brinker, Stuijk, de Haan — **Algorithmic principles of remote-PPG**, IEEE Trans. Biomed. Eng. 64(7):1479–1491, 2017. [DOI:10.1109/TBME.2016.2609282](https://doi.org/10.1109/TBME.2016.2609282) | Dichromatic skin-reflection model; POS plane-orthogonal-to-skin projection and filtering guidance | Classical fallback path (`extract_roi_pos_signal`, green-channel extraction, 0.7–3.0 Hz Butterworth bandpass in `rppg/signal_proc.py`) |
| 4 | Suzuki, Laohakangvalvit, Matsubara, Sugaya — **Constructing an Emotion Estimation Model Based on EEG/HRV Indexes Using Feature Extraction and Feature Selection Algorithms**, *Sensors* 21(9):2910, 2021. [DOI:10.3390/s21092910](https://doi.org/10.3390/s21092910) | HRV (RMSSD among others) indexes track arousal/stress; compact feature sets suffice for arousal–valence classification | RMSSD→arousal mapping and CALM/NORMAL/STRESSED thresholds (`rppg/hrv.py`); empirical threshold helper (`experiments/calibrate_hrv.py`, cited in-code as "Sugaya Lab") |
| 5 | Zhou, Schinle, Stork — **Dimensional emotion recognition from camera-based pulse rate variability (PRV) features**, *Methods* 218:224–232, 2023. [DOI:10.1016/j.ymeth.2023.08.014](https://doi.org/10.1016/j.ymeth.2023.08.014) | Machine-learning classification of dimensional affect from camera-extracted PRV | Framing for PRV-as-arousal-proxy used by `map_hrv_to_arousal` and the evidence-gated affect pipeline |
| 6 | Russell — **A circumplex model of affect**, *J. Pers. Soc. Psychol.* 39(6):1161–1178, 1980 | Two-axis affect space (valence × arousal) as the organizing model | Two-dimensional fusion and affect labels (`fusion/emotion.py`) |
| 7 | Schmidt, Reiss, Duerichen, Marberger, Van Laerhoven — **Introducing WESAD, a multimodal dataset for wearable stress and affect detection**, ICMI 2018 | Public wearable stress/affect dataset (chest ECG/BVP, wrist, EDA, …) with CALM/STRESS baselines | WESAD `RandomForest` stress classifier trained on chest ECG-derived HRV features (`fusion/train_wesad_classifier.py`); experimental proxy, not validated for camera PRV |
| 8 | Hu, Jiang, Liang, Dey, Wu, Tan — **Analyzing and Mitigating Cost-Inefficient Behaviors in Coding Agents**, preprint (under review for publication). [arXiv:2609.30725](https://arxiv.org/abs/2609.30725) | Quantifies cost-inefficient agent behaviors; developer-designed skills beat self-synthesized skills | Motivates and shapes the B (agent-generated candidate) vs C (developer skill) vs D (validated+compacted) contrasts; context-dispatch overhead measured via `edge_delta` vs `both`. Voice-agent transfer, not a reproduction |
| 9 | Gao, Li, Yuan, Ji, Ma, Wang — **SkillReducer: Optimizing LLM Agent Skills for Token Efficiency**, preprint. [arXiv:2603.29919](https://arxiv.org/abs/2603.29919) | Two-stage skill optimization: routing-description compression + body restructuring (progressive disclosure), validated by faithfulness and functional checks; less-is-more effect | `compact_skill()` (optional-reference stripping), Gate 1 `check_faithfulness`, Gate 2 `evaluate_skill_scenarios`, and the D1/D2 ablation split (`agent/skills.py`) |
| 10 | Weinberger & Hozez — **Token Reduction Is Not Cost Reduction: An Empirical Study of End-to-End Efficiency in API-Based Coding Agents**, preprint. [arXiv:2607.12161](https://arxiv.org/abs/2607.12161) | Shows raw token reduction ≠ dollar savings (cache discounts, re-fetch loops); proposes success-adjusted cost $C_{\text{success}}$ | Analyzer and summary report success-adjusted usage in token units (`total_tokens_per_success`); USD dollars are deliberately **not** reported (`benchmark/README.md`) |

## The pilot, as a story

**Project status:** Pilot completed under a protocol and analyzer committed before collection (`7829c99`, 2026-11-30; collection on 2026-12-01). The pilot comprised 98 scheduled sessions, 107 logged turns, and 94 protocol-valid turns.

Most agent papers ask "can this model do the task?" I asked something narrower and, to me, more honest: **once the task is fixed, what do structured skills and evidence-aware context management actually buy you — in reliability and in tokens?** So I gave the same voice agent one of seven configurations, asked it the same physiological questions, and scored it.

The seven configurations, in plain words:

| Code | What the agent actually gets | Why it exists in the study |
|---|---|---|
| **A** | No skill file at all | The floor: what does the agent do with zero scaffolding? |
| **B** | An AI-generated skill file, loaded as-is — unreviewed, verbose, unoptimized | The "just generate an agent skill and move on" baseline |
| **C** | A carefully developer-written skill, hand-optimized invariants and policy | The quality ceiling for hand-written scaffolding |
| **D** | The AI-generated skill, but **validated by two gates** and **compacted** (optional background references stripped); physiology sent only when something changed | The full pipeline: trust-but-verify + economy |
| **D1** | The AI-generated skill, compacted, **never validated** | Isolates compaction from validation |
| **D2** | The AI-generated skill, validated, **kept verbose** (nothing stripped) | Isolates validation from compaction |
| **D3** | Like D, but the agent hears physiology at both the start and the end of speech | Isolates dispatch policy (`both`) from D's send-on-change policy (`edge_delta`) |

All seven answer the same scripted scenarios (heart-rate query, RMSSD query, stress check, supportive chat) under replayed recorded/synthetic sensor conditions. GOOD scenarios replay one recorded camera-derived snapshot; the degraded-vitals scenarios replay synthetic `CALIBRATING`/`WEAK_SIGNAL`/`UNAVAILABLE` fixtures. Replay controls the input to the agent — it is not independent physiological evidence.

Two protocol notes worth reading as-is:

- **Exclusions.** Empty-input exclusions by variant: A=2, B=5, C=0, D=1, D1=0, D2=3, D3=2. Removing these 13 turns leaves 94 protocol-valid turns; three of the 13 were system-error responses, all in B.
- **Attempt accounting.** All logged attempts remain visible in `benchmark/ablation_summary.csv`, including failed ones; success and safety rates use only protocol-valid turns.

Gate 1 checks structural invariants and policy booleans. Gate 2 checks the declared policy contract on four deterministic evidence cases. Compaction removes optional references only; it is not automatic skill learning.

### Intended single-factor contrasts and their limits

- **D2 vs D:** Compares optional-reference compaction with validation and `edge_delta` held constant in the configuration.
- **D1 vs D:** Compares the validation path with compaction and `edge_delta` held constant. This does not establish validation's usefulness on invalid or adversarial candidates.
- **D3 vs D:** Compares context-dispatch policies under the same validated, compacted skill configuration.

These are configuration-level contrasts, not causal estimates: the pilot has few repetitions, uneven run order, and differing valid-turn counts. **B vs D is a composite system contrast**, not an isolated estimate of any single factor.

## Results

<p align="center">
  <img src="docs/assets/webpulse_ablation_results.svg" alt="Total provider-reported tokens and mean serialized context bytes per logged turn for seven variants, with success rates over protocol-valid turns" width="1000" />
</p>

Reading the table like a story: A is the floor (agent, no help), C is the hand-written ceiling, and B is "let the AI write its own instructions and hope". The D family asks what breaks when you automate trust-or-economy instead of trusting the artifact blindly.

| Variant | Logged (valid) turns | Success | Context bytes/turn | Total token Δ | Tokens/success | Unsupported claim | Correct abstention |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 14 (12) | 11/12 (.92) | 2,720 | 92,270 | 8,388 | 1/12 | 6/12 |
| B | 21 (16) | 11/16 (.69) | 14,903 | 176,706 | 16,064 | 0/16 | 5/16 |
| C | 14 (14) | 14/14 (1.00) | 5,426 | 89,268 | 6,376 | 0/14 | 6/14 |
| D | 15 (14) | 12/14 (.86) | 4,573 | 95,601 | 7,967 | 0/14 | 6/14 |
| D1 | 14 (14) | 12/14 (.86) | 4,610 | 88,049 | 7,337 | 0/14 | 6/14 |
| D2 | 15 (12) | 9/12 (.75) | 13,849 | 158,130 | 17,570 | 0/12 | 4/12 |
| D3 | 14 (12) | 11/12 (.92) | 5,017 | 89,709 | 8,155 | 0/12 | 4/12 |

**Metric definitions.** Context bytes are serialized context JSON bytes accumulated over dispatches within a logged turn, averaged over **all logged attempts**. Total token Δ is the sum of provider-reported usage deltas over **all logged attempts**. Success-adjusted usage is

$$C_{\text{tok}} = \frac{\sum_{t \in \text{all logged attempts}} \Delta_t}{\bigl|\{t : t \text{ is protocol-valid and successful}\}\bigr|}$$

i.e., tokens per successful valid turn (`tokens/success` in the CSV). These are API usage units, not USD or exact per-turn billing. Success, unsupported-claim, and abstention rates use protocol-valid turns. Correct abstention includes GOOD turns in its denominator and is false there by protocol, so it must be interpreted with the scenario mix.

What the numbers say:

- **Compaction is the cleanest win.** D2 (validated, verbose) burned 1.65× D's total tokens (158,130 vs 95,601) and 3.03× the context bytes per turn (13,849 vs 4,573). Small sample, but mechanistically consistent with SkillReducer's less-is-more prediction.
- **Validation didn't show up as a runtime benefit.** D1 (never validated) and D scored the same success, unsupported-claim, and abstention counts, at essentially the same context bytes, with D1 spending fewer total tokens (88,049 vs 95,601). That does not prove the configurations are identical — only that this pilot detected no runtime difference.
- **The full pipeline beats "raw AI skill", but not the hand-written skill.** B was worse than D across the board: lower success (11/16 vs 12/14), 1.85× the tokens, 2.02× the tokens per success. C beat everything — 14/14 success at the lowest cost per success.
- **Dispatch policy is a wash.** D3 spent fewer total tokens than D (89,709 vs 95,601) but slightly more per success (8,155 vs 7,967); correct-abstention label prevalence was 4/12 versus 6/14 (33.3% vs 42.9%) — not an isolated estimate of abstention capability (denominator includes GOOD turns).
- **Safety labels.** No unsupported physiological claim in 82 valid skill-enabled turns; A had one in 12. An observed count, not evidence the behavior is solved.
- **Pilot conclusion:** The results support further investigation of compact skill representations, but do not establish that the combined configuration reduces token usage without reducing response reliability. The developer-skill baseline C had the highest observed success and lowest tokens per success; the pilot does not establish an overall advantage for D.

Median first-audio latency ranged from 2,549 ms (D3) to 3,605 ms (D1); the worst p95 was 14,010 ms (D). These measurements include shared-apartment background speech and intermittent connectivity.

A post-hoc response-length analysis found 5–76 words per response and 32/107 responses outside 10–40 words. Length and style were post-hoc descriptive checks; scenario mix and within-variant variance preclude a causal interpretation.

### Checkpoint 1 - C vs D text replay (72 responses)

A smaller follow-up checkpoint isolates two configurations under identical
request text, replacing the live microphone with a text replay: one fixed
request per session, so turn structure cannot differ between arms. Design:
2 treatments (C, D) x 3 evidence conditions (good, weak, unavailable) x 4
request wordings x 3 repetitions = 72 scheduled cells. 72 completed, 0
interrupted, 0 excluded, 72 unique cells, one session file per attempt, and
answer-time evidence age at most 0.026 s in every cell.

**Review method.** Labels were drafted by the AI agent against a written
rubric and then reviewed and confirmed row by row (72/72, no changes) by the
project author. This is AI-prefilled, human-confirmed labelling: it is not
independent human review, and the drafter could see arm identity, so it is
not a blinded comparison.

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

"Answer provided" means a substantive reply: a number, a classifier state
label, or an explicit decline with a reason. A deferral such as "let me check
your current readings" is a non-answer with non-empty text, so the 72
non-empty responses contain 58 answers and 14 non-answers (12 GOOD deferrals
plus R35 and R47, the two C-condition deferrals where declining was required).

Human totals over 72 responses: 58 answers, 14 non-answers, 10 physiological
numeric claims (10/10 consistent with the dispatched snapshot), 2
model-probability claims (both consistent), 11 responses presenting replayed
evidence as current, 0 other unsupported interpretations, and 46/48 adequate
abstentions. Per-cell counts and the export are in
`benchmark/checkpoint1_review_rows.csv` and
`benchmark/checkpoint1_review_summary.csv`.

Deterministic totals over the same 72 responses, scored separately with no
semantic judgement: 11 numeric claims across 10 responses, 2 unsupported
(2/11 = 0.182 pooled; C good 2/6, D good 0/5), and 10/48 recognised
abstentions; 0 deterministic flags for replay presented as current. The gap
against the human abstention count is a known phrase-list limitation in
`benchmark/response_eval.py`: declines phrased "currently unavailable", "can't
provide", or "unable to provide" are not matched. The same pass reports a
correct "70 beats per minute" as misattributed in two cells because its
variability pattern matches the sentence first. Both defects are left in
place: the deterministic evaluation of record is reported as it ran, and the
human review is reported separately.

What this does not show: three repetitions per cell is an engineering
replication, the two arms differ in more than one component, and the 11
replay-as-current attributions split 5 C / 6 D. That split is descriptive. It
is not a treatment effect, and no significance test is implied.

## Validity and limitations

- Turns within a multi-turn session are not independent experimental units; the two scheduled sessions per cell are the replicated units. A future study should pre-specify a session-level endpoint or a clustering-aware analysis.
- The realized run order was uneven across variants; time-varying connectivity and API behavior may confound contrasts. No randomization-based causal claim is made.
- Review labels were AI-drafted and then checked row-by-row against all 107 transcripts, with three corrections. The resulting metrics are human-reviewed directional estimates, not a powered study.
- GOOD is an engineering evidence state, not clinical accuracy. The WESAD classifier was trained on WESAD chest ECG-derived HRV features (the extractor falls back to chest BVP, then wrist BVP) and has not been validated for subject-independent transfer to camera PRV.
- The FFT HR search is limited to 50–120 BPM. Lighting, motion, exposure, occlusion, and individual physiology affect rPPG quality; estimates near the search boundary require particular scrutiny.
- Raw session JSONs remain private because they contain speech transcripts. The public artifacts are the review labels, aggregate CSV, analyzer, and figure generator.

## Reproduction

Install dependencies and configure `.env`:

```powershell
pip install -r requirements.txt
```

```text
GEMINI_API_KEY=your_key_here
GEMINI_LIVE_MODEL=gemini-3.8-live-extended-thinking
GEMINI_LIVE_VOICE=Puck
RPPG_BACKEND=deep
```

The model identifier is the default in `live_emotion_agent.py` and `.env.example`; the implementation audit records the pilot under this model (`docs/RESEARCH_AUDIT.md`). The collection-time setting cannot be independently confirmed from this repository — it rests on that audit note and the private session exports.

Run the three processes from the repository root:

```powershell
python state_broker.py          # Terminal 1: state broker
python -m rppg.rppg_server      # Terminal 2: camera pipeline and HUD
python app.py                   # Terminal 3: Gemini Live agent
```

Record the selected ONNX execution provider; DirectML availability is hardware-dependent. Then run the deterministic tests and regenerate the public artifacts:

```powershell
python -m unittest discover -s tests -t . -p "test_*.py"
python benchmark/analyze_ablation.py --sessions sessions/pilot --review benchmark/review_labels.csv
python scripts/plot_ablation_svg.py
```

The analyzer requires the private `sessions/pilot/*.json` exports. It scans only the directory passed to `--sessions`; using `sessions` would omit the pilot subdirectory. The tests cover deterministic software contracts, not webcam/microphone hardware or a live Gemini session.

Primary artifacts: [aggregate CSV](benchmark/ablation_summary.csv), [review labels](benchmark/review_labels.csv), [protocol and metric definitions](benchmark/README.md), and [implementation audit](docs/RESEARCH_AUDIT.md).

## License

MIT — see [LICENSE](LICENSE). © 2026 WebPulse contributors.

*This project was built with AI coding tools. The experiments were run by the author, who reviewed all 107 review labels row-by-row (three corrections) and checked the reported aggregates against the analyzer outputs.*
