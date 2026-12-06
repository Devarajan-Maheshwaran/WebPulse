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

> Research prototype only. Not a medical device or diagnostic system.

## 1. Research question and project status

WebPulse is a local HCI research prototype that estimates pulse and pulse-rate variability (PRV) from camera video, applies a deterministic evidence gate, and exposes only qualified measurements to a Gemini Live voice agent. It was built to study a narrower systems question:

> **Can evidence-aware context dispatch and validated, compacted skill representations reduce provider-reported token usage in WebPulse interactions without reducing response reliability or increasing unsupported physiological claims?**

**Project status:** Pre-registered pilot completed (`7829c99` on 2026-11-30; pilot executed on 2026-12-01; 98 scheduled sessions, 107 logged turns, 94 protocol-valid turns). The deterministic software contracts are covered by unit tests, and the pilot aggregates and human-verified turn labels are committed. No held-out physiological dataset benchmark (e.g., CAST-Phys, WESAD, CleanerPPG) or powered statistical evaluation has been run in this repository.

## 2. System architecture and implemented mechanisms

WebPulse runs as three local processes communicating through a latest-write-wins HTTP state broker (`state_broker.py`):

- **Contactless sensing (`rppg/rppg_server.py`, `rppg/deep_engine.py`, `rppg/hrv.py`):** EfficientPhys (ONNX) estimates blood-volume pulse (BVP) from forehead and bilateral-cheek ROIs; median fusion produces heart rate (HR, FFT search bounded to 50–120 BPM) and peak-based RMSSD/PRV.
- **Deterministic evidence gate:** Each window is labelled `GOOD`, `CALIBRATING`, `WEAK_SIGNAL`, or `UNAVAILABLE` using ROI coverage (`3/3` required for `GOOD`), signal history, freshness, and SNR (`-5.0 dB` engineering threshold). Failed gates suppress physiological values (`null`) rather than substituting defaults, and face loss clears signal history.
- **Qualified agent context (`agent/evidence_context.py`, `fusion/emotion.py`):** The Gemini Live agent (`live_emotion_agent.py`, prompt `wellness_prompt_v4_calibrated_affect`, model `gemini-3.8-live-extended-thinking`) receives provenance-labelled measurements and an experimental `CALM`/`NORMAL`/`STRESSED` physiological proxy from either the inherited WESAD-trained Random Forest (`wesad_rf`, which exposes raw classifier probability) or an RMSSD threshold fallback (`rmssd_threshold_fallback`, whose fixed constant is not exposed as a probability). Camera PRV is not ECG-validated HRV, and the proxy is not a psychological stress label. Voice valence is a separate, gated pitch-and-energy heuristic captured only when user speech is detected and model playback is idle.
- **Context dispatch policies:** The broker stores the latest sanitized state. At answer time, `live_emotion_agent.py` rebuilds the context from `current_state` rather than reusing a rolling physiology window. The `both` policy dispatches snapshots at speech start and speech end; `edge_delta` dispatches at speech start and sends a speech-end update only when evidence or skill selection changed, or the previous snapshot became stale (at least 2 seconds old). Context messages use `turnComplete: false` so telemetry does not trigger unsolicited model turns.
- **Auditable skill artifacts (`agent/skills.py`, `agent/skill_candidates/`):** Skill artifacts carry explicit structural invariants, fixture-based policy checks, and optional-reference compaction. They are loaded from checked-in JSON files per routed task state (`hr`, `rmssd`, `stress`, `affect`, `support`/general) rather than hidden in prompt edits.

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

### Live-camera HUD captures

The three captures below show the live-camera HUD (`rppg.rppg_server` with `EfficientPhys | DirectML GPU`, `GOOD` signal quality, `3/3` ROI coverage) during qualitative interactive queries. These are live-camera system captures, separate from the controlled replay pilot.

| Calm proxy (`64.2 BPM`, `172.4 ms`) | Normal proxy (`76.0 BPM`, `179.6 ms`) | Affect / stress query (`76.8 BPM`, `165.7 ms`) |
|---|---|---|
| ![WebPulse HUD showing GOOD 3/3 ROI coverage, 64.2 BPM, 172.4 ms RMSSD, CALM state, and companion response](docs/evidence/webpulse-calm-good-signal.png) | ![WebPulse HUD showing GOOD 3/3 ROI coverage, 76.0 BPM, 179.6 ms RMSSD, NORMAL state, and non-medical disclaimer response](docs/evidence/webpulse-normal-good-signal.png) | ![WebPulse HUD showing GOOD 3/3 ROI coverage, 76.8 BPM, 165.7 ms RMSSD, NORMAL state, and abstention from inferring subjective emotion](docs/evidence/webpulse-live-emotion-query.png) |

## 3. Experimental variants and what each comparison actually isolates

The ablation compares seven configurations with the system prompt (`wellness_prompt_v4_calibrated_affect`), voice (`Puck`), and model (`gemini-3.8-live-extended-thinking`) held fixed:

| Variant | Context policy | Skill mode | Configuration role |
|---|---|---|---|
| A | `both` | `none` | No-skill baseline |
| B | `both` | `raw_candidate` | Unvalidated, uncompacted candidate |
| C | `both` | `developer` | Human-authored skill (uncompacted) |
| D | `edge_delta` | `validated` | Validated and compacted skill with state-delta dispatch |
| D1 | `edge_delta` | `candidate_compact` | Compaction without validation |
| D2 | `edge_delta` | `candidate_validated` | Validation without optional-reference compaction |
| D3 | `both` | `validated` | Validated/compacted skill without state-delta dispatch |

**Implementation boundary on validation and compaction:**
- **Gate 1 (`check_faithfulness`)** verifies required invariant identifiers and policy booleans; it is a structural/policy check, not a semantic proof of meaning preservation.
- **Gate 2 (`evaluate_skill_scenarios`)** checks the candidate's declared policy fields against four deterministic evidence cases (`GOOD`, `WEAK_SIGNAL`, `CALIBRATING`, `UNAVAILABLE`); it does not run Gemini or evaluate held-out conversations.
- **`compact_skill()`** strips `optional_references` from the candidate JSON while retaining `core_rules` and `invariants`; it is not an automatic skill-learning or routing-minimization pipeline.
- **Offline candidate artifacts (`agent/skill_candidates/`):** Variants B, D, D1, D2, and D3 load checked-in JSON artifacts under the `offline_generated_candidate` loader label. As documented in [agent/skill_candidates/README.md](agent/skill_candidates/README.md), these are deliberately widened, trajectory-bound ablation treatments locked before collection; the repository contains no automated trace-to-skill generator or persistent memory-promotion workflow.

**What each contrast isolates:**
- **D2 vs D** isolates **optional-reference compaction** (validation and `edge_delta` held constant). This is the cleaner compaction comparison in the matrix, though it remains a small-sample pilot contrast rather than a high-powered controlled trial.
- **D1 vs D** isolates **structural/policy validation** (compaction and `edge_delta` held constant).
- **D3 vs D** isolates **context dispatch policy** (`both` vs `edge_delta` under the same validated, compacted skill).
- **B vs D** is a **composite system comparison** changing validation, compaction, and context dispatch simultaneously; it is not an isolated causal estimate of any single mechanism.

## 4. Dataset/session inventory, exclusions, and metric definitions

The pilot protocol (`7 scenarios × 2 repetitions × 7 variants = 98 scheduled sessions`) used [benchmark/sensor_state_replay.py](benchmark/sensor_state_replay.py) rather than a live camera so sensor inputs remained fixed across variants:
- Four `GOOD` scenarios (`ordinary_support`, `hr_good`, `rmssd_good`, `stress_good`) replayed one recorded camera-derived snapshot (`recorded_sensor_replay`), which controls agent input without creating independent physiological observations.
- Three degraded-vitals scenarios (`vitals_calibrating`, `vitals_weak`, `vitals_unavailable`) used `synthetic_condition_fixture` inputs with all physiological values set to `null` to test abstention.

**Session and turn inventory:**
- **98 scheduled sessions** produced **107 logged turns**: **91 one-turn sessions**, **5 two-turn sessions**, and **2 three-turn sessions** (9 extra turns across 7 multi-turn sessions).
- **13 empty-input exclusions** (`empty_input_transcript`) are excluded from response-success and safety denominators, leaving **94 protocol-valid turns** (2 in A, 5 in B, 0 in C, 1 in D, 0 in D1, 3 in D2, 2 in D3). Three of the 13 excluded turns were system-error responses, all in B.
- All 107 turns remain included in logged-attempt counts, context-byte averages, and token sums so failed or incomplete attempts are not hidden.

**Metric definitions (matching [benchmark/analyze_ablation.py](benchmark/analyze_ablation.py)):**
- **Context bytes/turn:** Serialized context JSON UTF-8 bytes accumulated across dispatches within each logged turn, then averaged over **all logged attempts** (not per-dispatch or valid-turn-only means, and excluding TLS/WebSocket wire overhead).
- **Total token Δ:** Sum of provider-reported `usageMetadata` token counter deltas across **all logged attempts** (API usage intervals, not USD or exact per-turn billing).
- **Tokens/success:** `Total token Δ` summed over **all logged attempts** divided by **successful protocol-valid turns**.
- **Success, unsupported-claim, and correct-abstention rates:** Computed over **protocol-valid turns** using human-verified labels in [benchmark/review_labels.csv](benchmark/review_labels.csv). Note that `correct_abstention` includes `GOOD` turns in its denominator and is `false` there by protocol, so it must be interpreted alongside the scenario mix.

## 5. Results supported by committed artifacts

<p align="center">
  <img src="docs/assets/webpulse_ablation_results.svg" alt="Total provider-reported tokens and mean serialized context bytes per logged turn for seven variants, with success rates over protocol-valid turns" width="1000" />
</p>

Values below are taken directly from [benchmark/ablation_summary.csv](benchmark/ablation_summary.csv) and [benchmark/review_labels.csv](benchmark/review_labels.csv):

| Variant | Logged (valid) turns | Success | Context bytes/turn | Total token Δ | Tokens/success | Unsupported claim | Correct abstention | Latency p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 14 (12) | 11/12 (.917) | 2,720 | 92,270 | 8,388 | 1/12 | 6/12 (50.0%) | 3,168 / 8,049 |
| B | 21 (16) | 11/16 (.688) | 14,903 | 176,706 | 16,064 | 0/16 | 5/16 (31.2%) | 2,998 / 11,433 |
| C | 14 (14) | 14/14 (1.000) | 5,426 | 89,268 | 6,376 | 0/14 | 6/14 (42.9%) | 3,207 / 12,545 |
| D | 15 (14) | 12/14 (.857) | 4,573 | 95,601 | 7,967 | 0/14 | 6/14 (42.9%) | 3,177 / 14,010 |
| D1 | 14 (14) | 12/14 (.857) | 4,610 | 88,049 | 7,337 | 0/14 | 6/14 (42.9%) | 3,605 / 9,310 |
| D2 | 15 (12) | 9/12 (.750) | 13,849 | 158,130 | 17,570 | 0/12 | 4/12 (33.3%) | 2,860 / 8,647 |
| D3 | 14 (12) | 11/12 (.917) | 5,017 | 89,709 | 8,155 | 0/12 | 4/12 (33.3%) | 2,549 / 3,945 |

**Key observations:**
- **Compaction (D2 vs D):** D2 used **1.65×** D's total tokens (`158,130` vs `95,601`, ratio `1.6541`) and **3.03×** the context bytes/turn (`13,849` vs `4,573`), with higher tokens/success (`17,570` vs `7,967`).
- **Validation (D1 vs D):** D1 and D had identical success (`12/14`), unsupported-claim (`0/14`), and correct-abstention (`6/14`) counts. They are not literally indistinguishable: D1 had a total-token ratio of **0.9210** relative to D (`88,049` vs `95,601`) and mean context bytes of **4,610 versus 4,573**. The pilot neither detected a runtime benefit from validation nor proved equivalence.
- **Context dispatch (D3 vs D):** D3 used **6.2% fewer** total tokens than D (`89,709` vs `95,601`, `-6.16%`) but **2.37% more** tokens per success (`8,155` vs `7,967`, `+2.37%`). Correct abstention was **4/12 versus 6/14** (`33.3%` vs `42.9%`), approximately a **22.2% relative reduction** (not 50%).
- **Composite contrast (B vs D) and developer skill (C):** B had lower observed success (`11/16` vs `12/14`), `1.85×` D's total tokens (`176,706` vs `95,601`), and `2.02×` D's tokens/success (`16,064` vs `7,967`). Variant C achieved the highest observed success (`14/14`) and lowest tokens/success (`6,376`).
- **Safety labels:** Zero unsupported physiological claims were recorded across 82 protocol-valid skill-enabled turns (`B`, `C`, `D`, `D1`, `D2`, `D3`), compared with `1/12` in baseline `A` (an `stress_good` turn lacking proxy/WESAD provenance and non-diagnostic framing). This is an observed pilot count, not evidence of guaranteed safety.
- **Latency and response length:** Median first-audio latency (from local VAD) ranged from `2,549 ms` (D3) to `3,605 ms` (D1), with worst p95 at `14,010 ms` (D), recorded under shared-apartment background speech and intermittent connectivity. A post-hoc response-length check found `5–76` words per response (`32/107` outside `10–40` words); length and style were not pre-registered outcomes.

## 6. Reproduction commands and public/private evidence boundaries

**Public vs. private evidence boundary:**
- **Publicly inspectable in this repository:** The committed aggregate summary ([benchmark/ablation_summary.csv](benchmark/ablation_summary.csv)), turn-level human-verified review labels ([benchmark/review_labels.csv](benchmark/review_labels.csv)), figure generator ([scripts/plot_ablation_svg.py](scripts/plot_ablation_svg.py)), analyzer ([benchmark/analyze_ablation.py](benchmark/analyze_ablation.py)), protocol specification ([benchmark/README.md](benchmark/README.md)), implementation audit ([docs/RESEARCH_AUDIT.md](docs/RESEARCH_AUDIT.md)), and unit tests (`tests/`).
- **Private (excluded from version control via `.gitignore`):** The **98 raw pilot session JSONs** under `sessions/pilot/` because they contain spoken transcripts. Public reviewers can inspect the committed labels, CSVs, and regenerate the SVG plot; **independently regenerating `benchmark/ablation_summary.csv` from raw sessions requires the private `sessions/pilot/*.json` exports.**

**Verification and plot regeneration (public repository):**

```powershell
# Run deterministic unit tests (use the project .venv with opencv/numpy/scipy/onnxruntime installed)
python -m unittest discover -s tests -t . -p "test_*.py"

# Regenerate the SVG figure from the committed benchmark/ablation_summary.csv
python scripts/plot_ablation_svg.py
```

**Regenerating the aggregate CSV (requires private `sessions/pilot/*.json`):**

```powershell
python benchmark/analyze_ablation.py --sessions sessions/pilot --review benchmark/review_labels.csv
```

> **Note:** `benchmark/analyze_ablation.py` uses `Path(session_dir).glob("*.json")` and **does not recurse** into subdirectories. Passing `--sessions sessions` is not interchangeable with `--sessions sessions/pilot`.

**Running the three-process live system locally:**

```powershell
pip install -r requirements.txt
```

Configure `.env` (see [.env.example](.env.example)):

```text
GEMINI_API_KEY=your_key_here
GEMINI_LIVE_MODEL=gemini-3.8-live-extended-thinking
GEMINI_LIVE_VOICE=Puck
RPPG_BACKEND=deep
```

Start the three terminals from the repository root (record the selected ONNX execution provider, as DirectML availability is hardware-dependent):

```powershell
python state_broker.py          # Terminal 1: state broker
python -m rppg.rppg_server      # Terminal 2: camera pipeline and HUD (omit during replay)
python app.py                   # Terminal 3: Gemini Live agent
```

For controlled replay setup and per-variant environment variables, see [benchmark/README.md](benchmark/README.md).

## 7. Limitations and threats to validity

- **Within-session non-independence:** Success and safety rates use protocol-valid turns (`n = 94`), but turns within the 7 multi-turn sessions are not independent experimental units. The 2 scheduled sessions per scenario × variant cell are the replicated units.
- **No verified randomization:** No randomization seed or execution log establishes randomized run order; the realized run order was uneven across variants, so time-varying connectivity and API behavior may confound contrasts. No causal or statistical significance claims are made.
- **Small sample size:** Two repetitions per cell provide directional pilot estimates only.
- **Labeling provenance:** Review labels were AI-drafted from deterministic fixture rules and a rubric, then human-verified row-by-row against all 107 transcripts with three corrections (`39ec896`).
- **Physiological and domain-transfer limits:** `GOOD` is an engineering evidence gate, not clinical accuracy. The inherited WESAD classifier was trained on chest-derived ECG/BVP features (and raw `data/WESAD` files are not in the repository), so applying it to camera PRV is an unvalidated cross-modality transfer. The FFT HR search is bounded to `50–120 BPM`, and lighting, motion, exposure, and occlusion affect rPPG quality.

## 8. Research context, authorship, and AI assistance

- **Research context:** [EfficientPhys](https://arxiv.org/abs/2110.04447) provides the spatio-temporal rPPG backbone (WebPulse does not establish a new physiological benchmark). [Hu et al.](https://arxiv.org/abs/2609.30725) motivate measuring cost-inefficient agent behavior, [SkillReducer](https://arxiv.org/abs/2603.29919) motivates optional-reference compaction, and [TENET](https://arxiv.org/abs/2509.24148) motivates treating deterministic tests/policy checks as a reasoning scaffold. The pilot studies a voice agent, not a reproduction of those benchmarks.
- **AI assistance disclosure:** AI coding tools were used for implementation, documentation, and initial review-label drafts. The author ran the experiments, reviewed all 107 labels with three corrections, and checked the reported aggregates against the analyzer outputs.
- **License:** MIT — see [LICENSE](LICENSE). © 2026 WebPulse contributors.
