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

<p align="center">
  <img src="docs/assets/webpulse_architecture.svg" alt="WebPulse technical architecture: three local processes (Process 1 rPPG producer and HUD host, Process 3 in-memory state broker on 127.0.0.1:5003, Process 2 Gemini Live agent) plus the single non-local hop to Google Gemini Live over one persistent WSS; camera frames stay on the machine — only microphone PCM and provenance-tagged text cross the network" width="1100" />
</p>

*The same pipeline, drawn at wire level: every box, arrow and threshold is taken from the code — `rppg/rppg_server.py` (capture → EfficientPhys ONNX → deterministic evidence gate → 1 Hz NDJSON publish), `state_broker.py` (latest-only, in-memory, never on disk), `live_emotion_agent.py` + `agent/*.py` (microphone half-duplex guard, answer-time context rebuild, dispatch policy, skill routing), and the Gemini Live session contract (setup, `realtimeInput.audio`, `clientContent` with `turnComplete: false`, `usageMetadata` deltas). See [Architecture in depth](#architecture-in-depth) for the turn timeline and the skill/ablation mechanics.*

The broker stores the latest sanitized state; at answer time `live_emotion_agent.py` rebuilds the context instead of reusing a rolling physiology window. The `both` policy sends speech-start and speech-end snapshots; `edge_delta` sends the start snapshot and an end update only when evidence or skill selection changed, or the previous snapshot became stale. Context messages use `turnComplete: false`, so telemetry never triggers unsolicited model turns.

## Architecture in depth

The one-glance figure above stays honest only if the machinery underneath it is visible too. This section drills into the two questions a careful reader always asks next: **what exactly moves between modules, and how does the model get (and get steered by) its context?** Every claim below is traceable to the files named in the figure captions.

### One turn, wire-level

<p align="center">
  <img src="docs/assets/webpulse_turn_anatomy.svg" alt="Wire-level sequence of one WebPulse turn: setup handshake, local VAD speech start forcing an ANSWER-TIME PHYSIOLOGY context dispatch with turnComplete false, half-duplex microphone chunks, asynchronous input transcription, skill re-check, server 300 ms endpointing, 24 kHz model audio out, the local 180 ms speech-end dispatch decision with edge_delta suppression, turnComplete book-keeping and HUD update" width="1100" />
</p>

*Sequence per turn. Two clocks race on purpose: the server endpoints on `silenceDurationMs: 300`, while the local speech-end context dispatches at `LOCAL_SPEECH_END_SECONDS = 0.18` — so evidence usually lands **before** generation starts, and the half-duplex guard (`agent/audio_gate.py`) plus the `should_dispatch_speech_end_context` check ensure it can never land **inside** an active response. Suppressed dispatches are not silent: `speech_end_context_suppressed` and `redundant_context_updates_suppressed` are counted per turn.*

### How the seven ablation arms are forced

<p align="center">
  <img src="docs/assets/webpulse_skill_variants.svg" alt="Skill pipeline and ablation arms: offline candidate JSON files pass Gate 1 structural faithfulness and Gate 2 deterministic policy-contract checks, optional references are stripped by compact_skill, and render_skill emits plain background text inside the clientContent message; the table shows arms A, B, C, D, D1, D2, D3 mapped to context policy and skill mode" width="1100" />
</p>

*Skills are data, not tools — there is no function calling anywhere in this stack. A candidate must survive two deterministic gates (structural invariant check, then a four-case policy contract) before it is promoted, and even then it reaches the model as inert text framed by the system instruction. Which arm runs is decided by `WEBPULSE_SKILL_MODE` / `WEBPULSE_CONTEXT_POLICY` before the process boots; the model cannot switch arms, and the gates are structural/policy checks, not a natural-language proof — response review stays human.*

### Wire map — what moves, over which channel

| Hop | Transport & message shape | What moves (and where defined) |
|---|---|---|
| P1 → P3 | TCP `127.0.0.1:5003` · NDJSON · `{"type":"publish","state":{…}}` @ 1 Hz | `timestamp_unix`, `heart_rate`, `hrv` (RMSSD), `arousal`, `stress_state` + `stress_classifier_{source,confidence,raw_label}`, `quality_status`/`quality_reason`, `snr_db`, `roi_count`/`roi_names`, `backend_used`, `execution_provider`, `near_hr_search_limit`, `roi_hr_estimates_bpm`/`roi_hr_spread_bpm` · `rppg/rppg_server.py` `StateBrokerPublisher` (queue ≤ 2, latest-wins, daemon thread) |
| P3 → P2 | TCP · `{"type":"subscribe"}` → immediate latest state, then one push per publish | The same state object · `state_broker.py` `StateStore` — latest-only in memory, **never written to disk** |
| P2 ↔ P1 | TCP `127.0.0.1:5001` · NDJSON | P2 sends `hud_update` (`transcript`, `llm_response`, `valence`, `emotion_label`, `stress_label`, `roi_count`); P1 hosts the metrics broadcast + renders the overlay (`rppg/hud.py`) |
| P2 → Gemini | WSS `…/BidiGenerateContent` · `setup` once → `setupComplete` | model `gemini-3.8-live-extended-thinking` · `responseModalities: ["AUDIO"]` · `thinkingLevel: "MEDIUM"` · voice `Puck` · `inputAudioTranscription`/`outputAudioTranscription` · `automaticActivityDetection` `{prefixPaddingMs: 20, silenceDurationMs: 300}` · `systemInstruction` = `wellness_prompt_v4_calibrated_affect` |
| P2 → Gemini | WSS · `realtimeInput.audio` | 40 ms int16 PCM @ 16 kHz, base64 — only while the half-duplex guard passes (`agent/audio_gate.py`) |
| P2 → Gemini | WSS · `clientContent` · `turnComplete: false` | `ANSWER-TIME PHYSIOLOGY (reason; do not answer): {…}` compact JSON, plus `ACTIVE WEBPULSE SKILL: …` when skill routing is enabled; reasons `speech_start` · `speech_end` · `intent_update` · `agent/evidence_context.py`, `agent/telemetry.py` |
| Gemini → P2 | WSS · `serverContent` | `modelTurn.parts[].inlineData.data` (native-audio PCM 24 kHz base64 → playback FIFO → speaker) · `inputTranscription`/`outputTranscription` · `interrupted` (→ `playback.clear()`) · `generationComplete` · `turnComplete` · `goAway` |
| Gemini → P2 | WSS · `usageMetadata` | session-cumulative snapshot; per-turn **delta** against the previous turn (`session_cumulative_snapshot_delta`) — never converted to USD |
| P2 → disk | `sessions/session_*.json` + `.csv` | transcripts, per-dispatch audits (`reason`, UTF-8 bytes, snapshot as sent), usage deltas — local only, git-ignored |

### Engineering principles the code actually enforces

1. **GOOD-only physiological coupling.** The deterministic gate (`rppg/evidence_gate.py`) is the single path by which vitals may influence the agent. Non-GOOD ⇒ HR/RMSSD/arousal/stress are null in the context — never “last known value”.
2. **Answer-time rebuild.** Context is rebuilt from `current_state` at dispatch (`max_age_seconds = 3.0`); a stale GOOD reading cannot survive in a prompt.
3. **Telemetry is never a turn.** Every context message carries `turnComplete: false`; only user speech (server AAD, 300 ms) opens a model turn.
4. **Half-duplex echo discipline.** While the model speaks, during queued playback, or within 0.8 s of its end, microphone chunks are drained but never forwarded, and speech-end context is suppressed rather than injected mid-response.
5. **Provenance before numbers.** Every physiological value carries `evidence_source` (`camera_live` / `recorded_sensor_replay` / `synthetic_condition_fixture`), `evidence_reason` and `evidence_age_seconds`; missing values are null, not zero or neutral.
6. **Signed, deduplicated dispatch.** `context_dispatch_signature` (sorted context minus age) decides whether anything changed; bytes are counted as UTF-8 of the `clientContent` JSON; telemetry commits only after `ws.send` succeeds.
7. **Skills are gated data.** Two deterministic gates and optional-reference compaction decide what skill text (if any) is appended; selection is safety-first and quality-conditioned (`weak_signal_response` when not GOOD).
8. **Cost accounted without price fiction.** Token deltas come from cumulative `usageMetadata`; context bytes exclude WebSocket/TLS overhead; no dollar figure is reported without independently verified pricing.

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
