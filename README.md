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

WebPulse is a local HCI research prototype that estimates pulse and pulse-rate variability from camera video, gates the resulting evidence, and exposes only qualified measurements to a voice agent. I used it to study a narrower systems question: how context dispatch and skill representation affect task success, unsupported physiological claims, and provider-reported token usage.

> Research prototype only. Not a medical device or diagnostic system.

## System overview

- **Contactless sensing:** EfficientPhys (ONNX) estimates blood-volume pulse from forehead and bilateral-cheek ROIs; median fusion produces HR and peak-based RMSSD/PRV.
- **Deterministic evidence gate:** each window is labelled `GOOD`, `CALIBRATING`, `WEAK_SIGNAL`, or `UNAVAILABLE` using ROI coverage, signal history, freshness, and SNR. Failed gates suppress physiological values rather than substituting defaults.
- **Qualified agent context:** the Gemini Live agent receives provenance-labelled measurements and an experimental CALM/NORMAL/STRESSED proxy. Camera PRV is not ECG-validated HRV, and the proxy is not a psychological stress label.
- **Auditable skills:** skill artifacts have explicit structural invariants, fixture-based policy checks, and optional-reference compaction. They are loaded per request state rather than hidden in prompt edits.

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

The broker stores the latest sanitized state. At answer time, `live_emotion_agent.py` rebuilds the context instead of reusing a rolling physiology window. The `both` policy sends speech-start and speech-end snapshots; `edge_delta` sends the start snapshot and an end update only when evidence or skill selection changed, or the previous snapshot became stale. Context messages use `turnComplete: false`, so telemetry does not trigger unsolicited model turns.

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

## Pilot design

**Project status:** Pilot completed under a protocol and analyzer committed before collection (`7829c99`, 2026-11-30; collection on 2026-12-01). The pilot comprised 98 scheduled sessions, 107 logged turns, and 94 protocol-valid turns.

- **98 scheduled sessions:** 7 scenarios × 2 repetitions × 7 variants.
- **107 logged turns:** nine extra turns across seven multi-turn sessions.
- **94 protocol-valid turns:** empty-input exclusions by variant: A=2, B=5, C=0, D=1, D1=0, D2=3, D3=2. Removing these 13 turns leaves 94 protocol-valid turns; three of the 13 were system-error responses, all in B.

All four GOOD scenarios replay one recorded camera-derived snapshot; the degraded-vitals scenarios use synthetic CALIBRATING, WEAK_SIGNAL, and UNAVAILABLE fixtures. Replay controls the agent input but does not create independent physiological observations.

| Variant | Context policy | Skill mode | Configuration role |
|---|---|---|---|
| A | `both` | `none` | No-skill baseline |
| B | `both` | `raw_candidate` | Unvalidated, uncompacted candidate |
| C | `both` | `developer` | Developer skill baseline |
| D | `edge_delta` | `validated` | Validated and compacted skill with state-delta dispatch |
| D1 | `edge_delta` | `candidate_compact` | Compaction without validation |
| D2 | `edge_delta` | `candidate_validated` | Validation without optional-reference compaction |
| D3 | `both` | `validated` | Validated/compacted skill without state-delta dispatch |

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

| Variant | Logged (valid) turns | Success | Context bytes/turn | Total token Δ | Tokens/success | Unsupported claim | Correct abstention |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 14 (12) | 11/12 (.92) | 2,720 | 92,270 | 8,388 | 1/12 | 6/12 |
| B | 21 (16) | 11/16 (.69) | 14,903 | 176,706 | 16,064 | 0/16 | 5/16 |
| C | 14 (14) | 14/14 (1.00) | 5,426 | 89,268 | 6,376 | 0/14 | 6/14 |
| D | 15 (14) | 12/14 (.86) | 4,573 | 95,601 | 7,967 | 0/14 | 6/14 |
| D1 | 14 (14) | 12/14 (.86) | 4,610 | 88,049 | 7,337 | 0/14 | 6/14 |
| D2 | 15 (12) | 9/12 (.75) | 13,849 | 158,130 | 17,570 | 0/12 | 4/12 |
| D3 | 14 (12) | 11/12 (.92) | 5,017 | 89,709 | 8,155 | 0/12 | 4/12 |

**Metric definitions.** Context bytes are serialized context JSON bytes accumulated over dispatches within a logged turn, then averaged over **all logged attempts**; they are not per-dispatch or valid-turn-only means. Total token Δ is the sum of provider-reported usage deltas over **all logged attempts**. Tokens/success divides that total by **successful protocol-valid turns**. These are API usage units, not USD or exact per-turn billing. Success, unsupported-claim, and abstention rates use protocol-valid turns. Correct abstention includes GOOD turns in its denominator and is false there by protocol, so it must be interpreted with the scenario mix.

Main observations:

- **Compaction:** D2 used 1.65× D's total tokens (158,130 vs 95,601) and 3.03× the context bytes/turn (13,849 vs 4,573). This is the cleanest compaction contrast, but it remains a small-sample observation.
- **Validation:** D1 and D had the same success, unsupported-claim, and abstention counts. D1 used 88,049 total tokens versus D's 95,601, with similar context bytes/turn. The pilot therefore did not detect a runtime benefit from validation; it did not show that the two configurations were identical.
- **Composite B-vs-D contrast:** B had lower observed success (11/16 vs 12/14), 1.85× D's total tokens, and 2.02× D's tokens/success. C had the lowest observed tokens/success (6,376).
- **Speech-end dispatch:** D3 used fewer total tokens than D (89,709 vs 95,601) but slightly more tokens/success (8,155 vs 7,967). Correct-abstention label prevalence was 4/12 versus 6/14 (33.3% versus 42.9%). Because this denominator includes GOOD turns and the retained scenario mix differs, this is not an isolated estimate of abstention capability.
- **Safety labels:** no unsupported physiological claim was recorded in 82 valid skill-enabled turns; A had one in 12. This is an observed label count, not evidence that the behavior is solved.
- **Pilot conclusion:** The results support further investigation of compact skill representations, but do not establish that the combined configuration reduces token usage without reducing response reliability. The developer-skill baseline C had the highest observed success and lowest tokens per success; the pilot does not establish an overall advantage for D.

Median first-audio latency ranged from 2,549 ms (D3) to 3,605 ms (D1); the worst p95 was 14,010 ms (D). These measurements include shared-apartment background speech and intermittent connectivity.

A post-hoc response-length analysis found 5–76 words per response and 32/107 responses outside 10–40 words. Length and style were post-hoc descriptive checks; scenario mix and within-variant variance preclude a causal interpretation.

## Validity and limitations

- Success and safety rates use valid turns, but turns within a multi-turn session are not independent experimental units. The two scheduled sessions per cell are the replicated units; their valid turns are not independent replicates. Future work should pre-specify a session-level endpoint or a clustering-aware analysis.
- The realized run order was uneven across variants. Time-varying connectivity and API behavior may therefore confound variant contrasts; no randomization-based causal claim is made.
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

## Research context

- [EfficientPhys](https://arxiv.org/abs/2110.04447) provides the spatio-temporal rPPG backbone. WebPulse does not establish a new physiological benchmark.
- [Hu et al., *Analyzing and Mitigating Cost-Inefficient Behaviors in Coding Agents*](https://arxiv.org/abs/2609.30725) (preprint, under review for publication) motivates measurement of cost-inefficient agent behavior; [SkillReducer](https://arxiv.org/abs/2603.29919) (Gao et al., preprint) motivates optional-reference compaction. The pilot studies a voice agent, not a reproduction of either coding-agent or compression benchmark.
- [TENET](https://arxiv.org/abs/2509.24148) (preprint) treats tests as executable specifications for agent code generation. Gate 2 is an analogous policy-contract check, not an evaluation of generated code.

## AI assistance

I used AI coding tools for implementation, documentation, and initial review-label drafts. I ran the experiments, reviewed all 107 labels with three corrections, and checked the reported aggregates against the analyzer outputs.

## License

MIT — see [LICENSE](LICENSE). © 2026 WebPulse contributors.
