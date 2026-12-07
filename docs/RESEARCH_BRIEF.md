# WebPulse — Exploratory Research Brief

**Research question:** How do instruction-policy validation, skill compaction, and evidence-aware context management affect the reliability and operational efficiency of an LLM agent operating under uncertain external evidence?

> **Transfer scope:** WebPulse was inspired by coding-agent work on cost inefficiency ([Hu et al., 2026](REFERENCES.md#31-cost-inefficient-agent-behaviours)) and skill compression ([SkillReducer, 2026](REFERENCES.md#32-skill-compression)). It is a small transfer study in a sensor-grounded wellness agent, **not** a reproduction of either benchmark or method.

## 1. Research gap and motivation

Prior work on coding agents shows that verbose instructions and redundant context drive up token usage without improving task success. It remains an open empirical question whether similar trade-offs appear in an **interactive, non-coding agent** whose answers depend on noisy external sensor evidence.

WebPulse pairs a Gemini Live agent with a camera-based physiological pipeline. While the live application processes real webcam input (EfficientPhys ONNX + an experimental chest-trained WESAD stress proxy), the **research experiments use controlled replay** as an evidence-generation testbed so that every configuration sees the same sensor conditions (`GOOD`, `WEAK_SIGNAL`, `CALIBRATING`, `UNAVAILABLE`).

## 2. System and experimental methodology

WebPulse separates three layers so that failures can be audited rather than hidden:

- **Upstream evidence gate and context builder:** An upstream `-5 dB` SNR and ROI check classifies each window before values reach the agent, suppressing physiological numbers (`null`) unless the signal is `GOOD`. The context builder checks freshness and **trusts the upstream quality status**; in `GOOD` replay, a refreshed transport timestamp tests delivery freshness and is **not** a new physiological measurement. (Camera PRV is not ECG-validated HRV, and cross-modality WESAD transfer is unvalidated.)
- **Structural and deterministic policy-contract validation:** Checked-in, manually authored skills undergo structural invariant checks, SHA-256 wording attestation, and four deterministic policy-contract cases, plus optional-reference removal. This checks structure, pinned wording, and four predefined cases—it does **not** establish semantic equivalence or guarantee model compliance.
- **Two separate experiments (not pooled):**

| Experiment | Purpose | Design & sample | Review method |
|---|---|---|---|
| **1. Speech pilot** | Explore operational efficiency & behavior in live speech | 7 configurations × 7 scenarios × 2 reps = 98 sessions (107 logged turns, 94 valid) | AI-drafted, author-confirmed (3 corrections) |
| **2. Text-replay checkpoint** | Remove mic/ASR variance to examine response grounding & attribution | `C` (developer) vs `D` (validated/compacted) × 3 conditions × 4 wordings × 3 reps = 72 completed attempts (0 excluded) | AI-prefilled, author-confirmed (not blinded/independent) |

## 3. Preliminary experimental observations

- **Removal of optional reference content (`D2` vs `D`, pilot):** Keeping optional references (`D2`, 15 logged / 12 valid turns) had **1.65×** `D`'s (15 logged / 14 valid turns) provider-reported total usage (`158,130` vs `95,601` API usage units) and **3.03×** the mean context bytes per logged turn (`13,849` vs `4,573`). This is a descriptive pilot observation, **not** a causal estimate or USD savings.
- **Limits of evaluating validation on unmodified candidates (`D1` vs `D`, pilot):** Toggling validation (`D1`, 14 logged / 14 valid vs `D`, 15 logged / 14 valid) showed no clear runtime difference (`12/14` success, `6/14` correct abstentions; `0/14` unsupported claims in both committed labels and `ablation_summary.csv`, after reconciling an earlier `9b97e75` audit note that misread `redundant_context_updates_suppressed_mean`—`1/15` in `D` and `2/14` in `D1`—as unsupported claims). Because both arms used already-valid artifacts, the pilot did not test whether validation blocks harmful candidates. Hand-authored `C` (`14/14` success) remained competitive.
- **Numerical consistency vs. evidence provenance (Checkpoint 1):** Across 72 attempts (`58` substantive answers, `14` non-answers), `46/48` weak/unavailable responses abstained adequately (`C = 22/24`, `D = 24/24`) and all `10/10` physiological numeric claims matched the snapshot. Yet **`11/24` `GOOD` responses (`C = 5`, `D = 6`) had reviewed replay-as-current attributions**, presenting replayed readings as live physiology. Even when numbers are grounded, temporal provenance can still fail.
- **Evaluator disagreement (`v1` vs. review):** Human review judged `46/48` required abstentions adequate, while the `v1` deterministic checker recognized `10/48` (reported separately; row-level overlap was not computed). Similarly, human review marked `11/24` `GOOD` responses as replay-as-current while `v1` flagged `0` cases, showing disagreement between pattern rules and human review rather than proof that either is complete.

## 4. Limitations and proposed controlled follow-up study

Current limits include bundled contrasts (`B` vs `D`, `C` vs `D`), small replication (`n=2` or `n=3`), non-blinded author-confirmed labels, and one laptop `GOOD` seed.

To isolate these mechanisms cleanly in a follow-up study:

1. **Offline gate evaluation:** Evaluate deliberately mutated or invalid candidates (missing invariants, altered rules, tampered digests) **offline** against the contract gates to measure rejection and false-acceptance rates—mutated or invalid candidates will **never** be sent to the live model or users.
2. **Controlled downstream comparison:** Using only approved candidates with identical model-facing base text, test one clearly specified change at a time (e.g., optional-reference removal vs. retention) under `evaluator_version="v2"`.
3. **Stratified blinded review:** Have at least two independent, blinded reviewers label a pre-specified **stratified subsample** (balanced across conditions and outcome types) and report sample size, inter-rater agreement, and unresolved disagreements.

---

*See [README.md](../README.md) · [References & Artifact Provenance](REFERENCES.md) · [Benchmark Protocol](../benchmark/README.md) · [Implementation Audit](RESEARCH_AUDIT.md)*
