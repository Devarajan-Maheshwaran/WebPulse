> **Protocol record:** this file is the pre-registration for the `checkpoint2_bc` comparison. It records the question, planned design, predictions and declared limitations before collection, plus later amendments. It is not the current result summary; see the [research record](RESEARCH_RECORD.md) for observed outcomes and the [benchmark protocol](benchmark/README.md) for execution details.

# Pre-registration — checkpoint2_bc

Committed before data collection. Git commit: `daa77878084a2421937a781e535000ebe4975622` · Date: `2026-12-07T17:29:37Z` · Seed: 20261207

If any prediction below is added, removed or edited after the first live attempt, the edit and its timestamp must be recorded in §7. Numbers are not adjusted after the fact.

## 1. Question

Does the cost difference between an agent-synthesised skill and a developer-designed skill (open pilot: 16,064 vs 6,376 tokens per success, B vs C) arise from instruction length, from who wrote it, or from their interaction?

## 2. Design — 2 × 2 factorial

Rendered skill sizes measured before collection (`agent.skills.render_skill`), verified in commit `4b1d955`:

| | Short | Long |
| --- | --- | --- |
| **AI-generated** | `BL` — 886 / 1,209 / 960 chars | `B` — 6,063 / 6,295 / 4,931 chars |
| **Developer** | `C` — 654 / 1,171 / 727 chars | `CL` — 5,998 / 6,173 / 4,954 chars |

4 arms × 3 evidence conditions (`good`, `weak`, `unavailable`) × 4 fixed wordings × 3 repetitions = 144 attempts.

Evidence conditions, request wording, model, voice, prompt, hardware and environment held fixed across arms.

- `BL` = the same raw candidate as `B` with `optional_references` removed (`compact_skill`). Core rules, invariants and policy byte-identical to `B`.
- `CL` = the same developer skill as `C` with trace-agnostic padding added to reach `B`'s length. Core rules, invariants and policy byte-identical to `C`.

## 3. Statistics

- Length effect — mean of `(B, CL)` vs mean of `(BL, C)`.
- Author effect — mean of `(B, BL)` vs mean of `(C, CL)`.
- Interaction — `(B − BL) − (CL − C)`. Positive means the verbosity penalty is larger for AI-written skills.
- Primary outcome: tokens per successful protocol-valid turn, per arm, with *n*.
- Secondary: success rate, unsupported-claim count, correct-abstention count, mean context bytes per turn.

## 4. Predictions, stated before the run

- Length main effect is real and large. `B` should cost more than `BL`, and `CL` more than `C`, in tokens per success.
- Interaction is positive but may be small. If the pilot's 60% gap is mostly volume, `B−BL` should account for most of `B−C`, and the interaction should be modest.
- Success rate is weakly affected. I do not expect long skills to break grounding; I expect them to cost more for similar quality.
- Weak and unavailable conditions dominate the abstention counts and will swamp skill differences; per-condition reporting is required, not pooled only.

## 5. What each outcome means

| Result | Conclusion I am permitted to draw |
| --- | --- |
| Large length effect, small interaction | The pilot's gap is context volume, not guidance quality. Practical advice is "shorten your skills." |
| Small length effect, large author effect | Length is not the driver; guidance specificity or representation is. Consistent with Hu et al.'s mechanism claim. |
| Large positive interaction | Verbosity is disproportionately costly for AI-written skills — the strongest available support for the trace-specific mechanism. |
| No effect anywhere | The pilot's 60% gap does not replicate at this scale. This is a publishable negative result and will be reported as the headline. |

## 6. Known limitations, declared now

- Author is confounded with rule representation. `B`/`BL` use 8–10 structured dict rules; `C`/`CL` use 5–8 prose strings. The "author effect" is therefore an author-or-representation effect. A fourth row of arms would be needed to separate them.
- Three repetitions per cell is engineering replication, not statistical power. No hypothesis test will be reported as significant; intervals will be descriptive.
- One selected GOOD recording underlies all GOOD-condition evidence.
- Labels are AI-drafted and author-confirmed, not independently double-coded or blinded.
- Token counts are provider-reported usage units, not USD.
- This does not establish anything about physiological accuracy.

## 7. Amendments

| Timestamp | Change | Reason |
| --- | --- | --- |
| `2026-12-07T18:21:00Z` | Fixed `live_emotion_agent.py` lines 433–436 (`WEBPULSE_SKILL_MODE` allowlist) between runs and collected `CL` in a separate 36-turn pass (`2026-12-07T18:21:24Z` to `18:37:11Z`) without re-collecting `B`, `BL`, or `C`. | The initial 144-attempt run (`17:31:12Z` to `18:02:31Z`) rejected all `36/36` `CL` attempts before reaching Gemini because `developer_long` was absent from the `WEBPULSE_SKILL_MODE` allowlist. |
