# WebPulse — Research Brief

**Question.** Do verifiable instruction-policy contracts and evidence-aware
context management improve an LLM agent's grounding, abstention and token
efficiency compared with carefully developer-written instructions?

**Transfer scope.** A camera-based wellness voice agent reused as a
controlled-evidence testbed: a small transfer study, not a reproduction, of
published work on cost-inefficient agents and skill compression
([REFERENCES.md](REFERENCES.md)).

## Design

Scripted physiological questions over *replayed* evidence, so every configuration
sees the same `GOOD`/`WEAK_SIGNAL`/`CALIBRATING`/`UNAVAILABLE` conditions; only
the instruction artifact and dispatch policy vary. Four stages: a
7-configuration pilot (107 turns, 94 valid, 2 reps per cell), a `C`-vs-`D` text
replay (72 responses), a 2 × 2 length × authorship factorial (`B`, `BL`, `C`,
`CL`; 136 of 144 scheduled), and 18 fault-injection attempts.

## Findings

1. **The gates missed a plausible fault (headline).** A rule-weakening mutation
   that left every policy boolean intact escaped both gates `3/3`, while two
   structural faults were caught `3/3`. A post-hoc lexical check now rejects it
   `3/3` and passes all three unmutated candidates; it is a wording heuristic,
   not a semantic guarantee — a crafted leak-free rewording still passes,
   asserted by a test.
2. **Length showed a larger observed effect than authorship:** roughly 3.4× the
   authorship contrast in tokens per completed attempt, with a small positive
   interaction, descriptive only. The short developer-written skill matched the
   long AI skill on pass rate at the lowest cost per pass, so "validated pipeline
   beats hand-written instructions" is not supported.
3. **Grounding is not provenance.** All `10/10` physiological numeric claims
   matched the snapshot, yet `11/72` responses (`11/24` `GOOD`) presented
   replayed values as current. The original pass rule hid it; adding a
   misattribution rule lowers `B` to `33/34` and `BL` to `31/33`, leaving `C` and
   `CL` unchanged.
4. **Rule-based evaluators disagree with review both ways:** a phrase list found
   `10/48` adequate abstentions and `0` of the `11` replay-as-current responses,
   so deterministic and human counts are never pooled.

## Limits

- **One labeler, no second rater.** `11` of `136` Checkpoint 2 rows were edited,
  `125` accepted the draft unchanged; no agreement statistic exists.
- Engineering replication only (two or three reps per cell), one `GOOD` seed from
  one laptop, no significance testing.
- Replay tests evidence handling, not measurement: camera PRV is not ECG HRV, and
  the stress classifier transfers across modalities without validation.
- The ONNX weights are a third-party artifact of unrecorded conversion.

Whether these effects survive a second rater, a second seed and skills authored by a different hand remains open.

*See [README.md](../README.md) · [References](REFERENCES.md) · [Protocol](../benchmark/README.md) · [Audit](RESEARCH_AUDIT.md)*
