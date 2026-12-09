# WebPulse

**A webcam-based voice assistant prototype, and a testbed for studying AI agent reliability.**

WebPulse uses a webcam to estimate pulse-related signals, checks whether the camera evidence is usable, and connects that information to a voice assistant. The evidence check matters: a weak or missing signal should lead the assistant to say that it cannot tell, not to invent a reading.

I first built the working prototype as a wellness-oriented voice interface. I then used it to investigate a narrower research question: **when an AI assistant is given rules about what evidence it may use, does it follow those rules—and what happens to usage and response reliability when the instructions change?**

> **Start with the [research brief](docs/RESEARCH_BRIEF.md).** It gives the question, the experiment in plain language, the main observations and the limits. The [full research record](RESEARCH_RECORD.md) contains the detailed protocols, tables and analysis.

**Project links:** [Research brief](docs/RESEARCH_BRIEF.md) · [Experimental results](RESEARCH_RECORD.md#4-key-experimental-findings) · [Implementation and reproduction](RESEARCH_RECORD.md#6-implementation) · [Research audit](docs/RESEARCH_AUDIT.md) · [Experiment protocol](benchmark/README.md) · [References](docs/REFERENCES.md)

## What the prototype does

- Uses face landmarks to follow a few regions of the face in webcam frames.
- Estimates a pulse signal and derives heart-rate and pulse-variability values.
- Assigns the evidence a state: good, weak, still calibrating or unavailable.
- Sends only permitted, current information to the voice assistant; missing or weak values are withheld.
- Rebuilds the context for each answer instead of treating an old reading as a live measurement.

This is an engineering gate, not proof that a reading is physiologically accurate. **WebPulse is not a medical device, diagnostic system or clinically validated measurement instrument.**

## What I investigated

The experiments use scripted questions and controlled, replayed sensor evidence so that different instruction setups can be compared. They examine instruction length, who authored the reusable instructions, whether simple checks catch weakened rules, and whether the assistant describes old evidence as current.

The main observations are deliberately mixed:

- **Longer instructions cost more in the measured comparison.** The observed length contrast was about 3.4 times the authorship contrast. This is descriptive, and authorship is also confounded with how the rules were represented.
- **Correct numbers do not guarantee honest use of evidence.** In the text-replay checkpoint, all 10 physiological numeric claims matched the supplied snapshot, but 11 of 72 responses still described replayed values as current.
- **The original rule checks missed a weakened abstention rule.** The fault escaped both checks in all three attempts. A later wording-based check caught the tested mutation, but a carefully reworded version can still get through.
- **The developer-written baseline remains competitive.** These experiments do not establish that the proposed setup is better.

These are observations from small engineering studies, not claims of general agent improvement. The detailed denominators, run histories and scoring rules are in the [research record](RESEARCH_RECORD.md).

## How the system is connected

```mermaid
flowchart LR
    C[Webcam] --> R[Face regions]
    R --> E[Pulse-signal model]
    E --> P[Pulse estimates]
    P --> G{Evidence check}
    G -->|Usable| M[Answer context]
    G -->|Weak or missing| S[Withhold values]
    S --> M
    M --> A[Voice assistant]
    Mic[Microphone] --> A
    A --> O[Spoken response]
```

The screenshots below are interface captures from local development runs. The displayed values are not validation data; the captions call out the implausible pulse-variability readings that led to an additional plausibility check.

<table>
<tr>
<td><img src="docs/evidence/webpulse-live-emotion-query.png" alt="WebPulse interface during a live query" /></td>
<td><img src="docs/evidence/webpulse-normal-good-signal.png" alt="WebPulse interface in a normal state" /></td>
</tr>
<tr>
<td align="center"><sub>Live-query interface capture. The displayed RMSSD value was not physiologically plausible and is not treated as a valid measurement.</sub></td>
<td align="center"><sub>Normal-state interface capture. The displayed RMSSD value was not physiologically plausible and is not treated as a valid measurement.</sub></td>
</tr>
</table>

## What the work does not show

The sensor experiment does not establish camera-measurement accuracy, clinical validity or generalization to other people and environments. The agent experiments reuse one selected camera recording for the GOOD condition, use a single author to confirm labels, and have only a small number of repetitions. The rule checks are not semantic proofs, and token counts are provider-reported usage units rather than monetary cost.

Raw transcripts and session logs remain private. Public outputs include allow-listed review labels, aggregate results and analysis code; they do not allow an outsider to reconstruct every response.

## Where to go next

- [Research brief](docs/RESEARCH_BRIEF.md) — concise explanation of the study.
- [Research and implementation record](RESEARCH_RECORD.md) — full experimental detail, figures, results, caveats and reproduction.
- [Benchmark protocol](benchmark/README.md) — how the experiments were run and scored.
- [Research implementation audit](docs/RESEARCH_AUDIT.md) — implementation history and validation boundaries.
- [References](docs/REFERENCES.md) — sources and attribution.

## Acknowledgements and license

AI coding tools assisted with implementation and documentation. The experiments and interpretation are the author's; the exact review and tool-use boundaries are recorded in the research record.

Source code is released under the [MIT License](LICENSE). Third-party model and data assets have separate provenance and licensing limits.
