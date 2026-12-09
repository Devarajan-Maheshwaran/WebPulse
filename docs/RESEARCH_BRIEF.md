# WebPulse — Research Brief

## What is WebPulse?

WebPulse is a webcam-based wellness voice-assistant prototype. It estimates pulse-related signals from face video and uses a conservative evidence check before sharing those estimates with a voice assistant. It is not a medical device, diagnostic system or clinically validated measurement tool.

I reused the working prototype as a small testbed for a different question: **does an AI assistant follow evidence rules, and how do changes to its instructions affect measured usage and response reliability?**

## What was studied?

The assistant received scripted questions about pulse-related information. The experiments supplied controlled evidence states, including replayed examples of usable readings and synthetic weak or unavailable states. This made it possible to compare instruction setups without treating the camera pipeline as ground truth.

The work includes:
- An initial live-voice pilot comparing several instruction and context setups.
- A text-replay checkpoint comparing a developer-written instruction set with a validated and shortened candidate.
- A controlled comparison of instruction length and authorship.
- Fault-injection tests that deliberately weakened or removed rules to see whether the checks noticed.

The exact protocols and denominators are in the [full research record](../RESEARCH_RECORD.md) and the [benchmark protocol](../benchmark/README.md).

## What did I observe?

**Instruction length had the larger measured effect on usage.** In the controlled length/authorship comparison, the observed length contrast was roughly 3.4 times the authorship contrast. The estimate is descriptive, not a significance claim; the authorship comparison is also confounded with the way rules were represented.

**A numerically correct answer can still misrepresent its evidence.** In the 72-response text-replay checkpoint, all 10 physiological numeric claims matched the supplied snapshot. However, 11 responses described replayed values as if they were current readings. The system therefore needs to evaluate provenance and wording, not just whether a number matches.

**The original checks missed a realistic rule change.** A mutation that weakened the instruction to abstain escaped both checks in all three attempts. A later lexical check caught that specific mutation, but it is a wording heuristic: a rephrased version can still pass.

**The developer-written baseline remains competitive.** The experiments do not demonstrate that the proposed validated/compacted setup is superior. This negative result is part of the study, not something to hide behind implementation detail.

## What remains uncertain?

- The GOOD evidence came from one selected camera recording on one laptop. Replay tests agent behaviour, not sensor accuracy.
- Labels were drafted with AI assistance and confirmed by one author; there was no blinded independent second reviewer.
- Repetitions were intended as engineering checks, not statistical power. No statistical-significance claim is made.
- Camera pulse-rate variability is not ECG-validated HRV. The inherited stress classifier is used across a modality shift that has not been validated.
- The usage counters are provider-reported units, not verified USD costs.
- The rule checks inspect structure and declared policy behaviour. They do not prove that arbitrary natural-language instructions are safe.

## Reading the repository

- [Project overview](../README.md)
- [Full research record, including tables and figures](../RESEARCH_RECORD.md)
- [Experimental protocol and scoring details](../benchmark/README.md)
- [Implementation audit](RESEARCH_AUDIT.md)
- [References and attribution](REFERENCES.md)

The central conclusion is modest: a working voice prototype made it possible to study agent evidence handling, and the experiments exposed failures that a simple correctness score would miss. The present results do not establish a generally better agent or a validated physiological system.
