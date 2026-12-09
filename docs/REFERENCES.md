> **Reader's guide:** this bibliography records sources and attribution, including what each cited work does *not* establish for WebPulse. For the project itself, start with the [root README](../README.md); for the study in plain language, see the [research brief](RESEARCH_BRIEF.md); for the complete results and claim boundaries, see the [research record](../RESEARCH_RECORD.md).

# References and attribution

This file is the bibliography of record for WebPulse. The root
[`README.md`](../README.md) links here rather than carrying full citations; the
[`benchmark/README.md`](../benchmark/README.md) operational document assumes
these entries.

**How this list was built.** Every entry was checked against a publisher,
conference, arXiv or dataset record rather than a search snippet. Where two
records disagree (page ranges, title wording), both are given. Where a detail
could not be established, this file says so instead of guessing. Verification
date: 2026-12-07.

**Scope rule.** A source appears here only if its mechanism, weights, dataset or
argument is used by code or protocol that actually shipped in this repository.
Work that merely motivated the design — TENET, USEagent, AgentDiet, *The Hidden
Costs of Forgetting*, CAST-Phys, SympCam, CleanerPPG and the CMER reviews — is
deliberately not cited, because none of it is implemented and citing it would
imply a lineage that does not exist.

**Preprint status.** The three agent papers in §3 (items 8–10 of the root README
table) are arXiv preprints. Their identifiers are stable and their content was
read at the listed version, but they are **not** peer-reviewed publications, and
this repository does not assert that any of them has been accepted anywhere.

---

## 1. Camera-based physiological sensing

### 1.1 EfficientPhys

- **Title (version of record):** *EfficientPhys: Enabling Simple, Fast and
  Accurate Camera-Based Cardiac Measurement*
- **Title (arXiv v1–v3):** *EfficientPhys: Enabling Simple, Fast and Accurate
  Camera-Based Vitals Measurement*
- **Authors:** Xin Liu, Brian Hill, Ziheng Jiang, Shwetak Patel, Daniel McDuff
- **Venue:** IEEE/CVF Winter Conference on Applications of Computer Vision
  (WACV) 2023. CVF proceedings pagination pp. 5008–5017; IEEE Xplore record
  pp. 4997–5006.
- **Identifier:** DOI [10.1109/WACV56688.2023.00498](https://doi.org/10.1109/WACV56688.2023.00498);
  preprint [arXiv:2110.04447](https://arxiv.org/abs/2110.04447)
- **Status:** peer-reviewed conference paper.
- **What it informs:** the neural architecture family used for
  blood-volume-pulse estimation from ROI frame stacks
  (`rppg/deep_engine.py`), and the PyTorch reference implementation kept under
  `experiments/reference/efficientphys_torch.py`. The paper's contribution is a
  preprocessing-free, mobile-oriented model family (EfficientPhys-C and
  EfficientPhys-T); WebPulse uses one ONNX export of that family as a signal
  estimator inside a larger pipeline.
- **What it does NOT establish about WebPulse:**
  - It does not validate WebPulse's camera pipeline, its ROI selection, its
    median-fusion step, or its HR/PRV derivations. The paper reports accuracy on
    public benchmark datasets with their own capture protocols; WebPulse runs on
    one laptop webcam in an apartment.
  - It does not establish that the particular ONNX file in `weights/` is a
    faithful or licensed export of the published model (see §4). Weights were
    sourced from [`ubicomplab/rPPG-Toolbox`](https://github.com/ubicomplab/rPPG-Toolbox).
  - EfficientPhys removes face-detection and normalization preprocessing inside
    the network; WebPulse still performs its own landmark and ROI crops, so the
    "preprocessing-free" property is not inherited end-to-end.
  - Nothing here is a clinical or diagnostic claim. Camera-derived PRV is not
    ECG-validated HRV.

### 1.2 rPPG-Toolbox

- **Title:** *rPPG-Toolbox: Deep Remote PPG Toolbox*
- **Authors:** Xin Liu, Girish Narayanswamy, Akshay Paruchuri, Xiaoyu Zhang,
  Jiankai Tang, Yuzhe Zhang, Roni Sengupta, Shwetak Patel, Yuntao Wang, Daniel
  McDuff. (The arXiv v3 listing gives the same ten authors in a slightly
  different order and names the seventh author Soumyadip Sengupta; the NeurIPS
  record above is the version cited here.)
- **Venue:** Advances in Neural Information Processing Systems 36 (NeurIPS 2023),
  Datasets and Benchmarks track, pp. 68485–68510.
- **Identifier:** DOI [10.52202/075280-2995](https://doi.org/10.52202/075280-2995),
  resolved on 2026-12-07 to the NeurIPS 36 proceedings record;
  preprint [arXiv:2210.00716](https://arxiv.org/abs/2210.00716)
- **Status:** peer-reviewed (Datasets & Benchmarks track); accompanying open
  software repository.
- **What it informs:** the architecture attribution for the ONNX model family
  in the README. WebPulse does not use the toolbox itself, its released
  checkpoints or its evaluation harness (the ONNX file is not one of the
  toolbox's published `.pth` checkpoints; see §4).
- **What it does NOT establish about WebPulse:**
  - WebPulse does not run the toolbox's benchmarking protocol, dataset loaders,
    or unsupervised/self-supervised baselines, so no cross-dataset accuracy
    number from the toolbox applies here.
  - Using a toolbox export does not transfer the toolbox's reported results to
    WebPulse's webcam or conditions.
  - The toolbox's Responsible AI Source Code License 1.1 is not a licence to
    redistribute this repository's ONNX file, which cannot be traced to any
    released checkpoint; see §4.

### 1.3 Remote-PPG signal model

- **Title:** *Algorithmic Principles of Remote PPG*
- **Authors:** Wenjin Wang, Albertus C. den Brinker, Sander Stuijk, Gerard de Haan
- **Venue:** IEEE Transactions on Biomedical Engineering 64(7):1479–1491, 2017.
- **Identifier:** DOI [10.1109/TBME.2016.2609282](https://doi.org/10.1109/TBME.2016.2609282)
- **Status:** peer-reviewed journal article.
- **What it informs:** the classical fallback path — green-channel and
  POS-style extraction with a 0.7–3.0 Hz bandpass in `rppg/signal_proc.py`.
- **What it does NOT establish about WebPulse:**
  - The dichromatic model's assumptions (diffuse reflection dominance, limited
    motion, stable illumination) are exactly what a casual webcam session
    violates; the paper does not license claims of accuracy under motion,
    occlusion or poor exposure.
  - It provides no HRV/PRV validity claim, and no affect or stress inference.
  - WebPulse's implementation is a reduced adaptation, not a verified
    reimplementation of the paper's full pipeline.

### 1.4 HRV features and affect

- **Title:** *Constructing an Emotion Estimation Model Based on EEG/HRV Indexes
  Using Feature Extraction and Feature Selection Algorithms*
- **Authors:** Yuki Suzuki, Tipporn Laohakangvalvit, Yuri Matsubara, Midori Sugaya
- **Venue:** *Sensors* 21(9):2910, 2021.
- **Identifier:** DOI [10.3390/s21092910](https://doi.org/10.3390/s21092910)
- **Status:** peer-reviewed journal article (open access).
- **What it informs:** the RMSSD→arousal mapping and the CALM/NORMAL/STRESSED
  thresholds in `rppg/hrv.py`, and the empirical threshold helper
  (`experiments/calibrate_hrv.py`, cited in-code as "Sugaya Lab").
- **What it does NOT establish about WebPulse:**
  - The paper's features come from EEG and (wearable) HRV in a controlled
    protocol; it does not validate camera-derived PRV as a substitute.
  - The thresholds here are adapted, not the paper's fitted model; no
    subject-independent validation was performed.
  - No clinical or psychological interpretation of the resulting labels is
    supported; they are a coarse arousal proxy.

### 1.5 Camera PRV and dimensional affect

- **Title:** *Dimensional emotion recognition from camera-based pulse rate
  variability (PRV) features*
- **Authors:** Zhou, Schinle, Stork
- **Venue:** *Methods* 218:224–232, 2023.
- **Identifier:** DOI [10.1016/j.ymeth.2023.08.014](https://doi.org/10.1016/j.ymeth.2023.08.014)
- **Status:** peer-reviewed journal article.
- **What it informs:** the framing of PRV as an arousal proxy feeding the
  evidence-gated affect pipeline, and the decision to keep the affect output
  two-dimensional.
- **What it does NOT establish about WebPulse:**
  - It does not validate WebPulse's classifier, thresholds or labels; the
    paper trains its own models on its own protocol.
  - It does not show that camera PRV equals ECG HRV, nor that coarse affect
    labels are reliable for an individual user in an uncontrolled setting.

### 1.6 WESAD

- **Title:** *Introducing WESAD, a Multimodal Dataset for Wearable Stress and
  Affect Detection*
- **Authors:** Philip Schmidt, Attila Reiss, Robert Duerichen, Claus Marberger,
  Kristof Van Laerhoven
- **Venue:** Proceedings of the 20th ACM International Conference on Multimodal
  Interaction (ICMI '18), pp. 400–408, 2018.
- **Identifier:** DOI [10.1145/3242969.3242985](https://doi.org/10.1145/3242969.3242985)
- **Status:** peer-reviewed conference paper; public dataset with its own
  documentation and licence.
- **What it informs:** the `RandomForest` stress classifier trained on
  chest-ECG-derived HRV features (`fusion/train_wesad_classifier.py`) and used as
  an experimental stress proxy behind the evidence gate.
- **What it does NOT establish about WebPulse:**
  - **This is a cross-modality transfer.** WESAD's labels and features come from
    laboratory wearables (chest ECG/BVP, EDA, EMG, respiration, temperature,
    accelerometer, plus a wrist device) on a small lab cohort under scripted
    stress/amusement/meditation conditions. WebPulse applies the classifier to
    camera-derived PRV features from a different population, sensor and
    environment. Subject-independent transfer of *that* mapping was not
    validated here.
  - Inheriting a dataset's model card does not validate WebPulse's application
    of it, and the class labels are not clinical stress diagnoses.
  - The dataset's own licence and citation terms apply to any redistribution of
    derived models; see §4.

---

## 2. Affect model

- **Title:** *A Circumplex Model of Affect*
- **Author:** James A. Russell
- **Venue:** *Journal of Personality and Social Psychology* 39(6):1161–1178, 1980.
- **Identifier:** DOI [10.1037/h0077714](https://doi.org/10.1037/h0077714)
- **Status:** peer-reviewed journal article.
- **What it informs:** the valence × arousal organization used by
  `fusion/emotion.py` and by the two-dimensional labels in the review rubrics.
- **What it does NOT establish about WebPulse:**
  - It is a psychological model of affect structure, not a measurement
    instrument; it says nothing about whether webcam PRV can estimate either
    axis.
  - WebPulse's axis values are engineering proxies, not psychometric scores.

---

## 3. Agent reliability, skills and cost

### 3.1 Cost-inefficient agent behaviours

- **Title:** *Analyzing and Mitigating Cost-Inefficient Behaviors in Coding
  Agents*
- **Authors:** Hu, Jiang, Liang, Dey, Wu, Tan (Purdue University)
- **Identifier:** [arXiv:2609.30725](https://arxiv.org/abs/2609.30725), v3,
  12 October 2026.
- **Status:** **preprint**, under review at the time of writing; not
  peer-reviewed. The repository does not assert acceptance.
- **What it informs:** the conceptual contrast between developer-authored and
  agent-generated skills, the B/C/D comparison, and the decision to measure
  context-dispatch overhead explicitly (`both` vs `edge_delta`).
- **What it does NOT establish about WebPulse:**
  - **WebPulse is not a reproduction of this work.** It is a transfer of the
    *question* (do validated, compact skills change agent behaviour and cost?) to
    a voice agent over replayed sensor evidence. Different domain, different
    model, different tasks, no shared harness.
  - The paper's cost analysis concerns coding agents and their tool loops; its
    specific findings are not evidence for anything in §4 of the root README.
  - Preprint status means its conclusions may change; WebPulse cites it as
    motivation, not as a validated baseline.

### 3.2 Skill compression

- **Title:** *SkillReducer: Optimizing LLM Agent Skills for Token Efficiency*
- **Authors:** Gao, Li, Yuan, Ji, Ma, Wang
- **Identifier:** [arXiv:2603.29919](https://arxiv.org/abs/2603.29919), v2,
  24 June 2026.
- **Status:** **preprint**; not peer-reviewed.
- **What it informs:** the shape of the D1/D2 ablation split, the
  optional-reference stripping in `compact_skill()`, and the design of Gate 1
  (`check_faithfulness`) and Gate 2 (`evaluate_skill_scenarios`).
- **What it does NOT establish about WebPulse:**
  - **WebPulse's compaction is narrower.** `compact_skill()` removes optional
    reference strings; it does not implement routing-description optimization,
    delta-debugging, progressive disclosure or the paper's functional-equivalence
    search. The root README's "compaction" refers to this single operation.
  - The paper's validation machinery is not reproduced; Gate 1/2 are structural
    and policy-contract checks, not a semantic equivalence proof.
  - Its token-efficiency results are for coding-agent skills; the effect sizes
    observed in the WebPulse pilot are not a confirmation of them.

### 3.3 Token reduction versus cost reduction

- **Title:** *Token Reduction Is Not Cost Reduction: An Empirical Study of
  End-to-End Efficiency in API-Based Coding Agents*
- **Authors:** Weinberger, Hozez
- **Identifier:** [arXiv:2607.12161](https://arxiv.org/abs/2607.12161), v5,
  12 August 2026.
- **Status:** **preprint**; not peer-reviewed.
- **What it informs:** the analyzer's refusal to report USD figures. WebPulse
  reports provider-reported usage units and a success-adjusted ratio
  (`total_tokens_per_success`), because raw token counts do not imply billing
  savings.
- **What it does NOT establish about WebPulse:**
  - It does not provide WebPulse's pricing, cache behaviour or billing model;
    no dollar figure here is derived from it, and none is claimed.
  - Its coding-agent cost taxonomy (cache discounts, re-fetch loops) does not
    transfer directly to streaming voice sessions, where audio tokens, session
    duration and reconnect behaviour dominate.

---

## 4. Model and data artifacts with unresolved provenance

Two artifacts are used but are **not** fully documented in this repository. They
are recorded here because a reviewer should know the boundary.

1. **`weights/efficientphys.onnx`** (31,494,048 bytes; SHA-256
   `257105c8e791890b840a2b0ff5418eec47b742594ae99036dad60f9299a636ea`, added in
   `e427734`). A third-party ONNX export
   of an EfficientPhys-family model, used through `onnxruntime` (DirectML or
   CPU). The repository contains the file and a PyTorch architecture reference
   under `experiments/reference/`, but **no export script, conversion commit,
   training provenance or licence statement for the binary**.
   - **What the file itself records.** Its ONNX metadata names the producer
     `pytorch` and a graph `main_graph`, with no model doc string, no custom
     metadata and no meaningful graph version; its interface is a float input
     `video_frames` of shape `[num_frames, 3, 72, 72]` and a float output
     `bvp_pred` of shape `[output_samples, 1]`. That is consistent with a
     `torch.onnx.export` conversion but identifies no upstream checkpoint,
     variant, dataset or training run.
   - **What upstream publishes.** The rPPG-Toolbox repository distributes
     PyTorch `.pth` checkpoints under `final_model_release/` (for example
     `UBFC-rPPG_EfficientPhys.pth`, ≈8.26 MB) and no ONNX model. This binary is
     therefore **not** a file that can be matched to any released artifact, and
     it is at ≈3.6× the ≈8.6 MB size implied by the in-repo reference
     architecture at the runtime's 10-frame/72 px configuration. No conclusion
     is drawn about which variant it is.
   - **Licence.** The rPPG-Toolbox is released under the Responsible Artificial
     Intelligence Source Code License 1.1 (a use-restricted licence, not MIT or
     Apache-2.0). That licence governs the toolbox source and its `.pth`
     checkpoints; it does not by itself grant redistribution rights for a
     converted binary from an unidentified source, and the WACV/IEEE copyright
     on the EfficientPhys paper grants none.
   - **Recommended treatment.** Until provenance is closed, treat this file as a
     local, unlicensed artifact: keep it in place (the pipeline needs it), do
     not delete or move it, and **do not include it in any public release,
     archive or redistributable bundle** of this repository. To publish, either
     obtain the source export and its licence/permission in writing and record
     the upstream commit plus conversion command, or ship a small conversion
     script and let each user convert a checkpoint they obtain themselves under
     the toolbox licence. Do not describe this file as "the published
     EfficientPhys model" or as "the rPPG-Toolbox conversion".
2. **The WESAD-trained classifier** (`fusion/models/wesad_hrv_classifier.pkl`;
   SHA-256 `3d838aa41cab0c35852d482abf2e75411dbe39b5a2e3a80a0b07c2a849351597`,
   added in `e427734`). Trained locally on WESAD-derived HRV
   features by `fusion/train_wesad_classifier.py` using a random 30 s window
   split (5 s step, risk of adjacent-window leakage; not subject-independent);
   loaded at runtime with `pickle.load` (`fusion/wesad_classifier.py`), which
   assumes a trusted, provenance-verified local file. The dataset's citation and
   licence terms govern derived models; the cross-modality caveat in §1.6
   applies to every use.
3. **`weights/face_landmarker.task`** is a MediaPipe face-landmark model bundle;
   its own upstream licence applies.

If these artifacts are to be redistributed or cited in a paper, the provenance
gaps above must be closed first (an export script plus a recorded upstream
commit and licence).

---

## 5. Citation practice for this repository

- Cite the **DOI** for the WACV, TBME, ICMI and journal entries; cite the
  **arXiv identifier with version** for the §3 preprints, and label them as
  preprints in any write-up.
- Do not describe the ONNX weights as the authors' released model (§4).
- Do not cite WESAD as validating camera-based PRV (§1.6), and do not cite
  EfficientPhys as validating WebPulse's camera pipeline (§1.1).
- When the pilot or checkpoint is discussed, cite the repository's own protocol
  documents ([`benchmark/README.md`](../benchmark/README.md),
  [`docs/RESEARCH_AUDIT.md`](RESEARCH_AUDIT.md)) rather than these references:
  none of the sources above reports WebPulse's measurements.
