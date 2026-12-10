# Phase 2 & Phase 3 Results and Phase 4 Readiness Review

**Project:** Video-studio-2  
**Review date:** 2026-12-10  
**Status:** Phases 2 and 3 complete; Phase 4 not started  
**Purpose:** Consolidate verified test results, document the current model boundaries, and define the technical questions that must be answered before a new-frame/scene generator is designed.

## 1. Executive summary

Both approved research tracks completed successfully on GitHub Actions.

- **FrameGen Phase 2:** The 24,000-step model beat its paired 12,000-step control on the held-out test split for both seeds. Mean improvement over the repeat-last-observed-frame baseline was **26.26% at 24k**, versus **16.73% at 12k**.
- **PairFlow Phase 3:** The two fresh v8 runs achieved **40.51%** and **41.14%** lower test endpoint error (EPE) than the zero-flow baseline, averaging **40.83%**. This is close to the earlier v8 baseline average of approximately **40.27%**.
- These are encouraging, controlled results on a small synthetic dataset. They do **not** establish real-world video-generation capability, broad generalization, scientific novelty, or production readiness.
- The two models solve different supporting tasks. FrameGen predicts future RGB frames autoregressively; PairFlow estimates backward optical flow. Neither is a prompt-driven video generator.

## 2. Phase 2 — FrameGen controlled 24k experiment

**Workflow:** [BUORIN Phase 2 - FrameGen 24k Controlled Training](https://github.com/buorojeffery1-a11y/Video-studio-2/actions/runs/48570635346)  
**Run ID:** 48570635346  
**Outcome:** All four jobs succeeded.  
**Workflow configuration:** 96×96 RGB, history 2, prediction horizon 3, batch size 4, learning rate 0.0001, CPU training. Each 12k/24k pair used the same seed and same held-out test clips.

### Held-out test results

| Seed | 12k control improvement | 24k improvement | 12k MAE | 24k MAE | 12k PSNR | 24k PSNR |
|---|---:|---:|---:|---:|---:|---:|
| 20261222 | 14.60% | 25.62% | 0.013329 | 0.011609 | 29.71 dB | 30.25 dB |
| 20261223 | 18.86% | 26.91% | 0.012664 | 0.011407 | 29.69 dB | 30.37 dB |
| **Mean** | **16.73%** | **26.26%** | **0.012996** | **0.011508** | **29.70 dB** | **30.31 dB** |

Across these paired runs, 24k training reduced mean test MAE by approximately **11.45%** relative to the 12k controls. It also improved the repeat-last-frame-relative score in both seed pairs.

### Interpretation

The 24k configuration is the best-supported FrameGen training setting for this specific history-2 / horizon-3 task so far. The direction of the result is consistent across two paired seeds. However, two seeds are still a small sample; this is evidence for continuing with the configuration as a research baseline, not proof that longer training always helps.

The task predicts three future frames from two observed frames by repeatedly feeding predictions back into the model. Error can accumulate across the prediction horizon. The aggregate score should not be interpreted as equal quality at every future step.

### Reproducibility

- Workflow: https://github.com/buorojeffery1-a11y/Video-studio-2/actions/runs/48570635346
- 24k seed 20261222 artifact: 16439081279
- 24k seed 20261223 artifact: 16439698141
- 12k seed 20261222 artifact: 16424019197
- 12k seed 20261223 artifact: 16425085775

GitHub Actions artifacts have limited retention. Download and archive checkpoints and raw evaluation JSON files before expiry if they are to be retained for future research.

## 3. Phase 3 — PairFlow v8 temporal motion replication

**Workflow:** [BUORIN Phase 3 - PairFlow Temporal Motion Research](https://github.com/buorojeffery1-a11y/Video-studio-2/actions/runs/48570635211)  
**Run ID:** 48570635211  
**Outcome:** Both jobs succeeded.  
**Configuration:** PairFlow v8, three-frame context, 96×96 input, 12,000 CPU training steps, batch size 4, learning rate 0.0001, maximum normalized flow 0.45.

### Held-out test results

| Seed | Test EPE improvement over zero-flow baseline |
|---|---:|
| 20261222 | 40.51% |
| 20261223 | 41.14% |
| **Mean** | **40.83%** |

The earlier PairFlow v8 baseline seeds 20261212 and 20261213 achieved 40.12% and 40.43%, respectively, averaging approximately 40.27%. The new two-seed mean is about 0.55 percentage points higher. This is best described as a successful replication with a small numerical difference, not a major improvement.

Each test run evaluated 704 adjacent frame pairs and approximately 6.49 million valid flow pixels. Both new runs used the same held-out clips and zero-motion reference baseline.

### Reproducibility

- Workflow: https://github.com/buorojeffery1-a11y/Video-studio-2/actions/runs/48570635211
- Seed 20261222 artifact: 16418619014
- Seed 20261223 artifact: 16418209150

PairFlow estimates backward motion fields from three observed RGB frames. It does not synthesize RGB frames or generate scenes.

## 4. Current architecture review

The source files reviewed for this report include:

- `buoron/scripts/train_movi_framegen_multiframe.py`
- `buoron/scripts/train_movi_framegen_v1.py`
- `buoron/scripts/train_movi_temporal_flow_v8.py`
- `buoron/scripts/prepare_movi_sample.py`
- `.github/workflows/buorin-phase-2-framegen-24k.yml`
- `.github/workflows/buorin-phase-3-pairflow-temporal.yml`

### FrameGen multi-frame predictor

The current multi-frame model is a compact convolutional encoder-decoder (U-Net-like) network:

- It concatenates the two observed RGB frames along the channel dimension.
- Convolutional blocks encode spatial features at reduced resolutions.
- Bilinear upsampling and skip connections restore image resolution.
- A sigmoid RGB head predicts the next frame.
- Autoregressive rollout feeds each predicted frame into the next prediction step.
- Training uses mean absolute pixel error plus a weighted image-gradient loss, AdamW, gradient clipping, and horizontal/vertical flip augmentation.

**What it currently does:** predicts a short future RGB sequence from recent observed frames on the trained synthetic visual domain.

**What it does not currently do:** accept text prompts, encode a reference image as a semantic identity condition, plan a scene, create controllable new objects, maintain character identity over long scenes, or generate a complete video from a text brief.

### PairFlow v8 motion estimator

The current PairFlow v8 network:

- Receives previous, current, and following RGB frames.
- Uses convolutional feature encoders and local feature correlation with radius 3.
- Exchanges adjacent-pair correlation information as temporal context.
- Decodes two backward-flow fields.
- Is supervised with masked endpoint error and a small smoothness regularizer.

**What it currently does:** estimates pixel displacement between adjacent frames.

**What it does not currently do:** generate RGB frames, invent objects, plan scenes, interpret text, or render a finished video.

### Dataset/export pipeline

The preparation script exports a bounded Kubric MOVi-A sample at 96×96:

- 256 training clips
- 32 validation clips held out from the selected training split
- 32 test clips from the official TFDS validation split
- 24 frames per clip at 12 frames per second

The export can include RGB frames, segmentation masks, depth, forward/backward flow, and instance metadata. The current FrameGen training script uses RGB frame sequences; it does not currently train on the segmentation/depth/instance information. PairFlow uses the exported backward-flow annotations.

This unused annotation information may be useful when designing a future object-aware or scene-aware generator, but its availability and quality must be verified per sample before depending on it.

## 5. Phase 4 readiness — technical conclusion

The present codebase is a collection of task-specific research components, not yet a unified video-generation architecture. Phase 4 must therefore be treated as a new research problem, not merely a larger FrameGen training run.

Before implementing Phase 4, the design should answer these questions:

1. **Generation target:** What is the model asked to create when there is no observed future frame to copy or predict? Define a scene/frame-generation task with measurable targets.
2. **Representation:** Decide whether to begin with RGB pixels, a compact latent representation, object/scene representations, or a staged combination. Keep the first prototype small enough for CPU experimentation.
3. **Conditioning:** Define how a scene description and optional reference image would enter the model. Text prompting and reference-image conditioning remain Phase 5; Phase 4 should not silently expand into those tasks.
4. **Temporal structure:** Define how generated content evolves across multiple frames and how the system avoids simply repeating the previous frame.
5. **Evaluation:** Add tests for novelty, temporal coherence, object persistence, motion plausibility, and diversity—not only pixel similarity to a known next frame.
6. **Data and compute:** Establish a small, reproducible training/evaluation protocol that can run on available CPU GitHub Actions resources. Do not assume a GPU or paid inference service is available.
7. **Baselines and ablations:** Preserve FrameGen 24k and PairFlow v8 as reference components, but compare the new generator against simple baselines and isolate each architectural change.

### Recommended Phase 4 design direction

Start with a narrowly scoped, unconditional or structured-condition scene/frame synthesis prototype on the existing synthetic dataset. First prove that it can generate plausible frames that are not merely copies or deterministic extrapolations of the input. Then test short multi-frame continuity and object persistence. Use segmentation and object metadata only after validating their consistency and defining a clear training objective.

This is a proposed research direction, not an implementation decision. It should be converted into a detailed Phase 4 specification and reviewed before any code or workflow is changed.

## 6. Limitations and research integrity

- All current FrameGen and PairFlow results in this report are from Kubric MOVi-A, a synthetic dataset family, at 96×96 resolution.
- The held-out test set is only 32 clips. Multiple seeds on the same clips assess seed sensitivity; they are not independent dataset replications.
- FrameGen and PairFlow metrics measure different tasks and must not be compared against one another.
- FrameGen's repeat-last-frame baseline and PairFlow's zero-flow baseline are simple references, not comparisons against leading published systems.
- No claim of state-of-the-art performance, broad real-world generalization, scientific novelty, or production readiness is made.
- Review Kubric/MOVi-A dataset and asset licensing before redistributing data/checkpoints or using them commercially.
- Preserve unsuccessful and weaker experiments in the research record; do not report only selected wins.

## 7. Decision

**Keep as current research baselines:**
- FrameGen history 2 / horizon 3 / 24k steps.
- PairFlow v8 temporal motion estimator.

**Next action:** prepare and review a detailed Phase 4 architecture and experiment specification.

**Not authorized or performed by this report:** Phase 4 training, new workflow dispatches, Phase 5 text/reference conditioning, or Phase 6 integration. Those remain separate stages and require approval before execution.
