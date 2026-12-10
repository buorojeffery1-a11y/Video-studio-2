# Phase 4 Proposal — Structured Scene-to-Frame Generator

**Project:** Video-studio-2  
**Prepared:** 2026-12-10  
**Status:** Proposal only — no Phase 4 code, training, or workflow has been started  
**Prerequisites:** Phase 2 and Phase 3 completed and documented  
**Compute target:** CPU-only GitHub Actions; no paid GPU/API dependency

## 1. Purpose

Phase 4 is the first attempt to move beyond predicting the next frame in an observed video. The research target is a model that can synthesize an RGB frame from a structured description of a scene, including object regions and approximate depth, without receiving the target RGB frame as input.

This proposal deliberately does **not** add natural-language prompts or reference-image identity conditioning. Those remain Phase 5, and should only be considered after the scene-generation task is demonstrated.

## 2. Proposed first prototype

### Layout-conditioned RGB synthesis

Train a compact conditional image generator:

**Input:** a structured scene layout derived from MOVi-A annotations, initially:
- semantic/object segmentation map;
- normalized depth map (if annotation decoding and validity checks pass);
- optionally a small, bounded set of object/instance channels or metadata.

**Output:** the corresponding RGB frame.

The first model should be a small U-Net-like conditional generator, with a compact encoder-decoder and skip connections. A discriminator is not required for the first baseline; begin with a stable reconstruction objective and add adversarial training only if the baseline is demonstrably too blurry and CPU budget allows.

The model must never receive the target RGB frame through an input path. Target RGB is used only to calculate training loss and evaluation metrics.

### Why this is a meaningful step

FrameGen learns to extrapolate from recent RGB frames. The proposed Phase 4 prototype learns a different mapping: scene structure to image appearance. At inference, a scene layout that was not present as an exact training frame can be supplied to the generator to synthesize an RGB image.

This is a constrained form of scene synthesis, not unrestricted image generation. Novelty depends on constructing genuinely held-out or recombined layouts and evaluating them without leakage.

## 3. Dataset preparation and validation gate

Use the existing bounded Kubric MOVi-A exporter as a starting point, not as proof that every annotation is valid.

Before training, create a dataset audit that checks:

1. RGB, segmentation, depth, and metadata exist for the same clip/frame indices.
2. Segmentation masks preserve discrete object IDs after resizing.
3. Depth values are finite, correctly decoded, and normalized consistently.
4. Empty/background IDs and object IDs are documented.
5. Object metadata can be mapped reliably to segmentation IDs; if not, omit object metadata from v0.
6. Train, validation, and test clips remain disjoint.
7. No target RGB pixels are accidentally included in model inputs.
8. Exported layouts and RGB targets are visually inspected for alignment.

Use the existing split discipline: training clips from the selected TFDS train split, held-out validation clips from that train split, and test clips from the official TFDS validation split. Preserve clip-level separation. Do not create train/test splits by randomly separating adjacent frames from the same clip.

**Gate:** If masks, depth, or object-ID mapping are inconsistent, stop and repair the exporter or simplify the conditioning inputs before training.

## 4. Training design

### Initial model

- Resolution: 96×96 RGB.
- Input channels: segmentation representation plus normalized depth, subject to the data audit.
- Output: 3-channel RGB frame.
- Architecture: compact convolutional encoder-decoder / U-Net.
- Initial objective: L1 reconstruction plus a modest image-gradient loss.
- Optimizer: AdamW.
- Deterministic seeds and fixed train/validation/test split.
- CPU training, small batch size, bounded steps and checkpoint frequency.
- Save configuration, seed, data manifest, model state, and per-epoch/step metrics.

For segmentation, begin with a documented representation that does not treat arbitrary instance IDs as meaningful ordered numbers. Prefer one-hot semantic classes if labels are available and stable. If only instance IDs are dependable, use a carefully designed instance-aware representation or per-instance masks with a fixed maximum object count. Do not feed raw arbitrary integer IDs as if they were continuous numeric values.

Depth must be normalized using documented per-clip or dataset-level statistics, with a consistent policy. Missing/invalid depth must have an explicit mask or fallback; never silently convert invalid values to plausible depth.

### Avoiding trivial copying

The input is a segmentation/depth layout, not an RGB frame. Evaluation should include:
- layouts corresponding to held-out test clips;
- recombined or procedurally perturbed layouts made from valid object masks/metadata;
- layouts with object positions/configurations not exactly repeated from training examples, where feasible.

Do not claim general scene novelty merely because the output differs pixelwise from a training image. Check whether the generated image respects object regions, depth ordering, and the supplied layout.

## 5. Experiment sequence

Keep the first Phase 4 work small and staged. Do not dispatch all experiments as a large matrix before the data audit passes.

### P4-A — Annotation/data audit

- Build an audit script and report.
- Inspect representative RGB, segmentation, and depth triplets.
- Quantify invalid masks/depth and ID-mapping coverage.
- Confirm clip-level split integrity.
- No model training in this step.

### P4-B — Minimal layout-to-RGB baseline

- Train one compact model on validated segmentation/depth-to-RGB pairs.
- Use a short CPU budget first.
- Evaluate reconstruction on held-out clips.
- Save sample input layouts, generated outputs, target RGB, and metrics.

### P4-C — Generalization and controlled novelty tests

- Evaluate on held-out clips and recombined layouts.
- Compare against simple baselines, including nearest training layout/frame retrieval and a trivial color/mean baseline where meaningful.
- Measure layout adherence, object-region consistency, depth-order consistency, image quality, and diversity.
- Inspect generated images; metrics alone are insufficient.

### P4-D — Short sequence consistency (only if image synthesis works)

- Extend from single-frame synthesis to short sequences using a sequence of structured layouts.
- Test object identity/appearance consistency, temporal flicker, and motion continuity.
- PairFlow v8 may be evaluated as an auxiliary motion-consistency diagnostic, not as the RGB generator.
- Do not add text prompts or reference-image identity conditioning here.

Each substage needs its own report and go/no-go decision. The user must approve any training workflow dispatch before it is run.

## 6. Evaluation criteria

Do not use FrameGen's next-frame MAE as the sole success criterion for this different task.

Report at least:

- L1/MAE and PSNR against held-out target RGB, with the warning that pixel metrics penalize valid alternative appearances.
- SSIM or another structural similarity measure if implemented correctly.
- Segmentation/layout adherence: whether generated foreground regions align with requested object masks.
- Depth-order consistency where reliable depth labels exist.
- Per-object region statistics and background/foreground separation.
- Diversity across different valid layouts and repeated sampling, if stochastic sampling is introduced.
- Nearest-training-example similarity/retrieval baseline to detect memorization.
- Visual grids showing input layout, generated image, and target image.
- Runtime, peak memory if measurable, parameter count, and checkpoint size.

Pre-register thresholds only after a baseline run reveals realistic metric ranges. Do not select thresholds after seeing test results. Keep the test set locked until design choices are fixed; use validation for iteration.

## 7. Compute and scope controls

- No GPU assumption.
- No paid hosted model or inference API.
- Start at 96×96 and a compact network.
- Use CPU-friendly batch sizes and limited training steps.
- Avoid diffusion models or large transformer architectures in the first prototype; their training cost is unlikely to fit the current environment.
- Do not increase resolution or dataset size until a small baseline completes reproducibly.
- If CPU runtime or memory is excessive, reduce the model and training budget rather than quietly changing the experiment definition.
- Preserve logs, metrics, seeds, manifests, and artifacts.

## 8. Relationship to existing components

| Component | Current role | Phase 4 relationship |
|---|---|---|
| FrameGen 24k | Autoregressive future RGB-frame prediction | Retained as a separate temporal-prediction baseline; not the scene renderer |
| PairFlow v8 | Backward optical-flow estimation | Optional diagnostic for later temporal consistency; not an image generator |
| MOVi-A exporter | Exports RGB and available dense annotations | Needs an audit and potentially a versioned extension |
| Proposed layout-to-RGB model | Structured layout to newly synthesized RGB | First Phase 4 generator candidate |

Do not merge FrameGen and PairFlow into the new model prematurely. Keep component boundaries and evaluation separate until there is evidence that integration helps.

## 9. Risks and limitations

- MOVi-A is synthetic and contains a limited visual domain; success does not establish performance on real-world footage.
- The bounded dataset is small. A model may memorize appearances or layouts.
- Segmentation/depth decoding and instance-ID mapping may contain errors; the audit is a hard prerequisite.
- A layout-to-RGB model can learn to render the supplied structure but may not invent semantically rich scenes.
- Pixel reconstruction metrics do not fully capture perceptual quality.
- CPU-only training imposes strict limits on model size, resolution, and experiment count.
- Kubric/MOVi-A and asset licensing must be reviewed before redistribution or commercial use.
- No claim of scientific novelty, state-of-the-art performance, general-purpose image generation, or commercial readiness is implied.

## 10. Phase 4 exit criteria

Phase 4 should only be considered successful if all of the following are demonstrated:

1. The generator produces RGB images from structured layouts without access to target RGB at inference.
2. It handles held-out clips and at least one controlled recombined-layout test.
3. Outputs show measurable adherence to object masks and depth structure.
4. It performs better than trivial baselines on predeclared evaluation measures.
5. Results are reproducible across more than one seed.
6. Visual inspection does not reveal that the system merely retrieves or copies training frames.
7. The training/evaluation pipeline runs within the available CPU environment and artifacts are preserved.

If these criteria are not met, report the failure and revise the approach. Do not advance to Phase 5 simply because a workflow completed.

## 11. Explicit non-goals and approval boundary

This proposal does not authorize or implement:
- Phase 4 training or workflow dispatch;
- text-to-image or text-to-video prompting;
- reference-image character/identity conditioning;
- long-form video generation;
- Phase 5 or Phase 6 work;
- commercial deployment.

**Next decision:** review and approve or revise this Phase 4 specification. Only after explicit approval should implementation of the P4-A data audit begin.
