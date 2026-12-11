# Phase 4 P4-C4 — Appearance-Conditioned Generator Proposal

**Status:** Proposal only — not implemented or trained  
**Date:** 2026-12-11  
**Prerequisite:** Expanded P4-A annotation audit passed on 320/320 MOVi-A clips, including complete appearance metadata and exact segmentation-instance mapping.

## 1. Why this experiment

The current P4-B generator receives 10 instance-mask channels, normalized depth, and a depth-validity channel. It can infer object placement and approximate depth, but it is not told object colour, material, shape, or size. The visual review found dull/inaccurate colours, weak edges, and missing surface detail. More training on the same inputs cannot fully resolve appearance that the inputs do not specify.

MOVi-A annotations provide per-object colour values and colour, material, shape, and size labels. The expanded audit verified these fields and their mapping to segmentation IDs across the current 256/32/32 clip split.

## 2. Narrow objective

Test whether adding verified per-object appearance metadata improves the generator's colour and structural appearance alignment while keeping the experiment small and CPU-friendly.

This is **structured scene-to-RGB generation**, not text-to-image, not reference-photo generation, and not a claim of photorealism. Text prompts and user-supplied reference images remain outside Phase 4.

## 3. Proposed input representation

Keep the existing 12 channels unchanged and append spatial maps derived only from the audited object annotations:

- 3 colour channels: each object's normalized RGB colour broadcast over that object's instance mask.
- Material one-hot channels: one channel per material category observed and validated in the training split.
- Shape one-hot channels: one channel per validated shape category.
- Size one-hot channels: one channel per validated size category.

The proposed total is **12 + 3 + M + S + Z channels**, where M/S/Z are determined from the audit's actual training-split vocabularies. Do not hard-code category counts or assume unseen categories. Reserve an explicit unknown/invalid handling path; do not silently map missing labels to a real category.

For each frame, segmentation ID 1 maps to `instances[0]`, ID 2 to `instances[1]`, and so on; background ID 0 receives zeros in all object-appearance maps. Only use object metadata where the mask ID and metadata entry are validated.

## 4. Controlled comparison

Train two variants using matched seeds:

| Variant | Inputs | Purpose |
|---|---|---|
| Control | Existing 12 P4-B channels | Reproduce current reference under the same schedule |
| Appearance-conditioned | Existing 12 channels plus audited appearance maps | Isolate the effect of appearance conditioning |

Keep fixed: U-Net family and decoder, output resolution (96×96), MOVi-A split, loss (original P4-B L1 + 0.1 image-gradient L1), optimizer, learning rate, batch size, epoch schedule (12), preprocessing, evaluation clips, and random seeds.

Use two matched seeds initially (four CPU jobs total). Keep the official P4-B checkpoint untouched. Save each experimental checkpoint and its configuration separately. Do not add new loss terms, change decoder layers, or extend training in this experiment.

## 5. Evaluation

Evaluate both variants on the same 32 held-out test clips (768 frames) using:

1. Whole-frame MAE, PSNR, and SSIM.
2. Existing P4-C3 object-region RGB error.
3. Existing mask-boundary edge and contrast errors.
4. Generated-versus-target boundary edge strength and contrast.
5. Side-by-side preview panels for both seeds.

Report per-seed values and means. Do not rely on a single aggregate score. Inspect previews for colour shifts, checkerboard patterns, blur, and object-level mismatches. If the control does not reproduce a reasonable range of the prior 12-epoch P4-B results, treat the comparison as inconclusive and investigate before interpreting the treatment.

## 6. Decision criteria

Consider the appearance-conditioned variant promising only if:

- Both matched seeds show consistent improvement in object-region colour error;
- Boundary and contrast metrics improve or at least do not materially regress;
- Whole-frame metrics do not show a material quality regression;
- Visual review confirms the numeric changes correspond to better object colours and clearer boundaries, without new artifacts.

If metrics conflict or seeds disagree, keep P4-B as the official reference and report the experiment as inconclusive. Even a successful result only supports better metadata-conditioned rendering on synthetic MOVi-A; it does not establish real-world generalization or prompt understanding.

## 7. CPU and scope limits

- CPU-only GitHub Actions; no GPU requirement.
- Four training jobs maximum for this first comparison.
- 96×96 images and the existing compact model family.
- No large dataset expansion, no GAN/discriminator, no extra training sweep.
- No P4-D sequence work and no Phase 5 prompt/reference-image work as part of this proposal.

## 8. Risks and safeguards

- **Annotation mapping:** rely on the passing P4-A exact-ID audit; fail fast if any frame contains an unmapped nonzero ID or invalid metadata.
- **Category leakage across splits:** build category vocabularies from training annotations only; map unseen validation/test labels to the explicit unknown path.
- **Colour interpretation:** verify the annotation colour range and RGB channel order in the loader; save a small input-map preview before training.
- **Over-conditioning:** the generator may learn synthetic dataset-specific appearance correlations. State this limitation in every report.
- **Reproducibility:** record code commit, category vocabularies, channel order, seeds, split IDs, and checkpoint hashes.

## 9. Approval gate

This document is a design proposal only. **No P4-C4 training, workflow, or model changes are authorized by this proposal.** Before implementation, review the final channel vocabulary and loader checks, then obtain the user's explicit approval to run the four-job CPU experiment.
