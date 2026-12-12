# Phase 5 — Text and Reference-Image Conditioning

## Objective
Extend the frozen P4-C5 scene-to-RGB baseline toward generation conditioned by a written scene description and a reference image. Phase 5 is research, not a production-ready text-to-video claim.

## Starting point
- Frozen control: P4-C5, seed 20261231, checkpoint SHA-256 `0daa966c3871ea14582eddab12c3442ef9519e11b8f92ea6b803692dbda8a153`.
- P4-D3 temporal conditioning was evaluated on matched clips and was not promoted: image quality and the matched stable-region temporal error were slightly worse than P4-C5.
- P4-C5 currently uses MOVi-A instance masks, depth, and synthetic per-object colour/material/shape/size metadata. It has no text encoder and no reference-image encoder.

## Phase 5 gates

### P5-A — Conditioning-data readiness audit (first task)
Read-only audit of a small, fixed MOVi-A sample:
- Verify RGB video frames, segmentation masks, and per-instance metadata align.
- Verify object IDs can be mapped to metadata and produce valid reference-image crops.
- Build deterministic, templated scene descriptions from available object attributes.
- Save a small set of prompt examples and reference-crop previews.
- No model training and no checkpoint changes.

**Important limitation:** These are synthetic, metadata-derived captions and object crops. They are suitable for testing a controlled conditioning pipeline, not proof of free-form language understanding or general-purpose reference-photo understanding.

### P5-B — Text-conditioning pilot
If P5-A passes, design a small CPU-conscious pilot that pairs templated descriptions with the same clip's scene targets. Compare:
1. Frozen P4-C5 baseline.
2. A text-conditioned variant initialized from P4-C5.

Hold split, seeds, and evaluation clips fixed. Test prompt sensitivity with matched and shuffled prompts. Do not promote a model unless it improves prompt adherence without a material image-quality regression.

### P5-C — Reference-image conditioning pilot
Use a reference crop from an object, separated from the target frame where possible. Test whether the model can use the reference to preserve object appearance. Include shuffled-reference controls so the experiment can distinguish actual reference use from ignoring the input.

### P5-D — Combined conditioning
Only after P5-B and P5-C independently pass: combine text and reference-image inputs, then test identity consistency across held-out synthetic clips.

## Evaluation requirements
- Image fidelity: MAE, PSNR, SSIM.
- Prompt response: matched-versus-shuffled prompt sensitivity and attribute consistency.
- Reference response: matched-versus-shuffled reference sensitivity and object appearance consistency.
- Visual evidence: contact sheets and generated examples.
- Report synthetic-data limitations explicitly.

## Resource and promotion rules
- CPU-only GitHub Actions; small audit/pilot budgets first.
- P4-C5 remains frozen and is always retained as the control.
- No large training run, checkpoint promotion, Phase 6 integration, or claim of photorealistic/free-form text-to-video without separate evidence and explicit approval.
