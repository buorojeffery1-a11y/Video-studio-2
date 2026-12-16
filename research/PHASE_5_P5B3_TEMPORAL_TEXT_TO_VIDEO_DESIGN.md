# P5-B3 — Temporal Text-to-Video Research Design

## Status and decision

P5-B2D expanded evaluation completed successfully on two frozen P5-B2C checkpoints, using all 250 clips in the MOVi-A official validation split. Correct prompts achieved lower pixel MAE than shuffled prompts for both seeds, and prompt ablation was substantially worse. This is encouraging evidence of prompt sensitivity, but the matched-versus-shuffled margin remains modest.

P5-B2 remains a research result, not a production-ready text-to-image system. The prompts are synthetic templates, pixel metrics do not establish semantic correctness, and the contact sheets still require human visual inspection. Neither checkpoint is promoted.

This document defines the next research subphase only. It does not authorize model training, checkpoint promotion, production integration, or access to the TFDS test split.

## Objective

Investigate a genuine **multi-frame, text-conditioned video generation** path. Given a scene description, the eventual system should generate a sequence of frames that both:
- depict the requested scene, and
- evolve coherently over time rather than repeating one still image or producing unrelated frames.

This is a research target, not a claim that the current model already supports natural-language text-to-video.

## What P5-B2D established — and did not establish

Established:
- The evaluated P5-B2C checkpoints accept prompt token IDs as their only inference input.
- On 250 official validation clips, matched prompts beat shuffled prompts on MAE for both seeds.
- Removing the prompt worsened MAE substantially.
- Outputs were finite and within the expected RGB range.
- No training or checkpoint modification occurred during P5-B2D; the TFDS test split was not accessed.

Not established:
- Free-form language understanding; prompts are generated from a limited synthetic template vocabulary.
- Reliable object identity, motion, camera movement, or temporal consistency.
- Human-perceived video quality or semantic prompt adherence.
- Suitability for app integration.

## Proposed staged work

### P5-B3A — Read-only temporal data and prompt audit

Start here. Do not train.

1. Inspect MOVi-A train and official validation metadata and video tensors using only the named splits.
2. Determine whether scene attributes and spatial relations can be described consistently across multiple frames of the same clip.
3. Audit clip lengths, frame ordering, image dimensions, object persistence, visibility/occlusion, and usable motion variation.
4. Design clip-level prompts that describe stable scene properties separately from time-varying actions or motion. Do not invent motion labels that the dataset does not provide.
5. Check that train and official validation are separated by complete clip, with no frame-level leakage.
6. Produce a report with examples, coverage counts, limitations, and a recommendation to proceed or redesign.

P5-B3A must not train a model, modify checkpoints, or load the TFDS test split.

### P5-B3B — Small temporal text-conditioning pilot (requires separate approval)

Only consider this after P5-B3A passes and the user explicitly approves training.

Candidate direction:
- Reuse the proven residual frame-prediction backbone as a temporal component, not as proof of text-to-video.
- Encode a clip-level text prompt once and condition the temporal generator at every prediction step, using a clearly defined conditioning mechanism such as FiLM.
- Establish how the first frame is generated from text before claiming text-to-video. A model that only receives ground-truth history frames is conditional future-frame prediction, not text-to-video from scratch.
- During autoregressive rollout, feed generated frames—not target future frames—back into the model.
- Keep target future frames strictly as training/evaluation targets; never expose them as inference inputs.
- Compare against repeat-last-frame and an unconditioned temporal baseline, plus matched, shuffled, and ablated prompt controls.
- Begin with short clips, low resolution, small batches, and two independent seeds. Record compute limits and failures rather than silently changing settings.

### P5-B3C — Held-out evaluation and visual audit

Only after an approved pilot:
- Evaluate on complete clips from the official validation split.
- Report per-frame reconstruction metrics, temporal-difference metrics, prompt-control gaps, and per-clip results.
- Check for frozen frames, flicker, object identity changes, scene drift, and motion collapse.
- Save contact sheets and short preview clips for human review.
- Keep the checkpoint research-only unless all acceptance gates pass and promotion is separately approved.

## Non-negotiable inference and data rules

1. The final generation path must start from a text prompt and an optional documented seed; it must not require target segmentation, target depth, target appearance maps, or future target frames.
2. During generated rollout, only previously generated frames and the prompt may be used.
3. Split by complete video clip, never by individual frames from the same clip.
4. Use only MOVi-A train for training and MOVi-A official validation for held-out evaluation.
5. Do not access the TFDS test split.
6. Keep existing Stage 2 residual and P5-B2C checkpoints unchanged and research-only.
7. Do not promote or integrate any checkpoint automatically.

## Acceptance gates

Do not advance beyond a small pilot unless:
- The data audit proves clip-level split integrity and usable prompt/temporal labels.
- The model can generate its initial frame from text without target-derived inputs.
- Autoregressive rollout uses generated history only.
- Matched prompts consistently outperform shuffled and ablated controls across both seeds.
- Temporal metrics and human visual review show coherent, non-collapsed motion.
- Results are reproducible on held-out complete clips and are not explained by a repeat-frame baseline.

## Current next action

Perform P5-B3A only: a read-only audit and design report. No training or checkpoint creation is included in this next action.
