# P5-B2 — Text Conditioning Redesign (Design Note)

## Decision from the P5-B pilot

P5-B is not promoted. The corrected audit showed that matched prompts barely outperformed the mean of all nine full prompt derangements, while the trained model was worse than the frozen P4-C5 baseline on MAE.

The main issue is architectural, not simply a shortage of epochs.

## Confirmed input-path overlap

The original P4-B input has 12 channels:
- 10 per-instance segmentation-mask slots
- 1 normalized depth channel
- 1 depth-validity channel

P4-C4/P4-C5 adds:
- 3 per-pixel RGB colour channels
- per-object material, shape, and size category maps

P5-B then adds 15 broadcast word channels describing colour, material, shape, and size. Those are largely the same attributes already present in the P4-C5 appearance maps. The text branch therefore repeats information the model already receives, and does not establish that the model can create a scene from text alone.

## P5-B2 objective

Test a genuinely text-conditioned **synthetic single-frame scene-to-image** path. This is a prerequisite research step, not a claim of natural-language text-to-video.

At inference, the model must receive only the prompt representation (and, if explicitly designed, a random latent seed). It must not receive target-frame segmentation masks, target depth, target appearance maps, or target-derived image features.

## Proposed staged work

### P5-B2A — Data and prompt audit (read-only; first)

- Use only MOVi-A training clips for prompt construction and internal train/validation separation.
- Derive structured scene descriptions from synthetic object metadata and spatial relationships.
- Audit prompt coverage, object counts, attribute combinations, left/centre/right and upper/middle/lower relations, and duplicate descriptions.
- Keep official MOVi-A validation for final held-out evaluation; do not load the TFDS test split.
- Save representative prompt/target pairs and a coverage report.
- No model training and no checkpoint changes.

### P5-B2B — Minimal text-only model pilot (only after audit passes)

- Use a compact text/scene-graph encoder and a small image decoder/generator.
- Condition decoder blocks on the prompt embedding (e.g. feature-wise conditioning); do not concatenate ground-truth masks, depth, or appearance maps to the model input.
- Train on a controlled, documented subset of synthetic MOVi-A frames.
- Compare matched prompts with full prompt-shuffle controls and a prompt-ablated control.
- Evaluate image quality and attribute/spatial adherence separately. A low pixel MAE alone is not proof of prompt understanding.
- Keep P4-C5 frozen and retain it only as a separate reconstruction baseline; it is not a fair text-only baseline because it receives privileged spatial inputs.

### P5-B2C — Generalisation audit

- Hold out complete clips and scene-description combinations.
- Test unseen combinations of familiar attributes, not merely new random frames from seen scenes.
- Inspect contact sheets and per-attribute adherence.
- Report synthetic-data limitations and do not claim free-form language understanding.

## Acceptance gates

Do not promote a checkpoint unless:
1. The model uses no target-derived masks, depth, or appearance maps at inference.
2. Matched prompts consistently outperform shuffled and ablated prompts on attribute/spatial adherence across held-out clips.
3. Image quality is usable and does not collapse relative to the text-only baseline.
4. Results repeat across at least two seeds.
5. Visual samples agree with the numeric report.

## Explicit boundaries

- P5-B checkpoint remains a research artifact and is not promoted.
- P4-C5 remains unchanged and frozen.
- This redesign is synthetic single-frame text-to-image research; it does not solve temporal video generation.
- No TFDS test split access.
- No large training run, checkpoint promotion, or production integration is authorised by this design note.
