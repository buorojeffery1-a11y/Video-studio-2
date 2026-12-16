# P5-B3C — Frozen Text-to-Video Diagnostic Audit

## Purpose
Diagnose whether the two P5-B3B checkpoints respond to specific prompt attributes and whether their generated clips contain measurable frame-to-frame variation.

## Scope and safeguards
- Read-only evaluation of the two existing P5-B3B checkpoints.
- Reconstruct the original vocabulary from the same 256 MOVi-A training clips used by P5-B3B.
- Evaluate up to all 250 clips in the MOVi-A official validation split.
- Compare matched, shuffled, and ablated prompts.
- Substitute in-vocabulary color, material, shape, size, horizontal-position, and vertical-position words one category at a time. These substitutions measure output sensitivity only; the original target clip is not a valid correctness target for an edited prompt.
- Measure adjacent-frame changes and the fraction of nearly frozen frame pairs.
- No training, checkpoint modification, promotion, production integration, or TFDS test-split access.

## Interpretation limits
P5-B3B prompts are synthetic static-scene descriptions, not action captions. A response to color or position substitutions would not prove natural-language understanding. Pixel and temporal metrics do not prove semantic correctness or perceptual video quality. Human visual inspection remains necessary.

## Completion gate
Use the two-seed results to decide whether the current architecture is worth redesigning or whether better time-varying/action-labelled training data is the primary blocker. Keep all checkpoints research-only.
