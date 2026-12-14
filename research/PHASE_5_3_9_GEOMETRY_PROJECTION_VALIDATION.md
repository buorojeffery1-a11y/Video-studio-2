# Phase 5.3.9 — MOVi-C/E 3D geometry projection validation

## Initial execution and correction
The first run passed all six projection-math tests but stopped before the real comparison: TFDS exposes the variable-length BBoxFeature in a representation that is not a plain object-indexable NumPy array. The validator no longer indexes that field directly.

## Method
Project each object's world-space 3D bounding-box corners through the documented camera pose and intrinsics. Compare projected normalized 2D bounds against independent per-frame instance-segmentation mask bounds. Separately project the annotated world-space object center and compare it with normalized image_positions.

The segmentation ID convention is checked at runtime: background 0 and object rows 1..N. Any ID outside this range fails loudly rather than silently remapping objects.

## Conventions
Kubric MOVi documentation describes camera pose as camera-to-world, scalar-first quaternions compatible with pyquaternion, camera axes +Y up, +Z backward, +X left, world-space object boxes and positions, normalized image_positions, and normalized bbox coordinates.
Sources:
- https://github.com/google-research/kubric/blob/main/challenges/movi/README.md
- https://github.com/google-research/kubric/blob/main/challenges/movi/movi_c.py

## Scope and interpretation
Manual workflow_dispatch only, CPU-only; one clip from each validation split; no test split; no model, optimizer, training, fine-tuning, or checkpoint writes. This is a projection-consistency diagnostic on synthetic annotations, not learned-model accuracy or real-world geometry validation.
