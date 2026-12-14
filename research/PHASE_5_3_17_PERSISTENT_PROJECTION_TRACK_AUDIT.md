# Phase 5.3.17 — Persistent Projection Track Audit

This phase follows Phase 5.3.16 by tracking individual object residuals across consecutive frames rather than treating each box/frame pair independently.

It records per-frame raw and clipped box MAE, raw/clipped/native box coordinates and dimensions, camera-space depth range, camera-space corner extents, and the number of projected corners outside the image. It ranks object tracks by their worst three-consecutive-frame mean clipped MAE and extracts clip index 18 / object index 7 when present.

The audit uses only MOVi-C and MOVi-E validation splits, up to 32 clips each. It does not access test splits, train a model, create an optimizer/checkpoint, or alter shared projection code.

## Interpretation

A persistent residual can indicate a stable object-specific annotation, geometry, camera, or projection mismatch. The additional depth and box-size measurements are clues for diagnosis, not proof of cause. Clipping remains a diagnostic transform, not a geometry correction.

## Limitations

- Synthetic Kubric data only; not evidence of real-world camera accuracy.
- The target clip/object index is zero-based and may not exist in every dataset.
- Tracks only include native annotated frames with valid positive camera-space depths and valid projections.
- No training, test-split access, or shared projection changes.
