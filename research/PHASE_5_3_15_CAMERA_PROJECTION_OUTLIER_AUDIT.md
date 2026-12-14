# Phase 5.3.15 — Camera Projection Residual Outlier Audit

Phase 5.3.14 showed the isolated camera projection candidate substantially reduced native 2D box coordinate error across 32 validation clips each from MOVi-C and MOVi-E. This phase does not change projection code.

It records per-box residuals and diagnostic features for the largest errors:
- native box and projected box coordinates;
- per-coordinate absolute residual;
- camera-space depth range of the 3D corners;
- whether projected corners leave the image;
- whether the projected box bounds require clipping;
- clip, object, and frame indices.

The workflow is validation-split-only, CPU-only, and does not load/create models, create optimizers, write checkpoints, train, or access the test split. The diagnostics show correlations and potential causes; they do not establish causality or real-world accuracy.
