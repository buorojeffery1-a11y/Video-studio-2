# Phase 5.3.11 — Native MOVi-C/E 2D box projection comparison

## Goal
Compare projected world-space 3D bounding-box corners against the dataset's native normalized 2D BBoxFeature. Each native box is paired using its corresponding per-object `bbox_frames` index. No dense object-by-frame indexing is used.

## Additional diagnostic
The report compares direct and reversed axis ordering for `image_positions` as a diagnostic only. It does not change the camera projection formula or automatically select a new convention.

## Scope
One sample from each validation split; CPU-only; no model, optimizer, training, fine-tuning, checkpoint writes, or test-split access.

## Interpretation
A workflow PASS means the audit ran and produced measurements. It is not an accuracy pass. Review MAE, p95, rejected frames, and per-object matches before making geometry claims. Synthetic Kubric annotations do not establish real-world performance.
