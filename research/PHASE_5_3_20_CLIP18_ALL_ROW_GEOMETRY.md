# Phase 5.3.20 — MOVi-E Clip 18 All-Row Geometry Comparison

## Purpose
Compare every available 3D geometry row against native 2D track 7 on every annotated frame of MOVi-E/128x128 validation clip 18. This follows Phase 5.3.19, which showed that geometry row 3 slightly outperformed same-index row 7 overall but did not win consistently.

## Method
- Read validation clip 18 only.
- Preserve native track 7's sparse `bbox_frames` mapping.
- Project every 3D geometry row with the already-isolated camera projection candidate.
- Compute clipped-box MAE only where native 2D annotation exists.
- Rank rows by mean error and count frame-level wins.
- Retain per-frame candidate diagnostics for review.

## Guardrails
No training, no test split access, no model or optimizer creation, and no modification to shared projection code. A winning row is not proof of object identity; this is a single synthetic Kubric clip diagnostic.
