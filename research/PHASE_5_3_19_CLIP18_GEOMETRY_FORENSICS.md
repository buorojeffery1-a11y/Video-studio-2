# Phase 5.3.19 — MOVi-E Clip 18 Geometry Forensics

This validation-only diagnostic investigates the persistent MOVi-E/128x128 validation clip 18 native track 7 projection outlier.

It evaluates every frame in the clip for:
- Native 2D annotation presence and native box coordinates.
- Candidate projected 3D box for geometry row 7 (same-index identity).
- Candidate projected 3D box for geometry row 3 (the closest competing row found in Phase 5.3.18).
- Per-corner camera-space depth and front-of-camera count.
- Camera-space X/Y ranges.
- Raw and clipped normalized projected boxes.
- Raw and clipped box MAE on frames with native annotations.

Frames without native 2D annotations are retained for depth and projection diagnostics but do not contribute to box-error means.

## Safety and scope

- MOVi-E validation split only; one clip (index 18).
- No training or test-split access.
- No model, optimizer, or checkpoint creation.
- No edits to shared projection code.
- The competing geometry row is a diagnostic comparison, not evidence by itself of an indexing defect.
- Synthetic Kubric results do not establish real-world accuracy.

Run: `python research/p53_clip18_geometry_forensics.py --output artifacts/p53-clip18-geometry-forensics.json`
