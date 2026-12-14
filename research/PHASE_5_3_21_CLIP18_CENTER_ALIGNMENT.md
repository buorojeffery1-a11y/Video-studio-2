# Phase 5.3.21 — Clip 18 Center Alignment

Validation-only diagnostic for MOVi-E validation clip 18. Compares each geometry row's projected 3D corner mean and projected AABB center against native 2D box centers. It also compares against `instances.image_positions` when the available array shape permits a defensible alignment.

This is diagnostic evidence only. It does not remap identities, train a model, access the test split, or modify shared projection code. Interpret image-position comparisons cautiously: the report records the source array shape and whether it is frame-aligned.
