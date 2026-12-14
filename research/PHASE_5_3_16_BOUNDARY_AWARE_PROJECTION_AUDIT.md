# Phase 5.3.16 — Boundary-Aware Projection Residual Audit

Phase 5.3.15 reported many projected cuboid corners outside the image. This phase isolates the effect of image-boundary clipping by comparing each raw projected box and its coordinate-wise clipped version against the corresponding native 2D box.

It reports:
- raw versus clipped MAE overall;
- clipped residuals for projections wholly inside versus crossing image boundaries;
- a subgroup where the native box itself touches an image boundary;
- worst clipped residual examples with clip/object/frame indices.

This is a diagnostic only. Clipping a projected box does not repair camera geometry and may not make it agree with a visible-object annotation. The inside/outside groups are descriptive, not causal. The audit uses only MOVi-C/E validation data, does not alter shared projection code, and does not load/create models, optimizers, or checkpoints. It does not train or access test splits.
