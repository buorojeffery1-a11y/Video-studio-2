# Phase 5.3.7 — MOVi-C/E geometry annotation schema audit

## Purpose
Inventory the exact metadata and per-instance annotation fields available in one validation clip from MOVi-C and one from MOVi-E. This is a prerequisite for a defensible comparison between decoded image-space features and camera/object ground truth.

## Scope and safety
- Manual `workflow_dispatch` only.
- CPU-only dependencies.
- One clip from each validation split; no test split access.
- Summarizes nested field names, shapes, dtypes, finite fractions, numeric ranges, and small-value previews. Large arrays are summarized rather than copied into logs.
- Does not load a model, create an optimizer, train, fine-tune, or write checkpoints.

## Interpretation limits
A field called `position`, `rotation`, or `camera` is not enough to infer its coordinate frame, handedness, units, or transform direction. This report is an inventory only. Any geometry benchmark must first verify those conventions against authoritative Kubric/MOVi source and then test projection/reconstruction equations on validation data.
