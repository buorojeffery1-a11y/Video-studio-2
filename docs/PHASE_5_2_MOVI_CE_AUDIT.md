# Phase 5.2 — MOVi-C and MOVi-E Read-Only Dataset Audit

This manual-only workflow inspects a small sample from each available TFDS split for MOVi-C and MOVi-E. It reports feature names, shapes, dtypes, numeric ranges, segmentation ID/object-count summaries, and compact metadata values.

## Safety

- Trigger: `workflow_dispatch` only.
- Permissions: repository contents read-only.
- Uses the public Kubric TFDS data directory.
- Does not import the project training scripts, construct a model, create an optimizer, train, fine-tune, or write checkpoints.
- Official test splits are inspected only for schema and must not be used as training data.
- The report explicitly flags segmentation IDs above 255 and records visible-object counts; it does not truncate objects to fit the existing 10-object/25-channel interface.

## Run

Open **Actions → Phase 5.2 MOVi-C and MOVi-E Read-Only Dataset Audit → Run workflow**. The default inspects two clips per available split.

## Interpretation

This is a compatibility/schema audit, not a model evaluation. MOVi-C/E are synthetic rendered datasets. The results must be reviewed before deciding whether the existing 25-channel representation can be reused or whether Phase 5.2 needs a redesigned representation for more objects, camera motion, surface normals, or optical flow.
