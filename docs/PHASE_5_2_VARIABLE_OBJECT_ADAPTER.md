# Phase 5.2 — Variable-object scene adapter

This is a read-only adapter for Kubric MOVi-C and MOVi-E. It is deliberately separate from P4-B/P4-C5 training and preprocessing.

## What it preserves

- Every row in `instances`, represented as a variable-length object table.
- Original segmentation ID values, with background 0 and object row `i` associated with ID `i + 1`.
- Numeric source arrays, including RGB video, segmentation, depth, normals, object coordinates, optical flow, camera data, object poses/velocities and collision annotations when present.
- Original array dtypes and values; no resizing, normalization, top-k selection, or fixed object-slot packing.

Each sampled clip is exported as a compressed NPZ archive, with a JSON report containing the per-object table and shape/quality checks.

## Safety

- Manual `workflow_dispatch` only.
- CPU-only dependencies.
- No project model imported or instantiated.
- No optimizer, training, fine-tuning, checkpoint, or model file writes.
- The test split is inspected only as dataset input for this read-only audit.
- Unit tests include 13-object preservation, invisible-object retention, invalid segmentation-ID rejection, and non-finite metadata rejection.

## Important limitations

- MOVi-C/E are synthetic rendered datasets.
- This adapter preserves source-encoded tensors; it does not yet decode packed depth, normal, or optical-flow representations into physical units.
- Category IDs are kept as numeric source labels; no guessed human-readable meanings are assigned.
- Missing material/shape/size appearance labels are not invented.
- Passing this audit establishes data-adapter integrity for sampled clips, not model quality or photorealistic video generation.
