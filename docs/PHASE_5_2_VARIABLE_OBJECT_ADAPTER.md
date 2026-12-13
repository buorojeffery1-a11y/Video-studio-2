# Phase 5.2 — Variable-object scene adapter

This is a read-only adapter for Kubric MOVi-C and MOVi-E. It is deliberately separate from P4-B/P4-C5 training and preprocessing.

## What it preserves

- Every row and every field in the source `instances` dictionary, not just a fixed whitelist.
- Homogeneous numeric/string instance arrays in NPZ, with source dtype and shape recorded in the JSON schema.
- Nested or ragged instance metadata (including bounding-box/frame arrays and custom nested values) in the per-object JSON table, without silently dropping it.
- Original segmentation ID values, with background 0 and object row `i` associated with ID `i + 1`.
- Numeric source arrays, including RGB video, segmentation, depth, normals, object coordinates, optical flow, camera data, object poses/velocities and collision annotations when present.
- Original array dtypes and values for NPZ-stored arrays; no resizing, normalization, top-k selection, or fixed object-slot packing.

Each sampled clip is exported as a compressed NPZ archive, with a JSON report containing the per-object table, source field schema, and shape/quality checks. Ragged fields are serialized as JSON values; their source dtype and shape are recorded where NumPy exposes them.

## Safety

- Manual `workflow_dispatch` only.
- CPU-only dependencies.
- No project model imported or instantiated.
- No optimizer, training, fine-tuning, checkpoint, or model file writes.
- The test split is inspected only as dataset input for this read-only audit.
- Unit tests cover 13-object preservation, invisible-object retention, invalid segmentation-ID rejection, non-finite values in ordinary and ragged metadata, and preservation of unlisted nested/ragged fields.

## Important limitations

- MOVi-C/E are synthetic rendered datasets.
- This adapter preserves source-encoded tensors; it does not yet decode packed depth, normal, or optical-flow representations into physical units.
- Category IDs are kept as numeric source labels; no guessed human-readable meanings are assigned.
- Missing material/shape/size appearance labels are not invented.
- JSON serialization preserves ragged values but cannot guarantee original binary dtype fidelity for those object-table values; the recorded source schema helps document the original representation.
- Passing this audit establishes data-adapter integrity for sampled clips, not model quality or photorealistic video generation.
