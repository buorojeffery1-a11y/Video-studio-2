# Phase 5.3.2 — MOVi-C/E raw feature encoding reference

## Scope

This document records the encoding rules documented by the official Google Research Kubric MOVi dataset source. It is a reference for designing a future adapter; it does **not** decode, normalize, or modify any dataset values. The current read-only audit remains the source of observed sample shapes, dtypes, and ranges.

## Source-confirmed fields

| Field | Stored representation | Documented meaning / handling |
|---|---|---|
| `video` | `[T,H,W,3]`, `uint8` | RGB frames. |
| `segmentations` | `[T,H,W,1]`, `uint8` | Per-pixel instance ID; background is 0. Object ID `i+1` corresponds to row `i` in `instances`. |
| `depth` | `[T,H,W,1]`, `uint16` | Camera-centre distance, not camera-plane Z. Decode using the sample's `metadata.depth_range`. |
| `forward_flow` | `[T,H,W,2]`, `uint16` | Optical flow components are ordered `(delta_row, delta_column)`. Decode using `metadata.forward_flow_range`. |
| `backward_flow` | `[T,H,W,2]`, `uint16` | Optical flow components are ordered `(delta_row, delta_column)`. Decode using `metadata.backward_flow_range`. |
| `normal` | `[T,H,W,3]`, `uint16` | Surface normals in world coordinates. The dataset description does not specify the numeric uint16-to-normal transform; do not guess one. |
| `object_coordinates` | `[T,H,W,3]`, `uint16` | Per-pixel point coordinates relative to the object's bounding box. The docs describe the back-left-top corner as `(1,1,1)` / white and front-right-bottom as `(0,0,0)` / black, but do not fully specify a numeric conversion routine. Preserve raw values until independently verified. |

## Official affine decoding rule

For depth and each optical-flow field, the documented reconstruction is:

```python
value = raw_uint16 / 65535 * (max_value - min_value) + min_value
```

Use the matching per-sample metadata range:

- depth: `metadata["depth_range"]`
- forward flow: `metadata["forward_flow_range"]`
- backward flow: `metadata["backward_flow_range"]`

For optical flow, preserve the component order `(delta_row, delta_column)`. The range metadata is required; do not substitute a fixed global range or simply divide by 65535.

## Important cautions

1. `uint16` alone does not imply that every field should be normalized with `/ 65535`.
2. Depth and flow require their corresponding metadata ranges for meaningful physical values.
3. The official description identifies normals as world-coordinate surface normals but does not give a complete numeric decode formula. Do not assume `raw/65535`, `raw/32767.5-1`, or another transform without checking the renderer/export path.
4. Object coordinates are described as normalized box-relative coordinates with black/white endpoints, but the exact quantization convention should be verified before preprocessing.
5. Keep MOVi-C/E preprocessing separate from the existing P4-C5 input adapter until the feature mappings and object-count behavior have been validated.
6. No training, optimizer creation, checkpoint loading, checkpoint writing, or model changes are part of this phase.

## Official references

- Google Research Kubric, `challenges/movi/movi_c.py`: https://github.com/google-research/kubric/blob/main/challenges/movi/movi_c.py
- Google Research Kubric, `challenges/movi/movi_b.py`: https://github.com/google-research/kubric/blob/main/challenges/movi/movi_b.py
- Google Research Kubric, MOVi README: https://github.com/google-research/kubric/blob/main/challenges/movi/README.md

The MOVi-C source documents the stored field shapes/dtypes and metadata-based depth/flow reconstruction. The MOVi-B description independently documents the same field semantics and ID offset convention. This reference should be updated only when MOVi-C/E-specific source or empirical raw samples support a more precise conversion.
