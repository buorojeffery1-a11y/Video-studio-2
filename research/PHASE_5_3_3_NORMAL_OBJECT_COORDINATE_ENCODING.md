# Phase 5.3.3 — MOVi Normal and Object-Coordinate Encoding

## Scope

Read-only source-code research for the `normal` and `object_coordinates` fields in MOVi-C/E. This document records the producer-side transforms; it does not decode dataset samples, normalize tensors, train a model, or modify checkpoints.

## Verified producer transforms

The official Kubric renderer implementation is `kubric/renderer/blender_utils.py`.

### Surface normals

1. Kubric reads the EXR `Normal.X`, `Normal.Y`, and `Normal.Z` channels as floating-point values.
2. The EXR normal range is documented in the source as `[-1, 1]`.
3. `process_normal` clips each component to `[-1, 1]`, shifts it by `+1`, scales by `65535 / 2`, then casts to `uint16`.

Producer formula:

```python
raw_uint16 = ((normal_float.clip(-1.0, 1.0) + 1.0) * 65535 / 2).astype(np.uint16)
```

Mathematical inverse for values not affected by clipping, subject to uint16 quantization:

```python
normal_float_approx = raw_uint16.astype(np.float32) * (2.0 / 65535.0) - 1.0
```

These are surface normals in world coordinates. Do not treat them as camera-space normals unless a separate coordinate transform is applied and verified.

### Object coordinates

1. Kubric creates a special material using Blender's `ShaderNodeTexCoord` `Generated` output.
2. That output is written to the `ObjectCoordinates` AOV and read from the EXR as three floating-point channels.
3. `process_object_coordinates` clips each component to `[0, 1]`, multiplies by `65535`, and casts to `uint16`.

Producer formula:

```python
raw_uint16 = (object_coordinates_float.clip(0.0, 1.0) * 65535).astype(np.uint16)
```

Mathematical inverse, subject to uint16 quantization and producer-side clipping:

```python
object_coordinates_float_approx = raw_uint16.astype(np.float32) / 65535.0
```

The MOVi dataset description says these coordinates are relative to each object's bounding box: back-left-top `(1, 1, 1)` is white, and front-right-bottom `(0, 0, 0)` is black.

## Important limits

- The inverse formulas recover an approximation of the clipped producer values; they cannot restore information clipped outside the producer's allowed range.
- The formulas are different: normals map `[-1, 1]` to `[0, 65535]`; object coordinates map `[0, 1]` to `[0, 65535]`.
- Do not use a single generic `raw / 65535` transform for both fields.
- This source review does not validate the actual values in the current 24-clip MOVi-C/E audit. That still requires checking sample arrays and metadata.
- No decoder has been added to the model pipeline. Raw uint16 arrays remain preserved.

## Official source references

- Kubric renderer transforms: https://github.com/google-research/kubric/blob/main/kubric/renderer/blender_utils.py (`process_normal`, `process_object_coordinates`, `read_channels_from_exr`, `add_coordinate_material`).
- MOVi-C dataset descriptions: https://github.com/google-research/kubric/blob/main/challenges/movi/movi_c.py.
- Kubric MOVi dataset loader: https://github.com/google-research/kubric/blob/main/kubric/datasets/utils.py (`load_scene_directory`).
