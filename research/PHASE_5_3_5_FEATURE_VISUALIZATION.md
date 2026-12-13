# Phase 5.3.5 — MOVi-C/E decoded feature visualization

## Purpose

Create aligned contact sheets showing each selected source video frame beside
its decoded depth, surface normals, object coordinates, forward flow, and
backward flow. This is a visual diagnostic step after Phase 5.3.4.

## Input archive

The utility accepts one clip exported as a NumPy `.npz` archive containing:

- `video`: uint8 [T,H,W,3]
- `depth`: uint16 [T,H,W,1] or [T,H,W]
- `normal`: uint16 [T,H,W,3]
- `object_coordinates`: uint16 [T,H,W,3]
- `forward_flow`: uint16 [T,H,W,2]
- `backward_flow`: uint16 [T,H,W,2]

Pass the clip's own metadata ranges on the command line. Do not substitute a
dataset-wide range for the per-clip ranges audited in Phase 5.3.3.

## Example

```bash
python -m research.p53_feature_visualizer \
  --input-npz sample_clip.npz \
  --output-dir feature_visuals \
  --depth-range 1.65 48.22 \
  --forward-flow-range -12 12 \
  --backward-flow-range -12 12 \
  --max-frames 6
```

Use the actual range values from the selected clip's metadata, not the example
values above.

## Display conventions

- Depth is displayed in grayscale after scaling with that clip's depth range.
- Normals are mapped from signed [-1,1] values into RGB for inspection.
- Object coordinates are mapped from [0,1] into RGB.
- Flow hue indicates direction; brightness indicates magnitude relative to the
  frame's 99th-percentile magnitude. Flow channels remain (delta_row,
  delta_column); the visualization converts them to image-plane vertical and
  horizontal directions for display.

The script writes one six-panel PNG per selected frame plus
`visualization_report.json`.

## Validation limits

Unit tests use synthetic arrays and verify image creation, frame selection,
shape alignment, dtype enforcement, and missing-input rejection. They do not
yet constitute a visual review of real MOVi-C/E clips. The next validation
step must export a small real clip with its own metadata ranges and inspect the
resulting contact sheets.

This is a CPU-only visualization utility. It does not load a model, train,
fine-tune, or write checkpoints. Visual similarity is not proof of physically
correct geometry or real-world 3D understanding.
