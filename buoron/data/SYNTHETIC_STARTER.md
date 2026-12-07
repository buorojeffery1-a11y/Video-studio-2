# BUORON starter dataset

## What this prepares

The synthetic generator creates small, deterministic 64x64 scene clips for basic motion learning. It uses Pillow to draw geometric objects and saves ordered JPEG frames. No external footage, API, or paid service is used.

Default dataset:
- 48 training clips
- 8 validation clips
- 8 held-out test clips
- 12 frames per clip
- 64x64 pixels
- 768 frames total

Motion types include linear translation, bounce, orbit-like paths, pulse/scale, sway, and diagonal movement. A subset of clips includes a second moving object. Per-frame object centers, approximate sizes, rotations, timestamps, motion labels, and split names are recorded in `manifest.jsonl`.

## Generate it

Install Python and Pillow:

```bash
python -m pip install Pillow
python buoron/scripts/generate_synthetic_motion_dataset.py --output-dir ./buoron_synthetic_data
```

The output is split by source clip:

```
buoron_synthetic_data/
  train/clip_00001/frame_000001.jpg
  validation/clip_00001/frame_000001.jpg
  test/clip_00001/frame_000001.jpg
  manifest.jsonl
  summary.json
```

## Train the current baseline

The existing TinyMotion trainer accepts a folder whose immediate children are clip folders. Use the training split only:

```bash
python buoron/scripts/train.py --data-dir ./buoron_synthetic_data/train --output ./buoron_tiny_motion_synthetic.pt --size 64 --steps 100 --batch-size 4
```

Validation and test clips must remain held out. The current trainer does not yet calculate validation metrics automatically; evaluate generated frames separately and do not tune against the test split.

## Important limitations

This is a controlled synthetic starter dataset, not a complete video-generation dataset. Geometric shapes do not teach realistic humans, animals, faces, water, smoke, complex physics, or semantic scene understanding. TinyMotion v0.1 learns bounded image-space warping and cannot invent hidden regions or new objects. Low training loss on this dataset is not evidence of photorealistic generation.

For real footage, use only videos you recorded or have explicit permission/licensing to use for model training. Keep private videos and extracted frames outside the public Git repository. Add external datasets only after reviewing their exact original licence and privacy/consent conditions.
