# P5-B3D — Grounded Motion-Text Audit

## Purpose

Test whether MOVi-A segmentation tracks can support conservative, reproducible image-plane motion captions before any new model training.

## Implementation

- Uses the same positive segmentation object ID across frames as the track key.
- Computes each visible object's normalized per-frame segmentation centroid.
- Uses first-to-last displacement, path length, straightness, and adjacent-frame steps to classify direction, stationary, ambiguous/complex, or insufficient tracks.
- Links every phrase to that object's persistent dataset ID and static appearance labels.
- Uses image-plane wording ("shifts right in the frame"), not unsupported world-space or causal claims.
- Does not infer depth motion, walking, running, jumping, or interaction.
- Writes clip-level captions, track measurements, aggregate coverage/class counts, and small contact sheets for human review.

## Data boundaries

Reads bounded prefixes of the named MOVi-A `train` and `validation` splits only. The validation prefix is the official validation split. No TFDS test split is loaded. Splits are kept at whole-clip granularity.

## Acceptance / interpretation

A PASS means the audit executed and produced traceable captions and reports; it does not mean the captions are semantically correct or visually reviewed. Human inspection of both contact sheets remains required before using these captions for training. Ambiguous tracks remain explicitly ambiguous.

No training, model creation, optimizer creation, checkpoint loading, checkpoint writing, or checkpoint promotion occurs in this phase.
