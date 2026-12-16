# P5-B4D — Spatial and temporal architecture corrections

Status: implementation committed for CPU architecture validation only. No training has been run.

## Changes

- The bidirectional GRU now uses packed sequences, so right-padding tokens do not affect valid token states. Interior padding is rejected explicitly.
- Model dimensions now reject odd/too-small widths and invalid padding-token IDs.
- Predicted normalized object coordinates and visibility produce a spatial heatmap plus coordinate channels. These are fused into each frame's spatial feature map before RGB decoding.
- A temporal 3D convolution mixes neighbouring frame latents before spatial decoding.
- The inference API still accepts token IDs only. Ground-truth tracks remain supervision targets for a future, separately approved training phase.
- Tests cover padding invariance, invalid dimensions, coordinate-conditioned heatmaps, neighbour-frame gradient flow, output ranges/shapes, and the no-ground-truth inference boundary.

## Important limitations

The heatmap is a soft spatial hint, not an object mask or guarantee of correct object placement. The temporal convolution creates a path for neighbouring frames to influence one another; it does not prove smooth or realistic motion. No dataset adapter or training loop is introduced in this phase.

## Safety boundary

This commit changes architecture and tests only. It does not load MOVi, create an optimizer, train, write checkpoints, promote checkpoints, or access the TFDS test split.
