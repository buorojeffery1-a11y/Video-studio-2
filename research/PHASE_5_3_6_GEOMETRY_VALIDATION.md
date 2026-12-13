# Phase 5.3.6 — MOVi-C/E feature alignment and geometry diagnostics

## Goal

Run CPU-only internal-consistency checks on one held-out validation clip from each of MOVi-C and MOVi-E. This phase extends the 5.3.5 visualization export with segmentation masks and numerical checks.

## Checks

- Every feature tensor must align with the video frame count and image dimensions.
- Segmentation is read as integer IDs; zero is treated as background and positive IDs as foreground instances. The report lists observed IDs and per-object pixel counts.
- Decoded depth is summarized for positivity and range.
- Decoded surface-normal lengths are summarized over foreground pixels.
- Decoded object coordinates are checked for finite values and summarized within each segmentation ID.
- Forward flow is followed to the nearest next-frame pixel and combined with backward flow there. Median and 95th-percentile cycle errors are reported in pixels.

## Limits

These are internal consistency and alignment diagnostics, not a ground-truth geometry benchmark. The nearest-pixel flow cycle is approximate and affected by quantization, occlusion, and motion boundaries. Coordinate bounds and normal lengths do not establish correct camera/world geometry. This phase does not yet compare depth against camera rays or object pose annotations.

The workflow is manually dispatched, validation-split only, CPU-only, and does not load a model, train, fine-tune, access test split, or write checkpoints.
