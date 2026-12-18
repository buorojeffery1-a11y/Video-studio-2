# P5-B6: Latent appearance generation

## Purpose
P5-B4 already encodes text into temporal tokens and predicts object trajectories/visibility. P5-B6 adds a separate learned latent-appearance decoder so the model can learn frame content rather than relying on the earlier direct RGB decoder.

## Architecture
- Reuses the P5-B4 text encoder, temporal queries, trajectory head and visibility head.
- Projects each temporal token into a compact 4x4 spatial latent grid.
- Applies temporal 3D convolutions so neighboring frames share appearance information.
- Fuses learned latent features with normalized spatial coordinates, trajectory heatmaps and visibility maps.
- Uses residual learned upsampling blocks to decode RGB frames at the configured output size.
- Adds spatial-gradient reconstruction loss and a temporal consistency diagnostic/loss component.

## Checkpoint compatibility
A P5-B4 checkpoint can initialise the `P5B6TextToVideo.backbone` weights. The P5-B6 appearance decoder has new parameters and is randomly initialised; it must be trained before its generated images can be considered useful. The existing P5-B4 checkpoint is not silently modified.

## Validation
Run:

```bash
cd buoron
python -m unittest tests.test_p5b6_appearance -v
```

The tests check tensor shapes, finite bounded RGB output, gradient propagation, temporal-loss behavior, spatial-gradient reconstruction behavior, and full-model wiring. Passing tests validates software behavior only, not visual quality.

## Current status and limitations
P5-B6 is an architecture implementation, not a trained model. It has not yet been trained on a real video dataset, evaluated for prompt adherence, tested for long-range identity consistency, or promoted to production. The next stage is a data-only smoke test and a carefully bounded training design, followed by explicit approval before optimizer steps are run.
