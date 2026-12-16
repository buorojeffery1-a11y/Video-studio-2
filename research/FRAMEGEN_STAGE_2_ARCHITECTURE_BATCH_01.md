# FrameGen Stage 2 — Architecture Research Batch 01

## Objective
Compare residual-frame prediction, a motion-difference feature branch, and their combination against the existing autoregressive FrameGen control. This is not text-to-video.

## Controlled configurations
- control_baseline: existing architecture.
- residual_prediction: bounded RGB residual around the last observed frame.
- motion_difference: separate feature branch encoding the difference between the two observed frames.
- combined_residual_motion: both changes.

Each configuration uses two history frames, three predicted frames, 96x96 resolution, 12,000 steps, batch size 1, learning rate 0.0001, and paired seeds 20261220 and 20261221.

## Data boundaries
Training uses only TFDS MOVi-A train. A deterministic held-out subset of train is exported to the internal validation folder but is not used for model selection in this batch. Evaluation uses official_validation, sourced from TFDS MOVi-A validation. The TFDS test split is not loaded.

## Metrics and selection
Compare predicted-frame MAE, PSNR, per-horizon MAE, temporal-difference MAE, parameter count, and repeat-last-frame baseline improvement. A variant is preferred only if frame MAE improves consistently across both seeds without materially worsening temporal-difference MAE. Otherwise retain the baseline and design another batch.

## Limitations
MOVi-A is synthetic. These results do not establish real-world video quality, text understanding, image-to-video ability, or production readiness. CPU runtime may exceed the schedule. Checkpoints are research artifacts only and require separate validation and licence review before deployment.
