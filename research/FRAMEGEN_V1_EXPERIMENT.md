# BUORIN FrameGen v1 — Next-Frame Prediction

## Purpose
First frame-generation experiment: predict the next RGB frame from two observed RGB frames. This is not text-to-video and does not yet generate a complete autonomous video sequence.

## Protocol
- Kubric MOVi-A, using the existing bounded exporter.
- 96×96 RGB; 256 training, 32 validation, 32 held-out test clips.
- 24 frames per clip at 12 fps.
- Inputs: frames t-1 and t. Target: frame t+1.
- CPU training, 6,000 steps, batch 4, AdamW, learning rate 0.0001.
- Default seed 20261214; repeat with another seed before claiming repeatability.
- Baseline: copy current frame t as the prediction.
- Metrics: RGB MAE, PSNR, and improvement over the copy-current baseline.

## Model
Compact two-frame-conditioned convolutional encoder-decoder with skip connections. Predicts RGB pixels in [0,1]. Training objective is L1 pixel loss plus a small image-gradient loss.

## Success criteria
1. Training and evaluation complete successfully.
2. Held-out predicted-frame MAE is lower than the copy-current-frame baseline.
3. Repeat with a second seed.
4. Inspect predicted images and autoregressive short clips for blur, flicker, and drift.

## Limitations
Small MOVi-A sample, 96px resolution, no text conditioning, no long-range identity mechanism. One-step prediction can perform well while failing during repeated future-frame rollout. Dataset and asset licences require review before commercial use or redistribution.

PairFlow remains a separate motion-estimation model. FrameGen v1 directly predicts RGB frames and is the first actual frame-prediction stage.
