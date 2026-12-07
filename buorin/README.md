# BUORIN — original mobile video-model research

BUORIN is the planned original model family for Video Studio. Its first target is image-to-video, designed around measured Android hardware constraints.

## Current research stage

**BUORIN TinyMotion v0.2** is a compact image-space motion-warping baseline. It predicts a bounded flow field and visibility mask, then warps a source image. It cannot invent unseen regions, new objects, or independently generate realistic scenes. It is not yet a full generative video model.

The v0.2 experiment increases the maximum normalized displacement from 0.20 to 0.45 so the model can represent the full displacement range in the controlled starter benchmark. It also increases the training budget from 100 to 1,200 CPU steps. These are testable changes, not a claim that quality has improved; held-out metrics decide that.

## Training and evaluation

The reproducible workflow generates its own controlled geometric-motion dataset, trains on the training split, and reports separate validation and test metrics. The test split is not used for model selection.

Metrics compare predicted-frame pixel MAE against a simple copy-source baseline. This is only a narrow reconstruction check, not a measure of realistic video quality or temporal perceptual quality.

## Device constraints

- Target: Android 12, ARM64, MediaTek Dimensity 700, Mali-G57 MC2.
- Start with 64×64 inputs and small models; scale only after measuring memory, latency, heat, and battery.
- Training runs on bounded GitHub-hosted CPU jobs, not on the phone.
- Keep model weights separate from app code. Do not commit personal media, datasets, API keys, or large weights.
- ONNX export and Android inference compatibility must be re-verified after architecture changes.

## Important

A successful training workflow means the code executed. It does not prove the model is useful. Only improved held-out results and later real-footage evaluation can support that conclusion.
