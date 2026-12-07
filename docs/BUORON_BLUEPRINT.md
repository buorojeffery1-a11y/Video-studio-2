# BUORON technical blueprint — v0.1

Date: 2026-12-07  
Status: initial engineering specification; targets are hypotheses until measured.

## Mission

Build an original image-to-video model family and inference engine that can run locally on supported Android phones. The first target is the OPPO CPH2321 (MediaTek MT6833V/ZA / Dimensity 700, Mali-G57 MC2, Android 12, 64-bit ARM). The model must be designed for constrained memory and thermal budgets, not merely compressed after training.

## What is already verified on the target phone

- Vulkan device and compute queue discovery succeeded.
- Small Vulkan compute shader dispatch and readback passed.
- 4,096-work-item compute test passed.
- 1 MiB Vulkan buffer allocation/bind passed.
- 4 KiB GPU buffer copy and readback passed.
- A tiny 4→4→2 CPU neural-network forward pass loaded weights and passed expected-output checks.

These tests establish basic primitives only. They do not prove convolution, attention, ONNX operators, neural-network GPU inference, sustained performance, or video generation.

## v0.1 model scope

BUORON TinyMotion is a deliberately limited first model. It accepts one RGB source image and a normalized time value. A compact convolutional encoder/decoder predicts a bounded two-channel displacement field and a one-channel visibility mask. A differentiable sampler warps the source image to produce a target frame.

This is a learning baseline for motion-field prediction and the mobile deployment pipeline. It cannot synthesize hidden pixels, create new objects, or produce complex independent object motion. A later BUORON latent-video model must learn appearance and temporal dynamics, not merely warp pixels.

## Planned model evolution

1. TinyMotion: bounded frame warping; data loader, training, export, numerical parity.
2. MotionControl: add explicit camera/object-motion conditioning and better occlusion handling.
3. LatentFrame: encode images into a compact latent representation and decode newly synthesized content.
4. TemporalCore: predict multiple latent frames jointly or in bounded chunks to maintain temporal consistency.
5. DistilledMobile: train a teacher/student pair and distill to a small number of inference steps; quantize only after quality and stability tests.

Each stage must have a separate checkpoint format, version, dataset manifest and evaluation report.

## Mobile execution design

- App: Kotlin Android shell, local image picker, project storage, progress, cancellation and preview.
- Bridge: JNI interface with getDeviceInfo, loadModel, generateFrame, cancel, release and structured error codes.
- First runtime: ONNX Runtime CPU evaluation for correctness and operator coverage; this is a test path, not the final accelerator choice.
- Accelerator: native Vulkan compute kernels only after operator-level correctness tests. A Vulkan compute queue does not imply that a complete ML graph can run on it.
- Memory: fixed small input sizes, bounded frame batches, explicit tensor lifetimes, release between stages and no unbounded allocations.
- Video output: Android MediaCodec encodes generated frames to MP4; encoding is separate from model inference.
- Offline: after model files are installed, inference must not call remote generation services.

## Initial experimental targets (not promises)

- Training/debug resolution: 64x64 RGB.
- Initial clip: 4–8 frames.
- Batch size on phone: 1.
- CPU fallback first; GPU path only after parity tests.
- Record model parameter count, checkpoint bytes, peak process memory, per-frame latency, temperature trend, battery drain and visual quality.

Do not set a 720p or real-time target for the Dimensity 700 until measured evidence supports it.

## Data and training

The first training code expects extracted frame sequences. Training data must be owned, permissioned, or explicitly licensed for machine-learning training. Keep private data outside Git. The v0.1 objective is photometric reconstruction with flow smoothness and visibility regularization. Evaluation must use held-out clips, not only training clips.

Training is initially expected on a separate computer or genuinely free compute environment; the phone is the target inference device. We must not imply the phone can train a large video model from scratch.

## Quality gates

1. Unit tests and deterministic CPU forward pass.
2. Train on a tiny curated dataset and show loss decreases on held-out clips.
3. Export ONNX and compare PyTorch/ONNX outputs numerically.
4. Android CPU inference: confirm operator coverage, latency, memory and repeatability.
5. Vulkan micro-kernels: compare against CPU reference for each operator.
6. Short local video encode and playback test.
7. Only then expand resolution, frame count and model capacity.

## Research rules

Study MobileI2V, MOVD, MobileWan, Saient and Wan as references. Borrow ideas, not branding or unlicensed code/weights. Record code licence, checkpoint licence, third-party dependencies and any platform-specific constraints separately. Published performance on iPhone 15 Pro, Galaxy S24 or Snapdragon flagships is not evidence of performance on Dimensity 700.
