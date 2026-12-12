# P5-C — Prompt Encoder + FiLM Conditioning

## Purpose

P5-B's fixed prompt channels showed almost no difference between matched and shuffled prompts. P5-C replaces that direct input concatenation with a learned prompt encoder and feature-wise linear modulation (FiLM).

## Architecture

- The original 25-channel P4-C5 scene/appearance input remains unchanged.
- A 15-value MOVi-A attribute vector enters a two-layer 64-unit prompt encoder.
- The resulting prompt embedding generates scale and shift values at four U-Net feature stages: the bottleneck and three decoder resolutions.
- Each FiLM adapter starts with zero weights and zero biases. Therefore, before training, its transformation is exactly the identity and the rebuilt graph should reproduce the frozen P4-C5 model.
- Existing P4-C5 convolution, normalization, upsampling, skip-connection and RGB layers are reused with their original weights.

## Safety and experiment controls

- All work is isolated on branch `research/p5c-film-conditioning`.
- P4-C5 on `main` is not modified.
- The workflow is manual-only and runs architecture verification, not training.
- The script refuses to run unless the caller chooses either `--verify-only` or the explicit `--train` flag.
- Training is not authorized by this implementation and must be separately approved.
- The script checks the exact expected P4-C5 checkpoint SHA-256 before building the model.

## Current scope and limitations

This is a structured attribute-prompt experiment on synthetic Kubric MOVi-A scenes. The 15-token vocabulary is not unrestricted language understanding. It does not yet support arbitrary user prompts, reference images, real-world scenes, or general text-to-video generation.

## Verification

Run the manual GitHub Actions workflow **BUORIN Phase 5 P5-C FiLM Architecture Verification**. It downloads the exact P4-C5 checkpoint, checks its hash, compiles the Python sources, and verifies that zero-initialized FiLM produces the same output as P4-C5 within a maximum absolute error of 1e-5. It does not download MOVi-A or start training.
