# BUORON — original mobile video model research

BUORON is the planned original model family for Video Studio. Its first target is image-to-video, designed around measured Android hardware rather than assuming flagship-phone capability.

## v0.1 status

The first code is **BUORON TinyMotion**, a small trainable research baseline. It predicts a bounded image-space motion field and visibility mask, then warps a source image to make a frame at a requested time. It is intentionally not described as a complete video generator: it cannot invent unseen content or independently animate objects. The purpose is to establish a reproducible data, training, export and mobile-measurement pipeline before adding latent synthesis.

## Files

- src/buoron_core/model.py — original compact PyTorch architecture.
- scripts/train.py — train from extracted video-frame sequences.
- scripts/export_onnx.py — export a trained checkpoint for runtime evaluation.
- tests/test_model.py — shape, finite-value and zero-time identity tests.
- data/README.md — dataset layout and licensing/privacy rules.

## Run the first tests

    python -m pip install -r requirements.txt
    python -m unittest discover -s tests -v

## Train a prototype

Prepare licensed frame sequences as described in data/README.md, then run:

    python scripts/train.py --data-dir /path/to/frame_sequences --steps 1000 --size 64 --device cpu

Export after training:

    python scripts/export_onnx.py buoron_tiny_motion.pt --output buoron_tiny_motion.onnx --size 64

ONNX export is not proof of Android/Vulkan compatibility. The next Android gate is operator coverage and numerical parity on the OPPO, initially with CPU fallback. Vulkan acceleration must be tested independently.

## Design constraints

- Android 12, ARM64, MediaTek Dimensity 700, Mali-G57 MC2.
- Start at 64x64, short clips and small frame counts; scale only after measured headroom.
- Keep model weights separate from app code and record checksums and licences.
- No hosted inference API, paid GPU inference, rooting or bootloader changes.
- Do not commit datasets, personal media, API keys or model weights to Git.
