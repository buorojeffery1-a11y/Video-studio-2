# BUORON — original mobile video model research

BUORON is the planned original model family for Video Studio. Its first target is image-to-video, designed around measured Android hardware rather than assuming flagship-phone capability.

## v0.1 status

The first code is **BUORON TinyMotion**, a small trainable research baseline. It predicts an image-space motion field and visibility mask, then warps a source image to make a frame at a requested time. It is intentionally not a complete generative video model: it cannot invent unseen content or independently animate objects. The purpose is to establish a reproducible data, training, export and mobile-measurement pipeline before adding latent synthesis.

## Files

- `src/buoron_core/model.py` — original compact PyTorch architecture.
- `scripts/train.py` — train from extracted video-frame sequences.
- `scripts/export_onnx.py` — export a trained checkpoint for runtime evaluation.
- `scripts/onnx_smoke.py` — deterministic export and ONNX Runtime numerical-parity check.
- `tests/test_model.py` — shape, finite-value and zero-time identity tests.
- `data/README.md` — dataset layout and licensing/privacy rules.

## Verify ONNX export

Install PyTorch, ONNX and ONNX Runtime, then run:

```bash
python scripts/onnx_smoke.py
```

The CI workflow runs this check and publishes `buoron-tiny-motion-onnx` as a short-lived build artifact. It checks model export and CPU numerical parity; it does not prove Android or Vulkan compatibility.

## Train a prototype

Prepare licensed frame sequences as described in `data/README.md`, then run:

```bash
python scripts/train.py --data-dir /path/to/frame_sequences --steps 1000 --size 64 --device cpu
```

Export after training:

```bash
python scripts/export_onnx.py buoron_tiny_motion.pt --output buoron_tiny_motion.onnx --size 64
```

## Device constraints

- Target: Android 12, ARM64, MediaTek Dimensity 700, Mali-G57 MC2.
- Start at 64x64, short clips and small frame counts; scale only after measured headroom.
- Keep model weights separate from app code and record checksums and licences.
- No hosted inference API, paid GPU inference, rooting or bootloader changes.
- Do not commit datasets, personal media, API keys or model weights to Git.

## Android validation gates

1. ONNX graph checker passes.
2. ONNX Runtime CPU outputs match PyTorch within tolerance.
3. Android app loads the same ONNX asset and matches reference outputs.
4. Measure latency, peak memory, thermal behaviour and battery impact on the OPPO.
5. Test any hardware acceleration separately; Vulkan compute success alone does not prove ONNX operator support.
