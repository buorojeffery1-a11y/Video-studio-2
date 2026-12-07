# TinyMotion image-to-animation preview

The `scripts/generate_preview.py` command creates a small animated GIF from one input image and a trained `BuoronTinyMotion-v0.1` checkpoint.

```bash
python buoron/scripts/generate_preview.py \
  --image ./input.jpg \
  --checkpoint ./buoron_tiny_motion_synthetic.pt \
  --output ./motion-preview.gif
```

Defaults: 16 frames, 8 FPS, 64x64 model input. The output is resized to the input image dimensions. The image is letterboxed before inference to preserve its aspect ratio.

**Important limitation:** TinyMotion predicts a bounded pixel warp of the supplied image. It cannot create unseen objects, reconstruct occluded areas, understand text prompts, or generate realistic human/object motion. The synthetic benchmark scores are not evidence of production video quality. Treat this GIF as an engineering preview only.

The checkpoint can be downloaded from the `buoron-tinymotion-v0-1-baseline-and-metrics` artifact of the `BUORON Baseline Motion Training` GitHub Actions run. Do not commit personal images or private checkpoints to a public repository.
