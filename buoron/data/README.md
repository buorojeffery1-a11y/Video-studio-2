# Preparing BUORON video training data

The first TinyMotion trainer learns a limited frame-warping task from adjacent frames. It does not yet synthesize hidden content or new objects.

## 1. Collect suitable clips

Use short videos that you recorded yourself, own, or have explicit permission/licensing to use for machine-learning training. Avoid private footage of other people. Keep raw videos and extracted frames outside the public Git repository.

For a first experiment, use a few short clips with clear, continuous motion: a person walking, a moving vehicle, a turning object, or a slow camera pan. Avoid cuts, rapid flashes, and heavy motion blur. Keep a separate set of clips for later evaluation.

## 2. Install FFmpeg

Install FFmpeg on the computer or free compute environment where you prepare the dataset. The preparation script invokes the `ffmpeg` command-line program.

## 3. Extract ordered frames

Example:

```bash
python buoron/scripts/prepare_video_dataset.py \
  --input-dir ./my_source_videos \
  --output-dir ./buoron_training_data \
  --fps 4 --size 64 --max-frames 24
```

Each input video becomes a separate folder:

```
buoron_training_data/
  clip_00001/
    frame_000001.jpg
    frame_000002.jpg
    ...
  clip_00002/
    ...
  manifest.jsonl
```

The defaults are deliberately small for an initial experiment. The script does not upload footage. It records source filenames in a local manifest; do not commit that manifest if filenames are private.

## 4. Train the baseline

The current trainer accepts the extracted clip-folder layout:

```bash
python buoron/scripts/train.py --data-dir ./buoron_training_data --output ./buoron_tiny_motion.pt --size 64 --steps 1000 --batch-size 1
```

Start with a small experiment and inspect loss and generated frames before increasing steps or resolution. Training is intended for a computer/free compute environment, not the OPPO Dimensity 700 phone. The phone is the target for inference.

## Important limitations

TinyMotion v0.1 predicts a bounded image-space warp and visibility mask. It is a motion-learning baseline, not a full video diffusion/generative model. A low training loss does not prove realistic motion. Evaluate on clips not used for training, and inspect visual output for warping, ghosting, and missing regions.
