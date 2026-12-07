#!/usr/bin/env python3
"""Generate a small, fully synthetic motion dataset for BUORON TinyMotion.

No external footage, downloads, or API calls are used. Requires Pillow.
The output layout is compatible with buoron/scripts/train.py:
  output/train/clip_00001/frame_000001.jpg
  output/validation/clip_00001/frame_000001.jpg
  output/test/clip_00001/frame_000001.jpg
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from pathlib import Path

from PIL import Image, ImageDraw

MOTIONS = ("linear", "bounce", "orbit", "pulse", "sway", "diagonal")
SHAPES = ("ellipse", "rectangle", "diamond", "triangle")


def position(motion: str, t: float, phase: float, cx: float, cy: float, amp: float):
    if motion == "linear":
        return cx + amp * (t - 0.5), cy
    if motion == "bounce":
        return cx + amp * math.sin(2 * math.pi * t), cy - abs(math.sin(2 * math.pi * t)) * amp * 0.45
    if motion == "orbit":
        a = 2 * math.pi * t + phase
        return cx + math.cos(a) * amp, cy + math.sin(a) * amp * 0.65
    if motion == "pulse":
        scale = 0.72 + 0.28 * (0.5 + 0.5 * math.sin(2 * math.pi * t + phase))
        return cx, cy, scale
    if motion == "sway":
        return cx + math.sin(2 * math.pi * t + phase) * amp, cy + math.sin(4 * math.pi * t + phase) * amp * 0.12
    return cx + amp * (t - 0.5), cy - amp * 0.55 * (t - 0.5)


def draw_object(canvas: Image.Image, shape: str, x: float, y: float,
                w: int, h: int, angle: float, color: tuple[int, int, int]):
    sprite = Image.new("RGBA", (max(8, w + 8), max(8, h + 8)), (0, 0, 0, 0))
    d = ImageDraw.Draw(sprite)
    box = (4, 4, sprite.width - 4, sprite.height - 4)
    if shape == "ellipse":
        d.ellipse(box, fill=color + (255,))
    elif shape == "rectangle":
        d.rounded_rectangle(box, radius=3, fill=color + (255,))
    elif shape == "diamond":
        d.polygon([(sprite.width // 2, 3), (sprite.width - 3, sprite.height // 2),
                   (sprite.width // 2, sprite.height - 3), (3, sprite.height // 2)], fill=color + (255,))
    else:
        d.polygon([(sprite.width // 2, 3), (sprite.width - 3, sprite.height - 3),
                   (3, sprite.height - 3)], fill=color + (255,))
    sprite = sprite.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
    canvas.alpha_composite(sprite, (round(x - sprite.width / 2), round(y - sprite.height / 2)))


def make_clip(out_dir: Path, split: str, clip_id: int, frames: int,
              size: int, rng: random.Random):
    out_dir.mkdir(parents=True, exist_ok=True)
    motion = MOTIONS[(clip_id - 1) % len(MOTIONS)]
    shape = SHAPES[(clip_id - 1) % len(SHAPES)]
    cx = rng.uniform(size * 0.38, size * 0.62)
    cy = rng.uniform(size * 0.38, size * 0.62)
    amp = rng.uniform(size * 0.10, size * 0.20)
    w = rng.randint(max(10, size // 6), max(14, size // 3))
    h = rng.randint(max(10, size // 6), max(14, size // 3))
    angle0 = rng.uniform(0, 360)
    color = tuple(rng.randint(65, 225) for _ in range(3))
    background = tuple(rng.randint(18, 48) for _ in range(3))
    records = []

    for frame_index in range(frames):
        t = frame_index / max(1, frames - 1)
        image = Image.new("RGBA", (size, size), background + (255,))
        draw = ImageDraw.Draw(image)
        # Fixed scene details help distinguish camera/object motion from a blank canvas.
        for gx in range(5, size, 16):
            for gy in range(5, size, 16):
                draw.ellipse((gx - 1, gy - 1, gx + 1, gy + 1), fill=(70, 75, 82, 255))

        result = position(motion, t, angle0 / 57.2958, cx, cy, amp)
        scale = 1.0
        if len(result) == 3:
            x, y, scale = result
        else:
            x, y = result
        angle = angle0 + (180 * t if motion in ("orbit", "linear", "diagonal") else 12 * math.sin(2 * math.pi * t))
        draw_object(image, shape, x, y, round(w * scale), round(h * scale), angle, color)

        # A second, smaller object adds limited multi-object variation in half the clips.
        if clip_id % 2 == 0:
            ox = size * 0.78 - (size * 0.16 * t)
            oy = size * 0.22 + math.sin(2 * math.pi * t) * size * 0.06
            draw_object(image, "ellipse", ox, oy, max(6, size // 10), max(6, size // 10),
                        -angle, (220, 180, 90))

        image.convert("RGB").save(out_dir / f"frame_{frame_index + 1:06d}.jpg", quality=92)
        records.append({
            "frame": frame_index + 1,
            "timestamp_seconds": round(t * 2.0, 4),
            "normalized_time": round(t, 6),
            "objects": [{
                "id": "object_1", "shape": shape, "motion": motion,
                "center_xy_pixels": [round(x, 3), round(y, 3)],
                "approx_size_wh_pixels": [round(w * scale, 3), round(h * scale, 3)],
                "rotation_degrees": round(angle % 360, 3),
                "visible": True
            }]
        })

    return {
        "clip_id": f"{split}_{clip_id:05d}",
        "split": split,
        "synthetic": True,
        "source": "BUORON procedural synthetic scene generator",
        "rights": "Generated by this project; no third-party footage used",
        "motion": motion,
        "primary_shape": shape,
        "frame_count": frames,
        "fps": (frames - 1) / 2.0,
        "size": [size, size],
        "frames": records,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--frames", type=int, default=12)
    p.add_argument("--train-clips", type=int, default=48)
    p.add_argument("--validation-clips", type=int, default=8)
    p.add_argument("--test-clips", type=int, default=8)
    p.add_argument("--seed", type=int, default=20261207)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    if args.size < 32 or args.size % 8:
        p.error("--size must be at least 32 and divisible by 8")
    if args.frames < 2 or min(args.train_clips, args.validation_clips, args.test_clips) < 1:
        p.error("frames must be >=2 and every split must contain at least one clip")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        if not args.overwrite:
            p.error(f"{args.output_dir} is not empty; pass --overwrite to replace it")
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = args.output_dir / "manifest.jsonl"
    totals = {}
    with manifest_path.open("w", encoding="utf-8") as manifest:
        clip_id = 0
        for split, count in (("train", args.train_clips),
                             ("validation", args.validation_clips),
                             ("test", args.test_clips)):
            totals[split] = {"clips": count, "frames": count * args.frames}
            for local_id in range(1, count + 1):
                clip_id += 1
                rng = random.Random(args.seed + clip_id * 1009)
                folder = args.output_dir / split / f"clip_{local_id:05d}"
                record = make_clip(folder, split, local_id + (0 if split == "train" else clip_id),
                                   args.frames, args.size, rng)
                manifest.write(json.dumps(record, separators=(",", ":")) + "\n")
    summary = {
        "dataset": "BUORON Synthetic Motion Starter v0.1",
        "synthetic_only": True,
        "seed": args.seed,
        "size": [args.size, args.size],
        "frames_per_clip": args.frames,
        "splits": totals,
        "total_clips": sum(v["clips"] for v in totals.values()),
        "total_frames": sum(v["frames"] for v in totals.values()),
        "note": "Controlled geometric motion only; not real-world scene coverage."
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
