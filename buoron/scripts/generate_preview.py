#!/usr/bin/env python3
"""Create a low-resolution motion-preview GIF from one image and a TinyMotion checkpoint.

This is a research preview: it warps pixels already present in the input image.
It cannot invent objects, reveal hidden regions, or produce realistic motion.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from buoron_core import BuoronTinyMotion  # noqa: E402


def prepare_image(path: Path, size: int):
    original = Image.open(path).convert("RGB")
    width, height = original.size
    fitted = ImageOps.contain(original, (size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    left = (size - fitted.width) // 2
    top = (size - fitted.height) // 2
    canvas.paste(fitted, (left, top))
    array = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
    # Pixel bounds of the actual image inside the square letterbox.
    return original, tensor, (left, top, left + fitted.width, top + fitted.height)


def generate(input_path: Path, checkpoint_path: Path, output_path: Path,
             frames: int = 16, fps: int = 8, size: int = 64) -> None:
    if frames < 2 or fps < 1 or size < 32 or size % 8:
        raise ValueError("frames must be >=2, fps >=1, and size >=32 and divisible by 8")
    original, source, crop = prepare_image(input_path, size)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("architecture") != "BuoronTinyMotion-v0.1":
        raise ValueError("Unsupported checkpoint architecture")
    model = BuoronTinyMotion().cpu().eval()
    model.load_state_dict(checkpoint["model"])
    output_frames = []
    with torch.inference_mode():
        for index in range(frames):
            # A gentle forward-and-back preview reduces the abrupt end jump.
            phase = index / (frames - 1)
            time_value = 2.0 * phase if phase <= 0.5 else 2.0 * (1.0 - phase)
            t = torch.tensor([time_value], dtype=torch.float32)
            predicted, _, _ = model(source, t)
            array = (predicted[0].clamp(0, 1).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
            frame = Image.fromarray(array).crop(crop).resize(original.size, Image.Resampling.BILINEAR)
            output_frames.append(frame)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_frames[0].save(output_path, save_all=True, append_images=output_frames[1:],
                          duration=round(1000 / fps), loop=0, optimize=True)
    print(f"Saved {len(output_frames)}-frame preview to {output_path}")
    print("LIMITATION: this is image warping only, not realistic or fully generative video.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", default=Path("buorin_motion_preview.gif"), type=Path)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--size", type=int, default=64)
    args = parser.parse_args()
    generate(args.image, args.checkpoint, args.output, args.frames, args.fps, args.size)


if __name__ == "__main__":
    main()
