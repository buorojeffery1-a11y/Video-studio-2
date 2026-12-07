#!/usr/bin/env python3
"""Render a held-out completion-model preview: source | prediction | target."""
from __future__ import annotations
import argparse
from pathlib import Path
import torch
from PIL import Image, ImageDraw
import numpy as np
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from buoron_core import BuorinTinyMotionCompletion


def load_frame(path: Path, size: int) -> torch.Tensor:
    image = Image.open(path).convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32).copy() / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--clip", type=str, default="", help="Optional exact clip folder name")
    args = parser.parse_args()
    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if checkpoint.get("architecture") != "BuorinTinyMotionCompletion-v0.1":
        raise ValueError("Unexpected checkpoint architecture")
    model = BuorinTinyMotionCompletion().to(device).eval()
    model.load_state_dict(checkpoint["model"])
    clips = sorted(p for p in args.data_dir.iterdir() if p.is_dir())
    if args.clip:
        clips = [p for p in clips if p.name == args.clip]
    if not clips:
        raise ValueError("No matching test clip found")
    clip = clips[0]
    paths = sorted(p for p in clip.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    if len(paths) < 2:
        raise ValueError("Test clip must contain at least two frames")
    source = load_frame(paths[0], args.size).to(device)
    frames = []
    labels = ["SOURCE", "PREDICTION", "TARGET"]
    with torch.inference_mode():
        for index, path in enumerate(paths[1:], start=1):
            target = load_frame(path, args.size).to(device)
            t = torch.tensor([index / (len(paths) - 1)], device=device)
            prediction, _, _ = model(source, t)
            panels = [source[0], prediction[0].clamp(0, 1), target[0]]
            canvas = Image.new("RGB", (args.size * 3, args.size + 22), "white")
            draw = ImageDraw.Draw(canvas)
            for panel_index, (label, tensor) in enumerate(zip(labels, panels)):
                arr = (tensor.detach().cpu().permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)
                tile = Image.fromarray(arr, "RGB")
                canvas.paste(tile, (panel_index * args.size, 22))
                draw.text((panel_index * args.size + 3, 5), label, fill="black")
            frames.append(canvas.resize((args.size * 6, (args.size + 22) * 2), Image.Resampling.NEAREST))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(args.output, save_all=True, append_images=frames[1:], duration=180, loop=0, optimize=True)
    print(f"Saved visual preview for {clip.name}: {len(frames)} frames -> {args.output}")

if __name__ == "__main__":
    main()
