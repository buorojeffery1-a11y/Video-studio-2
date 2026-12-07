#!/usr/bin/env python3
"""Evaluate BUORON TinyMotion on held-out frame sequences.

Reports warped-frame MAE/PSNR against a copy-source baseline. This is a
pixel reconstruction check, not a complete measure of perceptual video quality.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from buoron_core import BuoronTinyMotion


def load_image(path: Path, size: int) -> torch.Tensor:
    image = Image.open(path).convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1)


def evaluate(data_dir: Path, checkpoint_path: Path, size: int, device: torch.device) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = BuoronTinyMotion().to(device).eval()
    model.load_state_dict(checkpoint["model"])

    clips = sorted(p for p in data_dir.iterdir() if p.is_dir())
    if not clips:
        raise ValueError(f"No clip folders found in {data_dir}")

    model_abs_errors = []
    baseline_abs_errors = []
    model_mse_values = []
    count = 0

    with torch.inference_mode():
        for clip in clips:
            frames = sorted(
                p for p in clip.iterdir()
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
            )
            if len(frames) < 2:
                continue
            source = load_image(frames[0], size).unsqueeze(0).to(device)
            for index, target_path in enumerate(frames[1:], start=1):
                target = load_image(target_path, size).unsqueeze(0).to(device)
                t = torch.tensor([index / (len(frames) - 1)], dtype=torch.float32, device=device)
                predicted, _, _ = model(source, t)
                model_error = (predicted - target).abs().mean().item()
                baseline_error = (source - target).abs().mean().item()
                mse = torch.mean((predicted - target) ** 2).item()
                model_abs_errors.append(model_error)
                baseline_abs_errors.append(baseline_error)
                model_mse_values.append(mse)
                count += 1

    if count == 0:
        raise ValueError(f"No usable frame pairs found in {data_dir}")

    model_mae = float(np.mean(model_abs_errors))
    baseline_mae = float(np.mean(baseline_abs_errors))
    mse = float(np.mean(model_mse_values))
    psnr = float(10.0 * np.log10(1.0 / max(mse, 1e-12)))
    improvement = (baseline_mae - model_mae) / max(baseline_mae, 1e-12) * 100.0

    return {
        "split": data_dir.name,
        "clips": len(clips),
        "frame_pairs": count,
        "image_size": size,
        "model_mae": model_mae,
        "copy_source_baseline_mae": baseline_mae,
        "mae_improvement_percent_vs_copy_source": float(improvement),
        "model_psnr_db": psnr,
        "interpretation": (
            "Lower MAE is better. Positive improvement means the predicted warp "
            "is closer to the target than copying the source image. Synthetic "
            "geometric benchmark only; not a measure of realistic video generation."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    result = evaluate(args.data_dir, args.checkpoint, args.size, device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
