#!/usr/bin/env python3
"""Render a short research preview from a trained P5-B6 appearance checkpoint.

This is an experimental 32px research renderer, not a production text-to-video model.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
import sys

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from buoron_core.p5b4_tokenizer import P5B4Tokenizer
from buoron_core.p5b6_model import P5B6TextToVideo


def load_model(checkpoint_path: Path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("format") != "p5b6-appearance-checkpoint-v1":
        raise ValueError("Expected a p5b6-appearance-checkpoint-v1 checkpoint")
    config = checkpoint.get("backbone_config")
    tokenizer_data = checkpoint.get("tokenizer")
    if not isinstance(config, dict) or not isinstance(tokenizer_data, dict):
        raise ValueError("Checkpoint is missing backbone_config or tokenizer")
    tokenizer = P5B4Tokenizer.from_dict(tokenizer_data)
    model = P5B6TextToVideo(backbone_config=config, image_size=32)
    model.load_p5b4_backbone(checkpoint["p5b4_backbone_state_dict"], strict=True)
    model.appearance.load_state_dict(checkpoint["p5b6_appearance_state_dict"], strict=True)
    model.eval()
    return model, tokenizer


def render(checkpoint: Path, prompt: str, output: Path, fps: int = 4):
    if not prompt.strip():
        raise ValueError("Prompt must not be empty")
    if not 1 <= fps <= 30:
        raise ValueError("FPS must be between 1 and 30")
    model, tokenizer = load_model(checkpoint)
    token_ids = tokenizer.encode(prompt)
    if not token_ids:
        raise ValueError("Prompt produced no tokens")
    tokens = torch.tensor([token_ids], dtype=torch.long)
    with torch.inference_mode():
        result = model(tokens)
    video = result["video"][0].detach().cpu().clamp(0, 1)
    if video.ndim != 4 or video.shape[1] != 3:
        raise RuntimeError(f"Unexpected video tensor shape: {tuple(video.shape)}")
    frames = [
        Image.fromarray((frame.permute(1, 2, 0).numpy() * 255).round().astype("uint8"), "RGB")
        for frame in video
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() == ".gif":
        frames[0].save(output, save_all=True, append_images=frames[1:],
                       duration=round(1000 / fps), loop=0, optimize=True)
    elif output.suffix.lower() == ".mp4":
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("MP4 output requires ffmpeg; choose .gif otherwise")
        with tempfile.TemporaryDirectory(prefix="p5b6-") as temp:
            pattern = Path(temp) / "frame_%04d.png"
            for index, frame in enumerate(frames):
                frame.save(Path(temp) / f"frame_{index:04d}.png")
            command = [ffmpeg, "-y", "-loglevel", "error", "-framerate", str(fps),
                       "-i", str(pattern), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                       "-movflags", "+faststart", str(output)]
            subprocess.run(command, check=True)
    else:
        raise ValueError("Output must end in .gif or .mp4")
    metadata = {
        "status": "P5B6_RESEARCH_PREVIEW_RENDERED",
        "model": "P5-B6",
        "prompt": prompt,
        "frames": len(frames),
        "fps": fps,
        "duration_seconds": round(len(frames) / fps, 3),
        "resolution": [frames[0].width, frames[0].height],
        "limitations": [
            "Experimental low-resolution research checkpoint.",
            "A rendered file does not establish prompt adherence or production quality.",
            "Visual inspection and held-out evaluation are still required."
        ],
    }
    output.with_suffix(output.suffix + ".json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", type=Path, default=Path("p5b6_preview.gif"))
    parser.add_argument("--fps", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(render(args.checkpoint, args.prompt, args.output, args.fps), indent=2))


if __name__ == "__main__":
    main()
