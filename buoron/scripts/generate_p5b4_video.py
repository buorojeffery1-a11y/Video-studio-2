#!/usr/bin/env python3
"""Render a prompt-conditioned research clip from a P5-B4 checkpoint.

This is an inference/demo path for the existing P5-B4 decoder. It renders the
model's predicted RGB frames; it is not a claim of production-quality video.
The supplied checkpoint must include its matching train-only tokenizer.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from buoron_core.p5b4_tokenizer import P5B4Tokenizer  # noqa: E402
from buoron_core.text_to_motion import P5B4TextToMotion  # noqa: E402


def load_generator(checkpoint_path: Path):
    """Load a versioned P5-B4 checkpoint and its exact tokenizer."""
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != "p5b4-checkpoint-v1":
        raise ValueError("Unsupported checkpoint: expected p5b4-checkpoint-v1")
    config = payload.get("model_config")
    if not isinstance(config, dict):
        raise ValueError("Checkpoint is missing model_config")
    tokenizer = P5B4Tokenizer.from_dict(payload.get("tokenizer", {}))
    if int(config.get("vocab_size", -1)) != tokenizer.vocab_size:
        raise ValueError("Checkpoint model vocabulary does not match tokenizer")
    model = P5B4TextToMotion(**config).cpu().eval()
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return model, tokenizer


def render_prompt(checkpoint_path: Path, prompt: str, output_path: Path,
                  fps: int = 8, gif_loop: int = 0) -> dict:
    """Generate a short GIF or MP4 from one text prompt."""
    if not prompt.strip():
        raise ValueError("prompt must not be empty")
    if fps < 1 or fps > 60:
        raise ValueError("fps must be between 1 and 60")
    if output_path.suffix.lower() not in {".gif", ".mp4"}:
        raise ValueError("output extension must be .gif or .mp4")

    model, tokenizer = load_generator(checkpoint_path)
    token_ids = tokenizer.encode(prompt)
    if not token_ids:
        raise ValueError("prompt produced no tokens")
    tokens = torch.tensor([token_ids], dtype=torch.long)

    with torch.inference_mode():
        prediction = model(tokens)
    video = prediction["video"][0].detach().cpu().clamp(0, 1)
    if video.ndim != 4 or video.shape[1] != 3 or video.shape[0] < 1:
        raise RuntimeError("model returned an invalid [T,3,H,W] video tensor")
    frames = []
    for frame in video:
        pixels = (frame.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        frames.append(Image.fromarray(pixels, mode="RGB"))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".gif":
        frames[0].save(
            output_path, save_all=True, append_images=frames[1:],
            duration=round(1000 / fps), loop=gif_loop, optimize=True,
        )
    else:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("MP4 output requires ffmpeg installed and available on PATH; use .gif otherwise")
        with tempfile.TemporaryDirectory(prefix="buoron-p5b4-") as temp_dir:
            frame_pattern = Path(temp_dir) / "frame_%04d.png"
            for index, frame in enumerate(frames):
                frame.save(Path(temp_dir) / f"frame_{index:04d}.png")
            command = [
                ffmpeg, "-y", "-loglevel", "error", "-framerate", str(fps),
                "-i", str(frame_pattern), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(output_path),
            ]
            completed = subprocess.run(command, capture_output=True, text=True, check=False)
            if completed.returncode:
                raise RuntimeError(f"ffmpeg failed: {completed.stderr.strip()[-1200:]}")

    metadata = {
        "status": "RESEARCH_VIDEO_RENDERED",
        "prompt": prompt,
        "output": str(output_path),
        "frames": len(frames),
        "fps": fps,
        "duration_seconds": round(len(frames) / fps, 3),
        "resolution": [frames[0].width, frames[0].height],
        "model": "P5-B4",
        "limitations": [
            "This is a small research checkpoint trained on a bounded MOVi-A pilot.",
            "Visual quality and prompt adherence are not production validated.",
            "This model does not accept a reference image in this inference path.",
        ],
    }
    metadata_path = output_path.with_suffix(output_path.suffix + ".json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", type=Path, default=Path("p5b4_preview.gif"))
    parser.add_argument("--fps", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(render_prompt(args.checkpoint, args.prompt, args.output, args.fps), indent=2))


if __name__ == "__main__":
    main()
