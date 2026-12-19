#!/usr/bin/env python3
"""Compare P5-B6 prompt coverage and output sensitivity on a fixed checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageSequence

from generate_p5b6_video import load_model, render


PROMPTS = [
    "An object moves left.",
    "An object moves right.",
    "An object moves up.",
    "An object stays still.",
]


def frames_array(path: Path) -> np.ndarray:
    with Image.open(path) as source:
        frames = [np.asarray(frame.convert("RGB"), dtype=np.float32) / 255.0
                  for frame in ImageSequence.Iterator(source)]
    return np.stack(frames)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/p5b6-prompt-benchmark"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(17)
    _, tokenizer = load_model(args.checkpoint)
    results = []
    videos = []
    for index, prompt in enumerate(PROMPTS):
        unknown = tokenizer.unknown_tokens(prompt)
        output = args.output_dir / f"prompt-{index + 1}.gif"
        torch.manual_seed(17)
        metadata = render(args.checkpoint, prompt, output, fps=4)
        frames = frames_array(output)
        videos.append(frames)
        adjacent = np.abs(frames[1:] - frames[:-1]).mean(axis=(1, 2, 3))
        results.append({
            "prompt": prompt,
            "unknown_tokens": unknown,
            "token_count": len(tokenizer.encode(prompt)),
            "unknown_token_count": len(unknown),
            "unknown_token_ratio": round(len(unknown) / max(1, len(tokenizer.encode(prompt))), 6),
            "mean_adjacent_frame_abs_difference": round(float(adjacent.mean()), 6),
            "unique_frame_ratio": round(len({f.tobytes() for f in frames}) / len(frames), 6),
            "output": str(output),
            "renderer_metadata": metadata,
        })

    pairwise = {}
    for i in range(len(videos)):
        for j in range(i + 1, len(videos)):
            if videos[i].shape == videos[j].shape:
                pairwise[f"{i + 1}_vs_{j + 1}"] = round(float(np.abs(videos[i] - videos[j]).mean()), 6)
    report = {
        "status": "P5B6_PROMPT_BENCHMARK_COMPLETE",
        "seed": 17,
        "prompts": results,
        "pairwise_video_abs_difference": pairwise,
        "interpretation": "This is a small diagnostic, not a semantic quality score. High unknown-token ratios indicate weak prompt coverage; low pairwise differences indicate weak prompt sensitivity.",
    }
    report_path = args.output_dir / "prompt-benchmark.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
