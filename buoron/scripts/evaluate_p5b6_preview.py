#!/usr/bin/env python3
"""Objective diagnostics for a low-resolution P5-B6 preview (not a quality score)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def inspect(path: Path, contact_sheet: Path, report_path: Path) -> dict:
    with Image.open(path) as source:
        frames = [frame.convert("RGB").copy() for frame in __import__("PIL").ImageSequence.Iterator(source)]
    if not frames:
        raise ValueError("Preview contains no frames")
    arrays = [np.asarray(frame, dtype=np.float32) / 255.0 for frame in frames]
    frame_means = [float(a.mean()) for a in arrays]
    frame_std = [float(a.std()) for a in arrays]
    adjacent = [
        float(np.abs(arrays[i] - arrays[i - 1]).mean())
        for i in range(1, len(arrays))
    ]
    signatures = {a.tobytes() for a in arrays}
    width, height = frames[0].size
    cols = min(4, len(frames))
    rows = (len(frames) + cols - 1) // cols
    thumb_w, thumb_h = 256, 256
    sheet = Image.new("RGB", (cols * thumb_w, rows * (thumb_h + 24)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, frame in enumerate(frames):
        thumb = frame.resize((thumb_w, thumb_h))
        x, y = (i % cols) * thumb_w, (i // cols) * (thumb_h + 24)
        sheet.paste(thumb, (x, y))
        draw.text((x + 6, y + thumb_h + 4), f"Frame {i}", fill="black")
    contact_sheet.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(contact_sheet)
    result = {
        "status": "P5B6_PREVIEW_DIAGNOSTICS_COMPLETE",
        "input": str(path),
        "frame_count": len(frames),
        "resolution": [width, height],
        "unique_frame_ratio": round(len(signatures) / len(frames), 6),
        "mean_frame_luminance": round(float(np.mean(frame_means)), 6),
        "mean_frame_pixel_std": round(float(np.mean(frame_std)), 6),
        "mean_adjacent_frame_abs_difference": round(float(np.mean(adjacent)), 6) if adjacent else 0.0,
        "min_adjacent_frame_abs_difference": round(float(np.min(adjacent)), 6) if adjacent else 0.0,
        "max_adjacent_frame_abs_difference": round(float(np.max(adjacent)), 6) if adjacent else 0.0,
        "interpretation": "Diagnostics detect blank, static, or highly repetitive outputs; they do not measure semantic prompt adherence, realism, or human-perceived quality.",
        "contact_sheet": str(contact_sheet),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--contact-sheet", type=Path, default=Path("p5b6-contact-sheet.png"))
    parser.add_argument("--report", type=Path, default=Path("p5b6-diagnostics.json"))
    args = parser.parse_args()
    inspect(args.input, args.contact_sheet, args.report)


if __name__ == "__main__":
    main()
