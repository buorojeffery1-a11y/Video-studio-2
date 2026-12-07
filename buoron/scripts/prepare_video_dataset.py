#!/usr/bin/env python3
"""Prepare private/licensed videos as frame-sequence folders for BUORON.

This script runs locally with FFmpeg installed. It does not upload videos.
Each source video becomes one clip folder containing ordered JPEG frames.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}


def run(command: list[str]) -> None:
    completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if completed.returncode:
        raise RuntimeError(completed.stderr[-3000:] or "FFmpeg command failed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=4.0)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--max-frames", type=int, default=24)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        parser.error(f"Input directory does not exist: {args.input_dir}")
    if args.fps <= 0 or args.size < 32 or args.size % 8 or args.max_frames < 2:
        parser.error("fps must be positive; size must be >=32 and divisible by 8; max-frames must be >=2")

    videos = sorted(p for p in args.input_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
    if not videos:
        parser.error("No supported videos found in the input directory.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.jsonl"
    records = []
    for index, video in enumerate(videos, start=1):
        clip_name = f"clip_{index:05d}"
        clip_dir = args.output_dir / clip_name
        if clip_dir.exists():
            if not args.overwrite:
                raise FileExistsError(f"{clip_dir} exists; use --overwrite to replace it.")
            shutil.rmtree(clip_dir)
        clip_dir.mkdir(parents=True)
        pattern = clip_dir / "frame_%06d.jpg"
        vf = (
            f"fps={args.fps},"
            f"scale={args.size}:{args.size}:force_original_aspect_ratio=decrease,"
            f"pad={args.size}:{args.size}:(ow-iw)/2:(oh-ih)/2"
        )
        run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(video), "-an", "-vf", vf,
            "-frames:v", str(args.max_frames), "-q:v", "3", str(pattern)
        ])
        frames = sorted(clip_dir.glob("frame_*.jpg"))
        if len(frames) < 2:
            shutil.rmtree(clip_dir)
            print(f"SKIP {video.name}: fewer than two frames at the selected sampling rate.")
            continue
        records.append({
            "clip": clip_name,
            "source_name": video.name,
            "frame_count": len(frames),
            "fps": args.fps,
            "size": args.size,
            "rights_confirmation_required": True
        })
        print(f"PREPARED {clip_name}: {len(frames)} frames from {video.name}")

    with manifest_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"\nDone: {len(records)} clips prepared in {args.output_dir}")
    print(f"Manifest: {manifest_path}")
    print("Keep the source videos and extracted frames private unless you have permission to share them.")


if __name__ == "__main__":
    main()
