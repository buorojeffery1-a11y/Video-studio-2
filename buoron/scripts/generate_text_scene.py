#!/usr/bin/env python3
"""Generate a short CPU-only procedural MP4 from a supported text prompt."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from buoron_core.text_scene import export_mp4, parse_prompt  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", type=Path, default=Path("scene.mp4"))
    parser.add_argument("--scene-json", type=Path, default=Path("scene.json"))
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--size", type=int, default=128)
    args = parser.parse_args()

    scene = parse_prompt(args.prompt, args.size, args.size)
    scene.save_json(args.scene_json)
    output = export_mp4(scene, args.output, args.frames, args.fps)
    print(json.dumps({
        "status": "COMPLETED",
        "engine": "procedural_cpu_text_scene_v0",
        "prompt": args.prompt,
        "objects": len(scene.objects),
        "frames": args.frames,
        "fps": args.fps,
        "resolution": [scene.width, scene.height],
        "mp4": str(output),
        "scene_json": str(args.scene_json),
        "learned_model_used": False,
        "training_performed": False,
    }, indent=2))


if __name__ == "__main__":
    main()
