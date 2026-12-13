#!/usr/bin/env python3
"""Create a P4-C5-layout conditioning tensor from a procedural text prompt."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from buoron_core.text_scene import parse_prompt
from buoron_core.p4c5_conditioning import scene_to_p4c5_clip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", type=Path, default=Path("text-scene-p4c5.npz"))
    parser.add_argument("--scene-json", type=Path, default=Path("text-scene-p4c5.json"))
    parser.add_argument("--frames", type=int, default=24)
    args = parser.parse_args()

    scene = parse_prompt(args.prompt, width=96, height=96)
    conditioning = scene_to_p4c5_clip(scene, frame_count=args.frames)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, conditioning=conditioning)
    args.scene_json.parent.mkdir(parents=True, exist_ok=True)
    payload = scene.to_dict()
    payload["conditioning"] = {
        "shape": list(conditioning.shape),
        "dtype": str(conditioning.dtype),
        "channel_count": 25,
        "depth_note": "synthetic flat-depth placeholder, not estimated depth",
        "category_note": "unknown channels used; no prompt-to-MOVi-vocabulary mapping",
        "model_inference_performed": False,
    }
    args.scene_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({
        "conditioning_path": str(args.output),
        "scene_json_path": str(args.scene_json),
        "shape": list(conditioning.shape),
        "model_inference_performed": False,
    }, indent=2))


if __name__ == "__main__":
    main()
