"""Render side-by-side MOVi-C/E raw and decoded feature diagnostics.

Input is a small NPZ exported from one MOVi-C/E clip. This utility is
visualization-only: it does not train, load models, or write checkpoints.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw

from research.p53_feature_decoder import (
    decode_depth,
    decode_flow,
    decode_normals,
    decode_object_coordinates,
)


def _squeeze_channel(array: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(array)
    if arr.ndim == 4 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 3:
        raise ValueError(f"{name} must have shape [T,H,W] or [T,H,W,1], got {arr.shape}")
    return arr


def _flow_to_rgb(flow: np.ndarray) -> np.ndarray:
    """Map (delta_row, delta_column) to HSV-like color for visual inspection."""
    if flow.ndim != 3 or flow.shape[-1] != 2:
        raise ValueError(f"flow frame must have shape [H,W,2], got {flow.shape}")
    row = flow[..., 0].astype(np.float32)
    col = flow[..., 1].astype(np.float32)
    angle = np.arctan2(-row, col)
    magnitude = np.sqrt(row * row + col * col)
    finite = np.isfinite(magnitude)
    scale = float(np.percentile(magnitude[finite], 99)) if finite.any() else 0.0
    if scale <= 1e-8:
        value = np.zeros_like(magnitude)
    else:
        value = np.clip(magnitude / scale, 0.0, 1.0)
    hue = (angle / (2.0 * np.pi)) % 1.0
    saturation = np.ones_like(hue)
    h6 = hue * 6.0
    sector = np.floor(h6).astype(np.int32) % 6
    f = h6 - np.floor(h6)
    p = value * (1.0 - saturation)
    q = value * (1.0 - f * saturation)
    t = value * (1.0 - (1.0 - f) * saturation)
    channels = np.zeros((*hue.shape, 3), dtype=np.float32)
    choices = (
        (value, t, p), (q, value, p), (p, value, t),
        (p, q, value), (t, p, value), (value, p, q),
    )
    for index, choice in enumerate(choices):
        mask = sector == index
        for channel in range(3):
            channels[..., channel][mask] = choice[channel][mask]
    return np.clip(channels * 255.0, 0, 255).astype(np.uint8)


def _to_uint8_rgb(array: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(array)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"{name} frame must have shape [H,W,3], got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values")
    return np.clip(arr, 0, 255).astype(np.uint8)


def _panel(draw: ImageDraw.ImageDraw, canvas: Image.Image, image: np.ndarray,
           x: int, y: int, label: str) -> None:
    draw.text((x + 5, y + 4), label, fill=(255, 255, 255))
    panel = Image.fromarray(image, mode="RGB")
    canvas.paste(panel, (x, y + 24))


def visualize_archive(
    input_npz: Path,
    output_dir: Path,
    depth_range: Sequence[float],
    forward_flow_range: Sequence[float],
    backward_flow_range: Sequence[float],
    max_frames: int = 6,
) -> dict:
    if max_frames < 1:
        raise ValueError("max_frames must be at least 1")
    with np.load(input_npz, allow_pickle=False) as archive:
        required = ("video", "depth", "normal", "object_coordinates",
                    "forward_flow", "backward_flow")
        missing = [key for key in required if key not in archive]
        if missing:
            raise ValueError(f"NPZ is missing required arrays: {missing}")
        video = np.asarray(archive["video"])
        raw_depth = np.asarray(archive["depth"])
        raw_normals = np.asarray(archive["normal"])
        raw_coords = np.asarray(archive["object_coordinates"])
        raw_forward = np.asarray(archive["forward_flow"])
        raw_backward = np.asarray(archive["backward_flow"])

    if video.ndim != 4 or video.shape[-1] != 3 or video.dtype != np.uint8:
        raise ValueError(f"video must be uint8 [T,H,W,3], got {video.shape} {video.dtype}")
    if not np.isfinite(video).all():
        raise ValueError("video contains non-finite values")
    depth = _squeeze_channel(raw_depth, "depth")
    if depth.dtype != np.uint16:
        raise TypeError(f"depth must be uint16, got {depth.dtype}")
    if raw_normals.dtype != np.uint16 or raw_coords.dtype != np.uint16:
        raise TypeError("normal and object_coordinates must be uint16")
    if raw_forward.dtype != np.uint16 or raw_backward.dtype != np.uint16:
        raise TypeError("forward_flow and backward_flow must be uint16")
    if raw_normals.ndim != 4 or raw_normals.shape[-1] != 3:
        raise ValueError(f"normal must be [T,H,W,3], got {raw_normals.shape}")
    if raw_coords.ndim != 4 or raw_coords.shape[-1] != 3:
        raise ValueError(f"object_coordinates must be [T,H,W,3], got {raw_coords.shape}")
    for name, flow in (("forward_flow", raw_forward), ("backward_flow", raw_backward)):
        if flow.ndim != 4 or flow.shape[-1] != 2:
            raise ValueError(f"{name} must be [T,H,W,2], got {flow.shape}")

    t, h, w, _ = video.shape
    expected = (t, h, w)
    arrays = {
        "depth": depth.shape,
        "normal": raw_normals.shape[:3],
        "object_coordinates": raw_coords.shape[:3],
        "forward_flow": raw_forward.shape[:3],
        "backward_flow": raw_backward.shape[:3],
    }
    mismatched = {name: shape for name, shape in arrays.items() if shape != expected}
    if mismatched:
        raise ValueError(f"feature shapes must align with video {expected}; mismatches: {mismatched}")

    decoded_depth = decode_depth(depth, depth_range)
    decoded_normals = decode_normals(raw_normals)
    decoded_coords = decode_object_coordinates(raw_coords)
    decoded_forward = decode_flow(raw_forward, forward_flow_range)
    decoded_backward = decode_flow(raw_backward, backward_flow_range)

    low, high = (float(x) for x in depth_range)
    if high > low:
        depth_display = np.clip((decoded_depth - low) / (high - low), 0, 1)
    else:
        depth_display = np.zeros_like(decoded_depth)
    depth_rgb = np.repeat((depth_display[..., None] * 255).astype(np.uint8), 3, axis=-1)
    normal_rgb = np.clip((decoded_normals + 1.0) * 127.5, 0, 255).astype(np.uint8)
    coords_rgb = np.clip(decoded_coords * 255.0, 0, 255).astype(np.uint8)

    output_dir.mkdir(parents=True, exist_ok=True)
    indices = np.unique(np.linspace(0, t - 1, min(t, max_frames), dtype=np.int64))
    panel_h = h + 24
    canvas_size = (w * 3, panel_h * 2)
    for frame_index in indices:
        canvas = Image.new("RGB", canvas_size, (24, 24, 24))
        draw = ImageDraw.Draw(canvas)
        panels = (
            (video[frame_index], "Original video"),
            (depth_rgb[frame_index], "Decoded depth (range-scaled)"),
            (normal_rgb[frame_index], "Decoded normals (RGB)"),
            (coords_rgb[frame_index], "Object coordinates (RGB)"),
            (_flow_to_rgb(decoded_forward[frame_index]), "Forward flow (angle/magnitude)"),
            (_flow_to_rgb(decoded_backward[frame_index]), "Backward flow (angle/magnitude)"),
        )
        for panel_index, (pixels, label) in enumerate(panels):
            x = (panel_index % 3) * w
            y = (panel_index // 3) * panel_h
            _panel(draw, canvas, pixels, x, y, label)
        canvas.save(output_dir / f"frame_{int(frame_index):04d}.png")

    report = {
        "status": "VISUALIZATION_CREATED",
        "input": str(input_npz),
        "frames_total": int(t),
        "frames_rendered": [int(x) for x in indices],
        "frame_shape": [int(h), int(w)],
        "decoded_depth_range": [float(decoded_depth.min()), float(decoded_depth.max())],
        "decoded_forward_flow_range": [
            float(decoded_forward.min()), float(decoded_forward.max())
        ],
        "decoded_backward_flow_range": [
            float(decoded_backward.min()), float(decoded_backward.max())
        ],
        "outputs": [f"frame_{int(x):04d}.png" for x in indices],
        "training_performed": False,
        "model_loaded_or_created": False,
        "checkpoint_written": False,
        "notes": [
            "Flow colors encode direction as hue and per-frame 99th-percentile magnitude as brightness.",
            "Depth display is scaled using the supplied per-clip metadata range.",
            "Visual inspection can reveal alignment or decoding anomalies but does not prove physical accuracy.",
        ],
    }
    (output_dir / "visualization_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-npz", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--depth-range", type=float, nargs=2, required=True)
    parser.add_argument("--forward-flow-range", type=float, nargs=2, required=True)
    parser.add_argument("--backward-flow-range", type=float, nargs=2, required=True)
    parser.add_argument("--max-frames", type=int, default=6)
    args = parser.parse_args()
    report = visualize_archive(
        args.input_npz, args.output_dir, args.depth_range,
        args.forward_flow_range, args.backward_flow_range, args.max_frames,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
