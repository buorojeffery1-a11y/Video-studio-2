"""CPU-only internal-consistency diagnostics for MOVi-C/E feature maps.

These checks test array alignment, segmentation IDs, normal lengths, object
coordinate bounds, positive depth, and forward/backward flow consistency.
They do not establish physical geometry accuracy or train/load a model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from research.p53_feature_decoder import (
    decode_depth, decode_flow, decode_normals, decode_object_coordinates,
)


def _squeeze_mask(value: np.ndarray) -> np.ndarray:
    arr = np.asarray(value)
    if arr.ndim == 4 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 3 or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"segmentations must be integer [T,H,W] or [T,H,W,1], got {arr.shape} {arr.dtype}")
    return arr.astype(np.int64, copy=False)


def _sample_flow_consistency(forward: np.ndarray, backward: np.ndarray) -> dict:
    """Nearest-pixel forward/backward cycle check; flow order is (row, column)."""
    t, h, w, _ = forward.shape
    errors: list[np.ndarray] = []
    valid_total = 0
    for frame in range(t - 1):
        f = forward[frame].astype(np.float32)
        b = backward[frame + 1].astype(np.float32)
        rows, cols = np.indices((h, w), dtype=np.float32)
        end_r = np.rint(rows + f[..., 0]).astype(np.int64)
        end_c = np.rint(cols + f[..., 1]).astype(np.int64)
        valid = (end_r >= 0) & (end_r < h) & (end_c >= 0) & (end_c < w)
        if not valid.any():
            continue
        reverse = b[end_r[valid], end_c[valid]]
        cycle = f[valid] + reverse
        magnitude = np.linalg.norm(cycle, axis=-1)
        finite = np.isfinite(magnitude)
        if finite.any():
            errors.append(magnitude[finite])
            valid_total += int(finite.sum())
    if not errors:
        return {"pairs_checked": max(0, t - 1), "valid_correspondences": 0,
                "median_cycle_error_px": None, "p95_cycle_error_px": None}
    values = np.concatenate(errors)
    return {"pairs_checked": max(0, t - 1), "valid_correspondences": valid_total,
            "median_cycle_error_px": float(np.median(values)),
            "p95_cycle_error_px": float(np.percentile(values, 95))}


def validate_archive(input_npz: Path, depth_range: list[float],
                     forward_flow_range: list[float],
                     backward_flow_range: list[float]) -> dict:
    with np.load(input_npz, allow_pickle=False) as z:
        required = ("video", "depth", "normal", "object_coordinates",
                    "forward_flow", "backward_flow", "segmentations")
        missing = [k for k in required if k not in z]
        if missing:
            raise ValueError(f"archive missing required arrays: {missing}")
        video = np.asarray(z["video"])
        raw_depth = np.asarray(z["depth"])
        raw_normals = np.asarray(z["normal"])
        raw_coords = np.asarray(z["object_coordinates"])
        raw_forward = np.asarray(z["forward_flow"])
        raw_backward = np.asarray(z["backward_flow"])
        segmentation = _squeeze_mask(z["segmentations"])

    if video.ndim != 4 or video.shape[-1] != 3 or video.dtype != np.uint8:
        raise ValueError(f"video must be uint8 [T,H,W,3], got {video.shape} {video.dtype}")
    t, h, w, _ = video.shape
    if raw_depth.dtype != np.uint16 or raw_normals.dtype != np.uint16 or raw_coords.dtype != np.uint16:
        raise TypeError("depth, normal, and object_coordinates must be uint16")
    if raw_forward.dtype != np.uint16 or raw_backward.dtype != np.uint16:
        raise TypeError("forward_flow and backward_flow must be uint16")
    if raw_normals.shape != (t, h, w, 3) or raw_coords.shape != (t, h, w, 3):
        raise ValueError("normal and object_coordinates must align with video and have 3 channels")
    if raw_forward.shape != (t, h, w, 2) or raw_backward.shape != (t, h, w, 2):
        raise ValueError("forward_flow and backward_flow must align with video and have 2 channels")
    depth_raw = raw_depth[..., 0] if raw_depth.ndim == 4 and raw_depth.shape[-1] == 1 else raw_depth
    if depth_raw.shape != (t, h, w) or segmentation.shape != (t, h, w):
        raise ValueError("depth and segmentation must align with video [T,H,W]")

    depth = decode_depth(depth_raw, depth_range)
    normals = decode_normals(raw_normals)
    coords = decode_object_coordinates(raw_coords)
    forward = decode_flow(raw_forward, forward_flow_range)
    backward = decode_flow(raw_backward, backward_flow_range)
    foreground = segmentation > 0
    normal_norm = np.linalg.norm(normals, axis=-1)
    normal_values = normal_norm[foreground & np.isfinite(normal_norm)]
    coord_values = coords[foreground]
    labels = np.unique(segmentation)
    object_ids = labels[labels > 0]
    per_object = {}
    for object_id in object_ids:
        mask = segmentation == object_id
        values = coords[mask]
        per_object[str(int(object_id))] = {
            "pixels": int(mask.sum()),
            "coordinate_axis_spans": [float(x) for x in (values.max(axis=0) - values.min(axis=0))],
        }
    depth_values = depth[np.isfinite(depth)]
    report = {
        "status": "PASS_INTERNAL_CONSISTENCY" if foreground.any() else "FAIL_EMPTY_FOREGROUND",
        "dataset_checks": {
            "frame_shape": [int(t), int(h), int(w)],
            "segmentation_labels_including_background": [int(x) for x in labels],
            "foreground_object_id_count": int(len(object_ids)),
            "foreground_pixel_fraction": float(foreground.mean()),
            "depth_positive_fraction": float((depth_values > 0).mean()) if depth_values.size else 0.0,
            "depth_decoded_range": [float(depth_values.min()), float(depth_values.max())] if depth_values.size else None,
            "normal_length_median_foreground": float(np.median(normal_values)) if normal_values.size else None,
            "normal_length_p05_foreground": float(np.percentile(normal_values, 5)) if normal_values.size else None,
            "normal_length_p95_foreground": float(np.percentile(normal_values, 95)) if normal_values.size else None,
            "object_coordinate_foreground_bounds": [[float(coord_values.min(axis=0)[i]), float(coord_values.max(axis=0)[i])] for i in range(3)] if coord_values.size else None,
            "object_coordinate_per_object": per_object,
            "forward_backward_flow_consistency": _sample_flow_consistency(forward, backward),
        },
        "interpretation_limits": [
            "Segmentation IDs and feature arrays are checked for alignment, not semantic correctness.",
            "Normal lengths and object-coordinate bounds are internal plausibility checks only.",
            "Nearest-pixel forward/backward flow cycle error is approximate and affected by quantization and occlusion.",
            "No camera-ray or world-pose ground-truth comparison is performed; physical geometry accuracy is not established.",
        ],
        "split": "validation",
        "training_performed": False,
        "model_loaded_or_created": False,
        "checkpoint_written": False,
        "test_split_accessed": False,
    }
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-npz", type=Path, required=True)
    p.add_argument("--output-json", type=Path, required=True)
    p.add_argument("--depth-range", type=float, nargs=2, required=True)
    p.add_argument("--forward-flow-range", type=float, nargs=2, required=True)
    p.add_argument("--backward-flow-range", type=float, nargs=2, required=True)
    a = p.parse_args()
    report = validate_archive(a.input_npz, a.depth_range, a.forward_flow_range, a.backward_flow_range)
    a.output_json.parent.mkdir(parents=True, exist_ok=True)
    a.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["status"] != "PASS_INTERNAL_CONSISTENCY":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
