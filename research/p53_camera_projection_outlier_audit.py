"""Audit the largest residuals from the isolated MOVi camera projection candidate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow_datasets as tfds

from research.p53_camera_projection_candidate import (
    EPS, project_world_points_candidate, quat_wxyz_to_matrix,
)

DATASETS = ("movi_c/128x128", "movi_e/128x128")
DATA_DIR = "gs://kubric-public/tfds"


def box_diagnostics(corners, position, quaternion, focal, sensor, height, width):
    points = np.asarray(corners, dtype=np.float64)
    rotation = quat_wxyz_to_matrix(quaternion)
    camera_points = (points - np.asarray(position, dtype=np.float64)) @ rotation
    depth = -camera_points[:, 2]
    valid = np.isfinite(camera_points).all(axis=1) & (depth > EPS)
    if not bool(np.all(valid)):
        return {"valid": False, "valid_corner_count": int(valid.sum())}
    sensor_height = sensor * height / width
    projected = np.stack([
        0.5 - (camera_points[:, 1] / depth) * (focal / sensor_height),
        0.5 + (camera_points[:, 0] / depth) * (focal / sensor),
    ], axis=-1)
    raw_box = np.array([
        projected[:, 0].min(), projected[:, 1].min(),
        projected[:, 0].max(), projected[:, 1].max(),
    ])
    clipped_box = np.clip(raw_box, 0.0, 1.0)
    return {
        "valid": True,
        "min_depth": float(depth.min()),
        "max_depth": float(depth.max()),
        "raw_box": raw_box.tolist(),
        "clipped_box": clipped_box.tolist(),
        "outside_corner_count": int(np.logical_or(
            np.any(projected < 0.0, axis=1), np.any(projected > 1.0, axis=1)
        ).sum()),
        "clipped_bound_count": int(np.count_nonzero(raw_box != clipped_box)),
        "raw_box_area": float(max(0.0, raw_box[2] - raw_box[0]) * max(0.0, raw_box[3] - raw_box[1])),
    }


def audit_dataset(name: str, clip_count: int, top_k: int) -> dict[str, Any]:
    builder = tfds.builder(name, data_dir=DATA_DIR)
    if "validation" not in builder.info.splits:
        raise ValueError(f"{name}: validation split missing")
    dataset = tfds.load(name, split="validation", data_dir=DATA_DIR, download=False, shuffle_files=False)
    records = []
    total_pairs = invalid = clipped = outside = 0
    for clip_index, sample in enumerate(tfds.as_numpy(dataset.take(clip_count))):
        video = np.asarray(sample["video"])
        _, height, width = video.shape[:3]
        camera, instances = sample["camera"], sample["instances"]
        positions = np.asarray(camera["positions"], dtype=np.float64)
        quaternions = np.asarray(camera["quaternions"], dtype=np.float64)
        focal = float(np.asarray(camera["focal_length"]))
        sensor = float(np.asarray(camera["sensor_width"]))
        boxes3d = np.asarray(instances["bboxes_3d"], dtype=np.float64)
        native_boxes = list(instances["bboxes"])
        native_frames = list(instances["bbox_frames"])
        if len(native_boxes) != boxes3d.shape[0] or len(native_frames) != boxes3d.shape[0]:
            raise ValueError(f"{name}: native annotation rows do not match object count")
        for object_index, (object_boxes, object_frames) in enumerate(zip(native_boxes, native_frames)):
            for target, frame in zip(np.asarray(object_boxes), np.asarray(object_frames, dtype=np.int64)):
                if frame < 0 or frame >= len(video):
                    raise ValueError(f"{name}: native frame index out of range")
                total_pairs += 1
                diag = box_diagnostics(
                    boxes3d[object_index, frame], positions[frame], quaternions[frame],
                    focal, sensor, height, width,
                )
                if not diag["valid"]:
                    invalid += 1
                    continue
                projected, valid = project_world_points_candidate(
                    boxes3d[object_index, frame], positions[frame], quaternions[frame],
                    focal, sensor, height, width,
                )
                if not bool(np.all(valid)):
                    invalid += 1
                    continue
                candidate = np.array([
                    projected[:, 0].min(), projected[:, 1].min(),
                    projected[:, 0].max(), projected[:, 1].max(),
                ])
                residual = np.abs(candidate - np.asarray(target, dtype=np.float64))
                if diag["clipped_bound_count"]:
                    clipped += 1
                if diag["outside_corner_count"]:
                    outside += 1
                records.append({
                    "clip_index": clip_index,
                    "object_index": object_index,
                    "frame_index": int(frame),
                    "mean_abs_coordinate_error": float(residual.mean()),
                    "max_abs_coordinate_error": float(residual.max()),
                    "coordinate_errors_ymin_xmin_ymax_xmax": residual.tolist(),
                    "native_box": np.asarray(target, dtype=np.float64).tolist(),
                    **diag,
                })
    if len(records) == 0:
        raise RuntimeError(f"{name}: no valid projected boxes")
    records.sort(key=lambda row: row["mean_abs_coordinate_error"], reverse=True)
    errors = np.asarray([row["mean_abs_coordinate_error"] for row in records])
    return {
        "dataset": name,
        "split": "validation",
        "clips_evaluated": clip_count,
        "native_box_frame_pairs": total_pairs,
        "valid_projected_pairs": len(records),
        "invalid_projection_pairs": invalid,
        "pairs_with_out_of_frame_corners": outside,
        "pairs_with_clipped_box_bounds": clipped,
        "mean_box_error": float(errors.mean()),
        "p95_box_error": float(np.percentile(errors, 95)),
        "max_box_error": float(errors.max()),
        "worst_cases": records[:top_k],
        "training_performed": False,
        "test_split_accessed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=25)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 2 <= args.clips <= 32 or not 1 <= args.top_k <= 100:
        parser.error("--clips must be 2..32 and --top-k 1..100")
    report = {
        "phase": "5.3.15",
        "purpose": "diagnose large per-box residuals without changing projection code",
        "datasets": [audit_dataset(name, args.clips, args.top_k) for name in DATASETS],
        "limitations": [
            "Synthetic Kubric validation data only.",
            "Residual patterns identify correlations, not causal proof.",
            "This diagnostic does not authorize replacing shared projection code.",
        ],
        "model_loaded_or_created": False,
        "optimizer_created": False,
        "checkpoint_written": False,
        "test_split_accessed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
