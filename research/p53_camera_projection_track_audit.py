"""Track persistent camera-projection residuals for individual objects across frames.

Validation-only diagnostic. It does not modify shared projection code or train a model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow_datasets as tfds

from research.p53_camera_projection_candidate import (
    EPS,
    project_world_points_candidate,
    quat_wxyz_to_matrix,
)

DATASETS = ("movi_c/128x128", "movi_e/128x128")
DATA_DIR = "gs://kubric-public/tfds"


def box_from_points(points: np.ndarray) -> np.ndarray:
    p = np.asarray(points, dtype=np.float64)
    return np.array([p[:, 0].min(), p[:, 1].min(),
                     p[:, 0].max(), p[:, 1].max()])


def track_summary(rows: list[dict[str, Any]], run_length: int = 3) -> dict[str, Any]:
    ordered = sorted(rows, key=lambda row: row["frame_index"])
    errors = np.asarray([row["clipped_mae"] for row in ordered], dtype=np.float64)
    best_run = {"length": 0, "start_frame": None, "mean_clipped_mae": None}
    current: list[dict[str, Any]] = []
    for row in ordered:
        if current and row["frame_index"] != current[-1]["frame_index"] + 1:
            current = []
        current.append(row)
        if len(current) >= run_length:
            candidate = current[-run_length:]
            mean_error = float(np.mean([x["clipped_mae"] for x in candidate]))
            if mean_error > (best_run["mean_clipped_mae"] or -1):
                best_run = {"length": run_length,
                            "start_frame": candidate[0]["frame_index"],
                            "mean_clipped_mae": mean_error}
    return {
        "frames_observed": len(ordered),
        "mean_clipped_mae": float(errors.mean()) if errors.size else None,
        "max_clipped_mae": float(errors.max()) if errors.size else None,
        "best_consecutive_run": best_run,
        "first_frame": ordered[0]["frame_index"] if ordered else None,
        "last_frame": ordered[-1]["frame_index"] if ordered else None,
    }


def inspect_dataset(name: str, clips: int) -> dict[str, Any]:
    builder = tfds.builder(name, data_dir=DATA_DIR)
    if "validation" not in builder.info.splits:
        raise ValueError(f"{name}: validation split missing")
    ds = tfds.load(name, split="validation", data_dir=DATA_DIR,
                   download=False, shuffle_files=False)
    tracks: dict[tuple[int, int], list[dict[str, Any]]] = {}
    invalid = 0
    for clip_index, sample in enumerate(tfds.as_numpy(ds.take(clips))):
        video = np.asarray(sample["video"])
        _, height, width = video.shape[:3]
        camera, instances = sample["camera"], sample["instances"]
        positions = np.asarray(camera["positions"], dtype=np.float64)
        quats = np.asarray(camera["quaternions"], dtype=np.float64)
        focal = float(np.asarray(camera["focal_length"]))
        sensor = float(np.asarray(camera["sensor_width"]))
        corners_all = np.asarray(instances["bboxes_3d"], dtype=np.float64)
        native_boxes = list(instances["bboxes"])
        native_frames = list(instances["bbox_frames"])
        for obj_index, (obj_boxes, obj_frames) in enumerate(zip(native_boxes, native_frames)):
            for native, frame in zip(np.asarray(obj_boxes), np.asarray(obj_frames, dtype=int)):
                if frame < 0 or frame >= len(video):
                    raise ValueError("native bbox frame index out of range")
                rotation = quat_wxyz_to_matrix(quats[frame])
                world = corners_all[obj_index, frame]
                camera_points = (world - positions[frame]) @ rotation
                depths = -camera_points[:, 2]
                if not np.isfinite(camera_points).all() or np.any(depths <= EPS):
                    invalid += 1
                    continue
                projected, valid = project_world_points_candidate(
                    world, positions[frame], quats[frame], focal, sensor, height, width
                )
                if not bool(np.all(valid)):
                    invalid += 1
                    continue
                raw_box = box_from_points(projected)
                clipped_box = np.clip(raw_box, 0.0, 1.0)
                native = np.asarray(native, dtype=np.float64)
                residual = np.abs(clipped_box - native)
                row = {
                    "clip_index": clip_index,
                    "object_index": obj_index,
                    "frame_index": int(frame),
                    "clipped_mae": float(residual.mean()),
                    "raw_mae": float(np.abs(raw_box - native).mean()),
                    "raw_box": raw_box.tolist(),
                    "clipped_box": clipped_box.tolist(),
                    "native_box": native.tolist(),
                    "projected_width": float(raw_box[3] - raw_box[1]),
                    "projected_height": float(raw_box[2] - raw_box[0]),
                    "native_width": float(native[3] - native[1]),
                    "native_height": float(native[2] - native[0]),
                    "depth_min": float(depths.min()),
                    "depth_median": float(np.median(depths)),
                    "depth_max": float(depths.max()),
                    "depth_range": float(depths.max() - depths.min()),
                    "camera_corner_x_range": float(np.ptp(camera_points[:, 0])),
                    "camera_corner_y_range": float(np.ptp(camera_points[:, 1])),
                    "camera_corner_z_range": float(np.ptp(camera_points[:, 2])),
                    "projected_corners_outside": int(np.logical_or(
                        np.any(projected < 0.0, axis=1),
                        np.any(projected > 1.0, axis=1)).sum()),
                }
                tracks.setdefault((clip_index, obj_index), []).append(row)

    summaries = []
    for (clip_index, object_index), rows in tracks.items():
        summary = track_summary(rows)
        summaries.append({"clip_index": clip_index, "object_index": object_index,
                          **summary, "frames": rows})
    summaries.sort(key=lambda x: (x["best_consecutive_run"]["mean_clipped_mae"] or 0),
                   reverse=True)
    focus = next((x for x in summaries
                  if x["clip_index"] == 18 and x["object_index"] == 7), None)
    return {
        "dataset": name, "split": "validation", "clips_evaluated": clips,
        "valid_object_tracks": len(summaries), "invalid_pairs": invalid,
        "persistent_tracks_ranked": [
            {k: v for k, v in x.items() if k != "frames"} for x in summaries[:25]
        ],
        "focus_clip18_object7": focus,
        "training_performed": False, "test_split_accessed": False,
        "model_or_optimizer_created": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clips", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 2 <= args.clips <= 32:
        parser.error("--clips must be 2..32")
    report = {
        "phase": "5.3.17",
        "purpose": "track persistent per-object projection residuals and camera-space diagnostics over time",
        "datasets": [inspect_dataset(name, args.clips) for name in DATASETS],
        "limitations": [
            "Synthetic Kubric MOVi-C/E validation data only.",
            "Correlated residuals are diagnostic, not causal proof.",
            "Box dimensions and camera-space depth ranges are descriptive signals, not a geometry fix.",
            "No shared projection code, model, optimizer, or checkpoint is modified or created.",
            "No training or test-split access."
        ]
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
