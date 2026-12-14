"""Frame-level geometry forensics for the persistent MOVi-E clip 18 track-7 outlier.

Validation-only. Does not modify shared projection code or train a model.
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
)

DATASET = "movi_e/128x128"
DATA_DIR = "gs://kubric-public/tfds"


def quaternion_wxyz_matrix(quaternion: np.ndarray) -> np.ndarray:
    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all():
        raise ValueError("quaternion must contain four finite wxyz values")
    norm = float(np.linalg.norm(q))
    if norm < EPS:
        raise ValueError("quaternion norm is zero")
    w, x, y, z = q / norm
    return np.asarray([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ], dtype=np.float64)


def box_from_points(points: np.ndarray) -> np.ndarray:
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) == 0:
        raise ValueError("points must have shape [N, 2]")
    return np.asarray([p[:, 0].min(), p[:, 1].min(),
                       p[:, 0].max(), p[:, 1].max()])


def frame_geometry_record(
    corners_world: np.ndarray,
    native_box: np.ndarray | None,
    camera_position: np.ndarray,
    camera_quaternion: np.ndarray,
    focal_length: float,
    sensor_width: float,
    height: int,
    width: int,
) -> dict[str, Any]:
    corners = np.asarray(corners_world, dtype=np.float64)
    position = np.asarray(camera_position, dtype=np.float64)
    rotation = quaternion_wxyz_matrix(camera_quaternion)
    camera_points = (corners - position) @ rotation
    depths = -camera_points[:, 2]
    valid = np.isfinite(camera_points).all(axis=1) & (depths > EPS)

    projected, projector_valid = project_world_points_candidate(
        corners, position, camera_quaternion, focal_length,
        sensor_width, height, width,
    )
    all_valid = bool(np.all(valid) and np.all(projector_valid))
    raw_box = box_from_points(projected) if all_valid else None
    clipped_box = np.clip(raw_box, 0.0, 1.0) if raw_box is not None else None

    native = None if native_box is None else np.asarray(native_box, dtype=np.float64)
    raw_mae = None
    clipped_mae = None
    if native is not None and clipped_box is not None:
        raw_mae = float(np.mean(np.abs(raw_box - native)))
        clipped_mae = float(np.mean(np.abs(clipped_box - native)))

    return {
        "native_box_yxyx": native.tolist() if native is not None else None,
        "camera_depth_min": float(np.min(depths)),
        "camera_depth_max": float(np.max(depths)),
        "front_facing_corner_count": int(np.count_nonzero(valid)),
        "corner_count": int(len(corners)),
        "all_corners_in_front": all_valid,
        "camera_x_min": float(np.min(camera_points[:, 0])),
        "camera_x_max": float(np.max(camera_points[:, 0])),
        "camera_y_min": float(np.min(camera_points[:, 1])),
        "camera_y_max": float(np.max(camera_points[:, 1])),
        "projected_box_yxyx_raw": raw_box.tolist() if raw_box is not None else None,
        "projected_box_yxyx_clipped": clipped_box.tolist() if clipped_box is not None else None,
        "raw_box_mae": raw_mae,
        "clipped_box_mae": clipped_mae,
    }


def build_track_frames(sample: dict[str, Any], native_index: int,
                       geometry_index: int) -> list[dict[str, Any]]:
    video = np.asarray(sample["video"])
    height, width = int(video.shape[1]), int(video.shape[2])
    camera = sample["camera"]
    instances = sample["instances"]
    positions = np.asarray(camera["positions"], dtype=np.float64)
    quaternions = np.asarray(camera["quaternions"], dtype=np.float64)
    corners_3d = np.asarray(instances["bboxes_3d"], dtype=np.float64)
    focal = float(np.asarray(camera["focal_length"]))
    sensor = float(np.asarray(camera["sensor_width"]))

    native_boxes = instances["bboxes"].to_list() if hasattr(instances["bboxes"], "to_list") else list(instances["bboxes"])
    native_frames = instances["bbox_frames"].to_list() if hasattr(instances["bbox_frames"], "to_list") else list(instances["bbox_frames"])
    if native_index >= len(native_boxes) or geometry_index >= len(corners_3d):
        raise IndexError("requested track index is outside the clip")
    frame_map = {
        int(frame): np.asarray(box, dtype=np.float64)
        for box, frame in zip(native_boxes[native_index], native_frames[native_index])
    }

    records = []
    for frame in range(len(video)):
        native = frame_map.get(frame)
        records.append({
            "frame": frame,
            "native_annotation_present": native is not None,
            "identity_row": frame_geometry_record(
                corners_3d[native_index, frame], native, positions[frame],
                quaternions[frame], focal, sensor, height, width,
            ),
            "alternative_row_3": frame_geometry_record(
                corners_3d[geometry_index, frame], native, positions[frame],
                quaternions[frame], focal, sensor, height, width,
            ),
        })
    return records


def inspect_target_clip() -> dict[str, Any]:
    builder = tfds.builder(DATASET, data_dir=DATA_DIR)
    if "validation" not in builder.info.splits:
        raise ValueError("MOVi-E validation split is unavailable")
    ds = builder.as_dataset(
        split="validation", shuffle_files=False,
        read_config=tfds.ReadConfig(shuffle_seed=0),
    )
    selected = list(tfds.as_numpy(ds.skip(18).take(1)))
    if not selected:
        raise ValueError("validation clip index 18 was not found")
    sample = selected[0]
    native_bboxes = sample["instances"]["bboxes"]
    native_count = int(native_bboxes.nrows()) if hasattr(native_bboxes, "nrows") else len(native_bboxes)
    geometry_count = int(np.asarray(sample["instances"]["bboxes_3d"]).shape[0])
    if native_count <= 7 or geometry_count <= 7:
        raise ValueError("clip 18 does not contain native and 3D track index 7")

    frames = build_track_frames(sample, native_index=7, geometry_index=3)
    valid_identity = [
        x["identity_row"]["clipped_box_mae"] for x in frames
        if x["native_annotation_present"] and x["identity_row"]["clipped_box_mae"] is not None
    ]
    valid_alt = [
        x["alternative_row_3"]["clipped_box_mae"] for x in frames
        if x["native_annotation_present"] and x["alternative_row_3"]["clipped_box_mae"] is not None
    ]
    return {
        "phase": "5.3.19",
        "dataset": DATASET,
        "split": "validation",
        "clip_index": 18,
        "native_track_index": 7,
        "identity_geometry_index": 7,
        "comparison_geometry_index": 3,
        "native_track_count": native_count,
        "geometry_track_count": geometry_count,
        "frame_count": len(frames),
        "annotated_frame_count": sum(x["native_annotation_present"] for x in frames),
        "identity_track_mean_clipped_mae": float(np.mean(valid_identity)) if valid_identity else None,
        "comparison_row_3_mean_clipped_mae": float(np.mean(valid_alt)) if valid_alt else None,
        "frames": frames,
        "interpretation_limits": [
            "This is a diagnostic of one synthetic Kubric validation clip, not real-world accuracy.",
            "A competing row with lower error is not proof of object-index misalignment.",
            "Frames without a native annotation have no box error and are retained for depth/projection diagnostics.",
            "No training, test-split access, model creation, or shared projection-code modification occurs.",
        ],
        "training_performed": False,
        "test_split_accessed": False,
        "shared_projection_modified": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = inspect_target_clip()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "phase": report["phase"],
        "dataset": report["dataset"],
        "clip_index": report["clip_index"],
        "annotated_frame_count": report["annotated_frame_count"],
        "identity_track_mean_clipped_mae": report["identity_track_mean_clipped_mae"],
        "comparison_row_3_mean_clipped_mae": report["comparison_row_3_mean_clipped_mae"],
        "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
