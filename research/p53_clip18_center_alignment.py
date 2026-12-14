"""Center-alignment diagnostics for MOVi-E validation clip 18.

Validation-only. Compares projected 3D centers and boxes with native 2D
annotations and image_positions when its shape is frame-aligned.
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
from research.p53_clip18_geometry_forensics import (
    DATASET,
    DATA_DIR,
    quaternion_wxyz_matrix,
)


def center_xy(box_yxyx: np.ndarray) -> np.ndarray:
    b = np.asarray(box_yxyx, dtype=np.float64)
    if b.shape != (4,):
        raise ValueError("box must have four yxyx coordinates")
    return np.asarray([(b[1] + b[3]) / 2.0, (b[0] + b[2]) / 2.0])


def finite_l2(a: np.ndarray, b: np.ndarray) -> float | None:
    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if x.shape != (2,) or y.shape != (2,) or not np.isfinite(x).all() or not np.isfinite(y).all():
        return None
    return float(np.linalg.norm(x - y))


def inspect() -> dict[str, Any]:
    builder = tfds.builder(DATASET, data_dir=DATA_DIR)
    ds = builder.as_dataset(
        split="validation", shuffle_files=False,
        read_config=tfds.ReadConfig(shuffle_seed=0),
    )
    selected = list(tfds.as_numpy(ds.skip(18).take(1)))
    if not selected:
        raise ValueError("validation clip 18 not found")
    sample = selected[0]
    video = np.asarray(sample["video"])
    camera, instances = sample["camera"], sample["instances"]
    positions = np.asarray(camera["positions"], dtype=np.float64)
    quaternions = np.asarray(camera["quaternions"], dtype=np.float64)
    corners = np.asarray(instances["bboxes_3d"], dtype=np.float64)
    focal = float(np.asarray(camera["focal_length"]))
    sensor = float(np.asarray(camera["sensor_width"]))
    native_boxes = instances["bboxes"].to_list()
    native_frames = instances["bbox_frames"].to_list()
    image_positions = np.asarray(instances.get("image_positions", []), dtype=np.float64)
    h, w = int(video.shape[1]), int(video.shape[2])
    frame_count, row_count = int(video.shape[0]), int(corners.shape[0])
    records = []
    for frame in range(frame_count):
        for row in range(row_count):
            native = None
            if row < len(native_boxes):
                matches = [np.asarray(b, dtype=np.float64)
                           for b, f in zip(native_boxes[row], native_frames[row])
                           if int(f) == frame]
                if matches:
                    native = matches[0]
            world = corners[row, frame]
            rotation = quaternion_wxyz_matrix(quaternions[frame])
            cam = (world - positions[frame]) @ rotation
            projected, valid = project_world_points_candidate(
                world, positions[frame], quaternions[frame],
                focal, sensor, h, w,
            )
            projected_center = np.mean(projected, axis=0) if np.all(valid) else None
            projected_box = None
            if np.all(valid):
                projected_box = np.asarray([
                    np.min(projected[:, 1]), np.min(projected[:, 0]),
                    np.max(projected[:, 1]), np.max(projected[:, 0]),
                ])
            native_center = center_xy(native) if native is not None else None
            image_center = None
            if image_positions.ndim == 3 and row < image_positions.shape[0] and frame < image_positions.shape[1]:
                image_center = image_positions[row, frame]
            elif image_positions.ndim == 2 and row < image_positions.shape[0]:
                image_center = image_positions[row]
            records.append({
                "frame": frame, "geometry_row": row,
                "native_annotation_present": native is not None,
                "all_corners_in_front": bool(np.all(-cam[:, 2] > EPS)),
                "native_box_center_xy": native_center.tolist() if native_center is not None else None,
                "projected_corner_mean_xy": projected_center.tolist() if projected_center is not None else None,
                "projected_aabb_center_xy": center_xy(projected_box).tolist() if projected_box is not None else None,
                "image_position_xy": image_center.tolist() if image_center is not None and image_center.shape == (2,) else None,
                "corner_mean_to_native_center_l2": finite_l2(projected_center, native_center) if projected_center is not None and native_center is not None else None,
                "aabb_center_to_native_center_l2": finite_l2(center_xy(projected_box), native_center) if projected_box is not None and native_center is not None else None,
                "corner_mean_to_image_position_l2": finite_l2(projected_center, image_center) if projected_center is not None and image_center is not None else None,
            })
    summary = []
    for row in range(row_count):
        subset = [x for x in records if x["geometry_row"] == row and x["native_annotation_present"]]
        item = {"geometry_row": row}
        for key in ("corner_mean_to_native_center_l2", "aabb_center_to_native_center_l2",
                    "corner_mean_to_image_position_l2"):
            vals = [x[key] for x in subset if x[key] is not None]
            item[key + "_mean"] = float(np.mean(vals)) if vals else None
            item[key + "_count"] = len(vals)
        summary.append(item)
    summary.sort(key=lambda x: (float("inf") if x["corner_mean_to_native_center_l2_mean"] is None else x["corner_mean_to_native_center_l2_mean"], x["geometry_row"]))
    return {
        "phase": "5.3.21", "dataset": DATASET, "split": "validation",
        "clip_index": 18, "frame_count": frame_count,
        "geometry_row_count": row_count,
        "image_positions_shape": list(image_positions.shape),
        "image_positions_alignment_note": (
            "Compared per-frame only when rank-3 [object, frame, xy]; rank-2 values are treated as per-object reference centers."
        ),
        "summary_ranked_by_projected_corner_center": summary,
        "records": records,
        "training_performed": False, "test_split_accessed": False,
        "shared_projection_modified": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = inspect()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"image_positions_shape": report["image_positions_shape"],
                      "summary": report["summary_ranked_by_projected_corner_center"]}, indent=2))


if __name__ == "__main__":
    main()
