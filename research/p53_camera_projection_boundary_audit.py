"""Compare raw and image-clipped camera projections against native 2D boxes."""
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


def box_from_projected(points: np.ndarray) -> np.ndarray:
    p = np.asarray(points, dtype=np.float64)
    return np.array([p[:, 0].min(), p[:, 1].min(),
                     p[:, 0].max(), p[:, 1].max()])


def compare_boxes(raw_box: np.ndarray, native_box: np.ndarray) -> dict[str, Any]:
    raw = np.asarray(raw_box, dtype=np.float64)
    native = np.asarray(native_box, dtype=np.float64)
    clipped = np.clip(raw, 0.0, 1.0)
    raw_error = np.abs(raw - native)
    clipped_error = np.abs(clipped - native)
    outside = bool(np.any((raw < 0.0) | (raw > 1.0)))
    native_border = bool(np.any(np.isclose(native, 0.0, atol=1e-7) |
                                np.isclose(native, 1.0, atol=1e-7)))
    return {
        "raw_box": raw.tolist(),
        "clipped_box": clipped.tolist(),
        "native_box": native.tolist(),
        "raw_mae": float(raw_error.mean()),
        "clipped_mae": float(clipped_error.mean()),
        "outside_image": outside,
        "native_touches_border": native_border,
    }


def project_box(corners, camera_position, quaternion, focal, sensor, height, width):
    rotation = quat_wxyz_to_matrix(quaternion)
    camera_points = (np.asarray(corners, dtype=np.float64) -
                     np.asarray(camera_position, dtype=np.float64)) @ rotation
    depth = -camera_points[:, 2]
    if not np.isfinite(camera_points).all() or np.any(depth <= EPS):
        return None
    sensor_height = sensor * height / width
    projected = np.stack([
        0.5 - (camera_points[:, 1] / depth) * (focal / sensor_height),
        0.5 + (camera_points[:, 0] / depth) * (focal / sensor),
    ], axis=-1)
    return box_from_projected(projected)


def audit_dataset(name: str, clips: int) -> dict[str, Any]:
    builder = tfds.builder(name, data_dir=DATA_DIR)
    if "validation" not in builder.info.splits:
        raise ValueError(f"{name}: validation split missing")
    ds = tfds.load(name, split="validation", data_dir=DATA_DIR,
                   download=False, shuffle_files=False)
    raw_errors, clipped_errors = [], []
    groups = {"inside": [], "outside": [], "outside_native_border": []}
    records = []
    for clip_index, sample in enumerate(tfds.as_numpy(ds.take(clips))):
        video = np.asarray(sample["video"])
        _, height, width = video.shape[:3]
        camera, instances = sample["camera"], sample["instances"]
        positions = np.asarray(camera["positions"], dtype=np.float64)
        quats = np.asarray(camera["quaternions"], dtype=np.float64)
        focal = float(np.asarray(camera["focal_length"]))
        sensor = float(np.asarray(camera["sensor_width"]))
        boxes3d = np.asarray(instances["bboxes_3d"], dtype=np.float64)
        native_boxes = list(instances["bboxes"])
        frame_lists = list(instances["bbox_frames"])
        for obj, (obj_boxes, obj_frames) in enumerate(zip(native_boxes, frame_lists)):
            for native, frame in zip(np.asarray(obj_boxes), np.asarray(obj_frames, dtype=int)):
                if frame < 0 or frame >= len(video):
                    raise ValueError("native bbox frame index out of range")
                raw_box = project_box(boxes3d[obj, frame], positions[frame],
                                      quats[frame], focal, sensor, height, width)
                if raw_box is None:
                    continue
                result = compare_boxes(raw_box, native)
                raw_errors.append(result["raw_mae"])
                clipped_errors.append(result["clipped_mae"])
                group = "outside" if result["outside_image"] else "inside"
                groups[group].append(result["clipped_mae"])
                if result["outside_image"] and result["native_touches_border"]:
                    groups["outside_native_border"].append(result["clipped_mae"])
                records.append({"clip_index": clip_index, "object_index": obj,
                                "frame_index": int(frame), **result})
    if not records:
        raise RuntimeError(f"{name}: no valid pairs")
    records.sort(key=lambda x: x["clipped_mae"], reverse=True)
    def stats(values):
        a = np.asarray(values, dtype=np.float64)
        return {"count": int(a.size), "mean_mae": float(a.mean()) if a.size else None,
                "p95_mae": float(np.percentile(a, 95)) if a.size else None}
    return {
        "dataset": name, "split": "validation", "clips_evaluated": clips,
        "pairs": len(records), "raw_overall": stats(raw_errors),
        "clipped_overall": stats(clipped_errors),
        "clipped_error_by_projection_status": {
            key: stats(value) for key, value in groups.items()
        },
        "worst_clipped_cases": records[:25],
        "training_performed": False, "test_split_accessed": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clips", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 2 <= args.clips <= 32:
        parser.error("--clips must be 2..32")
    report = {"phase": "5.3.16",
              "purpose": "separate raw projection error from image-boundary clipping effects",
              "datasets": [audit_dataset(name, args.clips) for name in DATASETS],
              "limitations": ["Synthetic Kubric validation data only.",
                              "Clipping is a diagnostic comparison, not a geometry correction.",
                              "No shared projection code or model is modified.",
                              "No training or test-split access."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
