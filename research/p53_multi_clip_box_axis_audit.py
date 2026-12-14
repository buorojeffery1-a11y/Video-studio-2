"""Corrected multi-clip native-box audit using the validated [y, x] projector.

Validation split only. Compares candidate-projected 3D AABBs (YXYX) with
native variable-length BBoxFeature annotations, using bbox_frames explicitly.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow_datasets as tfds

from research.p53_camera_projection_candidate import project_world_points_candidate

DATA_DIR = "gs://kubric-public/tfds"
DATASETS = ("movi_c/128x128", "movi_e/128x128")
CLIP_INDICES = tuple(range(8))


def projected_box_yxyx(corners: np.ndarray, camera_position: np.ndarray,
                        camera_quaternion: np.ndarray, focal: float, sensor: float,
                        height: int, width: int) -> np.ndarray | None:
    points, valid = project_world_points_candidate(
        corners, camera_position, camera_quaternion, focal, sensor, height, width
    )
    if not bool(np.all(valid)):
        return None
    # Candidate returns [y, x]; native Kubric boxes are [ymin, xmin, ymax, xmax].
    return np.asarray([
        points[:, 0].min(), points[:, 1].min(),
        points[:, 0].max(), points[:, 1].max(),
    ], dtype=np.float64)


def stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "mean": None, "median": None, "p95": None}
    a = np.asarray(values, dtype=np.float64)
    return {"count": int(a.size), "mean": float(a.mean()),
            "median": float(np.median(a)), "p95": float(np.percentile(a, 95))}


def as_rows(value: Any) -> list[np.ndarray]:
    if hasattr(value, "to_list"):
        value = value.to_list()
    return [np.asarray(row) for row in value]


def audit_clip(sample: dict[str, Any], dataset: str, clip_index: int) -> dict[str, Any]:
    video = np.asarray(sample["video"])
    frames, height, width = video.shape[:3]
    camera, instances = sample["camera"], sample["instances"]
    cam_pos = np.asarray(camera["positions"], dtype=np.float64)
    cam_quat = np.asarray(camera["quaternions"], dtype=np.float64)
    focal = float(np.asarray(camera["focal_length"]))
    sensor = float(np.asarray(camera["sensor_width"]))
    boxes3d = np.asarray(instances["bboxes_3d"], dtype=np.float64)
    native_boxes = as_rows(instances["bboxes"])
    native_frames = as_rows(instances["bbox_frames"])
    if boxes3d.shape != (len(native_boxes), frames, 8, 3):
        raise ValueError(f"{dataset} clip {clip_index}: incompatible 3D/native track shapes")
    if len(native_frames) != len(native_boxes):
        raise ValueError("bbox_frames row count mismatch")

    same_errors: list[float] = []
    same_clip_frame_means: list[float] = []
    all_row_win_counts = np.zeros(boxes3d.shape[0], dtype=np.int64)
    valid_pairs = rejected_pairs = 0
    object_records = []

    for obj, (box_row, frame_row) in enumerate(zip(native_boxes, native_frames)):
        b = np.asarray(box_row, dtype=np.float64)
        f = np.asarray(frame_row, dtype=np.int64)
        if b.ndim != 2 or b.shape[1] != 4 or f.ndim != 1 or len(b) != len(f):
            raise ValueError(f"Malformed native box/frame row {obj}")
        object_pair_count = 0
        for native, frame in zip(b, f):
            frame = int(frame)
            if frame < 0 or frame >= frames or not np.isfinite(native).all():
                raise ValueError("Invalid native frame or box")
            if np.any(native < 0) or np.any(native > 1) or native[0] > native[2] or native[1] > native[3]:
                raise ValueError("Native YXYX box is not normalized/ordered")
            row_errors = []
            for geometry_row in range(boxes3d.shape[0]):
                pred = projected_box_yxyx(
                    boxes3d[geometry_row, frame], cam_pos[frame], cam_quat[frame],
                    focal, sensor, height, width
                )
                if pred is None:
                    row_errors.append(None)
                    continue
                clipped = np.clip(pred, 0.0, 1.0)
                row_errors.append(float(np.mean(np.abs(clipped - native))))
            identity_error = row_errors[obj]
            if identity_error is None:
                rejected_pairs += 1
                continue
            valid_pairs += 1
            object_pair_count += 1
            same_errors.append(identity_error)
            same_clip_frame_means.append(identity_error)
            finite = [(err, idx) for idx, err in enumerate(row_errors) if err is not None]
            if finite:
                all_row_win_counts[min(finite)[1]] += 1
        object_records.append({"native_track": obj, "annotated_pairs": int(len(f)),
                               "identity_row_valid_pairs": object_pair_count})

    if valid_pairs == 0:
        raise RuntimeError(f"{dataset} clip {clip_index}: no valid same-index box pairs")
    return {
        "clip_index": clip_index, "frame_count": int(frames),
        "track_count": int(boxes3d.shape[0]), "matched_identity_pairs": valid_pairs,
        "rejected_identity_pairs": rejected_pairs,
        "identity_row_clipped_box_mae": stats(same_errors),
        "best_geometry_row_win_counts": all_row_win_counts.astype(int).tolist(),
        "objects": object_records,
    }


def audit_dataset(name: str) -> dict[str, Any]:
    builder = tfds.builder(name, data_dir=DATA_DIR)
    if "validation" not in builder.info.splits:
        raise ValueError(f"{name} has no validation split")
    ds = builder.as_dataset(split="validation", shuffle_files=False,
                             read_config=tfds.ReadConfig(shuffle_seed=0))
    results = []
    for index in CLIP_INDICES:
        selected = list(tfds.as_numpy(ds.skip(index).take(1)))
        if not selected:
            raise ValueError(f"{name}: validation clip {index} missing")
        results.append(audit_clip(selected[0], name, index))
    errors = [x["identity_row_clipped_box_mae"] for x in results]
    pairs = sum(x["count"] for x in errors)
    weighted = sum(x["mean"] * x["count"] for x in errors) / pairs
    wins = [0] * max(x["track_count"] for x in results)
    for clip in results:
        for i, count in enumerate(clip["best_geometry_row_win_counts"]):
            wins[i] += count
    return {
        "dataset": name, "split": "validation", "clips_audited": len(results),
        "identity_row_pairs": pairs, "identity_row_pair_weighted_mean_mae": weighted,
        "identity_row_clip_weighted_mean_mae": float(np.mean([x["mean"] for x in errors])),
        "best_geometry_row_win_counts_aggregate": wins,
        "per_clip": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = [audit_dataset(name) for name in DATASETS]
    result = {
        "phase": "5.3.24", "purpose": "corrected native 2D box versus projected 3D AABB audit",
        "datasets": reports, "training_performed": False, "model_loaded_or_created": False,
        "optimizer_created": False, "checkpoint_written": False, "test_split_accessed": False,
        "shared_projection_modified": False,
        "coordinate_contract": "candidate projector [y,x] -> YXYX; native BBoxFeature YXYX",
        "interpretation": "Workflow success means the audit executed. Box error is diagnostic on synthetic validation data, not real-world accuracy proof."
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
