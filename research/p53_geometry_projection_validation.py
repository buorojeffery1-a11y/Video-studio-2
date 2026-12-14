"""Validation-only 3D-to-2D projection checks for MOVi-C/E annotations.

Camera quaternion order and transform follow Kubric's documented
pyquaternion Quaternion(camera_quaternions) and camera-to-world convention.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
from typing import Any
import numpy as np
import tensorflow_datasets as tfds

DATASETS = ("movi_c/128x128", "movi_e/128x128")
DATA_DIR = "gs://kubric-public/tfds"
EPS = 1e-6

def quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all():
        raise ValueError("camera quaternion must be four finite wxyz values")
    norm = np.linalg.norm(q)
    if norm < EPS:
        raise ValueError("camera quaternion has zero norm")
    w, x, y, z = q / norm
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]
    ], dtype=np.float64)

def project_world_points(points: np.ndarray, camera_position: np.ndarray,
                         camera_quaternion_wxyz: np.ndarray, focal_length: float,
                         sensor_width: float, image_height: int,
                         image_width: int) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(points, dtype=np.float64)
    if points.shape[-1] != 3:
        raise ValueError("world points must end in xyz")
    if image_height <= 0 or image_width <= 0 or focal_length <= 0 or sensor_width <= 0:
        raise ValueError("image dimensions and camera intrinsics must be positive")
    rotation_camera_to_world = quat_wxyz_to_matrix(camera_quaternion_wxyz)
    camera_points = (points - np.asarray(camera_position, dtype=np.float64)) @ rotation_camera_to_world
    depth = -camera_points[..., 2]
    valid = np.isfinite(camera_points).all(axis=-1) & (depth > EPS)
    sensor_height = sensor_width * image_height / image_width
    safe_depth = np.where(valid, depth, np.nan)
    x = 0.5 - (camera_points[..., 0] / safe_depth) * (focal_length / sensor_width)
    y = 0.5 - (camera_points[..., 1] / safe_depth) * (focal_length / sensor_height)
    return np.stack([y, x], axis=-1), valid

def _per_object(value: Any, index: int) -> np.ndarray:
    arr = np.asarray(value, dtype=object)
    return np.asarray(arr[index])

def _stats(errors: list[float]) -> dict[str, Any]:
    if not errors:
        return {"count": 0, "mae": None, "p95": None, "max": None}
    values = np.asarray(errors, dtype=np.float64)
    return {"count": int(values.size), "mae": float(values.mean()),
            "p95": float(np.percentile(values, 95)), "max": float(values.max())}

def audit_dataset(name: str) -> dict[str, Any]:
    builder = tfds.builder(name, data_dir=DATA_DIR)
    if "validation" not in builder.info.splits:
        raise ValueError(f"{name}: validation split missing")
    ds = tfds.load(name, split="validation", data_dir=DATA_DIR,
                   download=False, shuffle_files=False)
    sample = next(iter(tfds.as_numpy(ds.take(1))))
    video = np.asarray(sample["video"])
    t_count, height, width = video.shape[:3]
    cam, inst = sample["camera"], sample["instances"]
    positions = np.asarray(cam["positions"], dtype=np.float64)
    rotations = np.asarray(cam["quaternions"], dtype=np.float64)
    if positions.shape != (t_count, 3) or rotations.shape != (t_count, 4):
        raise ValueError(f"{name}: camera pose shapes do not align with {t_count} frames")
    focal = float(np.asarray(cam["focal_length"]))
    sensor = float(np.asarray(cam["sensor_width"]))
    boxes3d = np.asarray(inst["bboxes_3d"], dtype=np.float64)
    if boxes3d.ndim != 4 or boxes3d.shape[1:] != (t_count, 8, 3):
        raise ValueError(f"{name}: unexpected bboxes_3d shape {boxes3d.shape}")
    bbox_rows = inst["bboxes"]
    bbox_frames = inst["bbox_frames"]
    object_count = boxes3d.shape[0]
    bbox_errors, center_errors = [], []
    projected_objects = 0
    rejected_behind = 0
    compared_frames = 0
    for obj in range(object_count):
        obj_boxes = _per_object(bbox_rows, obj)
        obj_frames = _per_object(bbox_frames, obj).astype(np.int64).reshape(-1)
        if obj_boxes.size == 0:
            continue
        obj_boxes = np.asarray(obj_boxes, dtype=np.float64).reshape(-1, 4)
        if len(obj_boxes) != len(obj_frames):
            raise ValueError(f"{name}: object {obj} bbox/bbox_frames length mismatch")
        for row, frame in zip(obj_boxes, obj_frames):
            if frame < 0 or frame >= t_count:
                raise ValueError(f"{name}: bbox frame {frame} outside video")
            projected, valid = project_world_points(
                boxes3d[obj, frame], positions[frame], rotations[frame],
                focal, sensor, height, width)
            if not bool(np.all(valid)):
                rejected_behind += 1
                continue
            pred = np.array([projected[:,0].min(), projected[:,1].min(),
                             projected[:,0].max(), projected[:,1].max()])
            pred = np.clip(pred, 0.0, 1.0)
            truth = np.asarray(row, dtype=np.float64)
            if truth.shape != (4,) or not np.isfinite(truth).all():
                continue
            bbox_errors.extend(np.abs(pred - truth).tolist())
            compared_frames += 1
            projected_objects += 1
        # Independent center-of-mass projection check, compared with image_positions.
    image_positions = np.asarray(inst["image_positions"], dtype=np.float64)
    object_positions = np.asarray(inst["positions"], dtype=np.float64)
    if image_positions.shape != (object_count, t_count, 2):
        raise ValueError(f"{name}: unexpected image_positions shape {image_positions.shape}")
    if object_positions.shape != (object_count, t_count, 3):
        raise ValueError(f"{name}: unexpected object positions shape {object_positions.shape}")
    for obj in range(object_count):
        visible = np.asarray(inst["visibility"][obj]).reshape(-1) > 0
        for frame in np.flatnonzero(visible):
            projected, valid = project_world_points(
                object_positions[obj, frame], positions[frame], rotations[frame],
                focal, sensor, height, width)
            if bool(valid):
                center_errors.extend(np.abs(projected - image_positions[obj, frame]).tolist())
    if compared_frames == 0:
        raise RuntimeError(f"{name}: no valid 3D box projection comparisons")
    return {
        "dataset": name, "split": "validation", "video_shape": list(video.shape),
        "object_count": object_count, "camera_pose_frames": t_count,
        "bbox_projection": {"coordinate_order": "[ymin,xmin,ymax,xmax]",
                            "compared_object_frames": compared_frames,
                            "absolute_coordinate_error_normalized_image_units": _stats(bbox_errors)},
        "center_projection": {"compared_coordinate_values": len(center_errors),
                              "absolute_coordinate_error_normalized_image_units": _stats(center_errors)},
        "rejected_bbox_frames_with_corner_behind_camera": rejected_behind,
        "training_performed": False, "model_loaded_or_created": False,
        "optimizer_created": False, "checkpoint_written": False,
        "test_split_accessed": False
    }

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = [audit_dataset(name) for name in DATASETS]
    result = {"status": "PASS" if len(reports) == 2 else "FAIL",
              "datasets": reports, "datasets_audited": len(reports),
              "split": "validation", "training_performed": False,
              "model_loaded_or_created": False, "optimizer_created": False,
              "checkpoint_written": False, "test_split_accessed": False,
              "interpretation": "Projection consistency diagnostic, not model accuracy or real-world geometry validation."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if result["status"] != "PASS":
        raise SystemExit(1)

if __name__ == "__main__":
    main()
