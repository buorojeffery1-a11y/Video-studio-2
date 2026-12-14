"""Validation-only 3D-to-2D projection checks for MOVi-C/E annotations."""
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

def segmentation_bbox(mask: np.ndarray) -> np.ndarray | None:
    mask = np.asarray(mask, dtype=bool)
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    h, w = mask.shape
    return np.array([ys.min()/h, xs.min()/w,
                     (ys.max()+1)/h, (xs.max()+1)/w], dtype=np.float64)

def _stats(errors: list[float]) -> dict[str, Any]:
    if not errors:
        return {"count": 0, "mae": None, "p95": None, "max": None}
    values = np.asarray(errors, dtype=np.float64)
    return {"count": int(values.size), "mae": float(values.mean()),
            "p95": float(np.percentile(values, 95)), "max": float(values.max())}

def audit_dataset(name: str) -> dict[str, Any]:
    builder = tfds.builder(name, data_dir=DATA_DIR)
    if "validation" not in builder.info.splits:
        raise ValueError(f"{name} has no validation split")
    ds = tfds.load(name, split="validation", data_dir=DATA_DIR,
                   download=False, shuffle_files=False)
    sample = next(iter(tfds.as_numpy(ds.take(1))))
    video = np.asarray(sample["video"])
    t_count, height, width = video.shape[:3]
    cam, inst = sample["camera"], sample["instances"]
    seg_key = "segmentations" if "segmentations" in sample else "segmentation"
    if seg_key not in sample:
        raise ValueError(f"{name}: no segmentation feature for independent 2D bounds")
    segmentations = np.asarray(sample[seg_key])
    if segmentations.ndim == 4 and segmentations.shape[-1] == 1:
        segmentations = segmentations[..., 0]
    if segmentations.shape != (t_count, height, width):
        raise ValueError(f"{name}: unexpected segmentation shape {segmentations.shape}")
    positions = np.asarray(cam["positions"], dtype=np.float64)
    rotations = np.asarray(cam["quaternions"], dtype=np.float64)
    if positions.shape != (t_count, 3) or rotations.shape != (t_count, 4):
        raise ValueError(f"{name}: camera pose shapes do not align with video")
    focal, sensor = float(np.asarray(cam["focal_length"])), float(np.asarray(cam["sensor_width"]))
    boxes3d = np.asarray(inst["bboxes_3d"], dtype=np.float64)
    object_positions = np.asarray(inst["positions"], dtype=np.float64)
    image_positions = np.asarray(inst["image_positions"], dtype=np.float64)
    visibility = np.asarray(inst["visibility"])
    if boxes3d.ndim != 4 or boxes3d.shape[1:] != (t_count, 8, 3):
        raise ValueError(f"{name}: unexpected bboxes_3d shape {boxes3d.shape}")
    object_count = boxes3d.shape[0]
    if object_positions.shape != (object_count,t_count,3) or image_positions.shape != (object_count,t_count,2):
        raise ValueError(f"{name}: object position annotations do not align")
    if visibility.shape != (object_count,t_count):
        raise ValueError(f"{name}: visibility shape does not align")
    bbox_errors, center_errors = [], []
    compared_boxes = compared_centers = rejected_behind = 0
    observed_ids = np.unique(segmentations)
    if observed_ids.size and (observed_ids.min() < 0 or observed_ids.max() > object_count):
        raise ValueError(f"{name}: segmentation IDs exceed background=0/object IDs=1..N contract")
    for obj in range(object_count):
        for frame in range(t_count):
            if visibility[obj, frame] > 0:
                projected_center, center_valid = project_world_points(
                    object_positions[obj,frame], positions[frame], rotations[frame],
                    focal, sensor, height, width)
                if bool(center_valid):
                    center_errors.extend(np.abs(projected_center-image_positions[obj,frame]).tolist())
                    compared_centers += 1
            mask_box = segmentation_bbox(segmentations[frame] == (obj+1))
            if mask_box is None:
                continue
            projected, valid = project_world_points(
                boxes3d[obj,frame], positions[frame], rotations[frame],
                focal, sensor, height, width)
            if not bool(np.all(valid)):
                rejected_behind += 1
                continue
            pred = np.array([projected[:,0].min(), projected[:,1].min(),
                             projected[:,0].max(), projected[:,1].max()])
            pred = np.clip(pred, 0.0, 1.0)
            bbox_errors.extend(np.abs(pred-mask_box).tolist())
            compared_boxes += 1
    if compared_boxes == 0 or compared_centers == 0:
        raise RuntimeError(f"{name}: no valid geometry comparisons")
    return {
        "dataset": name, "split": "validation", "video_shape": list(video.shape),
        "object_count": object_count, "segmentation_ids": observed_ids.astype(int).tolist(),
        "bbox_projection_vs_segmentation": {
            "compared_visible_object_frames": compared_boxes,
            "absolute_coordinate_error_normalized_image_units": _stats(bbox_errors)},
        "center_projection_vs_image_positions": {
            "compared_visible_object_frames": compared_centers,
            "absolute_coordinate_error_normalized_image_units": _stats(center_errors)},
        "rejected_bbox_frames_with_corner_behind_camera": rejected_behind,
        "segmentation_bbox_note": "2D bounds are independently measured from per-frame instance segmentation masks; the variable-length BBoxFeature is not indexed directly.",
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
              "interpretation": "Projection consistency diagnostic against synthetic instance masks and image-position annotations; not real-world geometry validation."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if result["status"] != "PASS":
        raise SystemExit(1)

if __name__ == "__main__":
    main()
