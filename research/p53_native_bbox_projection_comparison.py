"""Compare MOVi-C/E projected 3D boxes with native variable-length 2D boxes."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from typing import Any
import numpy as np
import tensorflow_datasets as tfds
from research.p53_geometry_projection_validation import project_world_points, _stats

DATASETS = ("movi_c/128x128", "movi_e/128x128")
DATA_DIR = "gs://kubric-public/tfds"

def projected_bounds(corners: np.ndarray, camera_position: np.ndarray,
                     camera_quaternion: np.ndarray, focal: float, sensor: float,
                     height: int, width: int) -> np.ndarray | None:
    points, valid = project_world_points(corners, camera_position, camera_quaternion,
                                         focal, sensor, height, width)
    if not bool(np.all(valid)):
        return None
    return np.clip([points[:,0].min(), points[:,1].min(),
                    points[:,0].max(), points[:,1].max()], 0.0, 1.0)

def audit_dataset(name: str) -> dict[str, Any]:
    builder = tfds.builder(name, data_dir=DATA_DIR)
    if "validation" not in builder.info.splits:
        raise ValueError(f"{name} has no validation split")
    ds = tfds.load(name, split="validation", data_dir=DATA_DIR,
                   download=False, shuffle_files=False)
    sample = next(iter(tfds.as_numpy(ds.take(1))))
    video = np.asarray(sample["video"])
    frames, height, width = video.shape[:3]
    cam, inst = sample["camera"], sample["instances"]
    camera_positions = np.asarray(cam["positions"], dtype=np.float64)
    camera_rotations = np.asarray(cam["quaternions"], dtype=np.float64)
    focal, sensor = float(np.asarray(cam["focal_length"])), float(np.asarray(cam["sensor_width"]))
    boxes3d = np.asarray(inst["bboxes_3d"], dtype=np.float64)
    native_boxes = list(inst["bboxes"])
    native_frames = list(inst["bbox_frames"])
    image_positions = np.asarray(inst["image_positions"], dtype=np.float64)
    visibility = np.asarray(inst["visibility"])
    object_count = boxes3d.shape[0]
    if len(native_boxes) != object_count or len(native_frames) != object_count:
        raise ValueError(f"{name}: native box rows do not match 3D object count")
    if boxes3d.shape[1:] != (frames, 8, 3):
        raise ValueError(f"{name}: unexpected 3D box shape {boxes3d.shape}")
    native_errors, direct_center_errors, reversed_center_errors = [], [], []
    matched = rejected = 0
    per_object = []
    for obj in range(object_count):
        b = np.asarray(native_boxes[obj], dtype=np.float64)
        f = np.asarray(native_frames[obj], dtype=np.int64)
        if b.ndim != 2 or b.shape[1] != 4 or f.ndim != 1 or len(b) != len(f):
            raise ValueError(f"{name}: malformed native box/frame arrays for object {obj}")
        if not np.isfinite(b).all() or np.any(f < 0) or np.any(f >= frames):
            raise ValueError(f"{name}: invalid native annotation values for object {obj}")
        object_count_matched = 0
        for j, frame in enumerate(f.tolist()):
            native = b[j]
            if np.any(native < 0) or np.any(native > 1):
                raise ValueError(f"{name}: native normalized box outside [0,1]")
            pred = projected_bounds(boxes3d[obj, frame], camera_positions[frame],
                                    camera_rotations[frame], focal, sensor, height, width)
            if pred is None:
                rejected += 1
                continue
            native_errors.extend(np.abs(pred - native).tolist())
            matched += 1
            object_count_matched += 1
        per_object.append({"object_index": obj, "native_box_count": int(len(f)),
                           "matched_projected_boxes": object_count_matched})
        for frame in range(frames):
            if visibility[obj, frame] <= 0:
                continue
            center, valid = project_world_points(
                np.asarray(inst["positions"][obj, frame], dtype=np.float64),
                camera_positions[frame], camera_rotations[frame], focal, sensor, height, width)
            if bool(valid):
                target = image_positions[obj, frame]
                direct_center_errors.extend(np.abs(center - target).tolist())
                reversed_center_errors.extend(np.abs(center - target[::-1]).tolist())
    if matched == 0:
        raise RuntimeError(f"{name}: no native 2D/3D box matches")
    return {
        "dataset": name, "split": "validation", "video_shape": list(video.shape),
        "object_count": object_count, "native_box_frame_pairs": int(sum(len(np.asarray(x)) for x in native_frames)),
        "matched_native_box_frames": matched, "rejected_behind_camera": rejected,
        "projected_3d_box_vs_native_2d_box": _stats(native_errors),
        "image_positions_axis_order_diagnostic": {
            "direct_yx_error": _stats(direct_center_errors),
            "reversed_xy_error": _stats(reversed_center_errors),
            "lower_error_candidate": ("direct_yx" if np.mean(direct_center_errors) <= np.mean(reversed_center_errors) else "reversed_xy")
                if direct_center_errors and reversed_center_errors else None,
            "note": "Diagnostic only; does not alter projection convention."
        },
        "per_object_matches": per_object,
        "training_performed": False, "model_loaded_or_created": False,
        "optimizer_created": False, "checkpoint_written": False, "test_split_accessed": False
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
              "interpretation": "Native annotation comparison diagnostic only. A workflow PASS means the audit executed, not that projection accuracy passed. Compare error metrics before drawing geometry conclusions."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if result["status"] != "PASS":
        raise SystemExit(1)

if __name__ == "__main__":
    main()
