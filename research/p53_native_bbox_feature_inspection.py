"""Validation-only inspection of native MOVi-C/E per-object 2D boxes."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Any
import numpy as np
import tensorflow_datasets as tfds

DATASETS = ("movi_c/128x128", "movi_e/128x128")
DATA_DIR = "gs://kubric-public/tfds"


def describe_ragged_feature(value: Any, frame_count: int, name: str) -> dict[str, Any]:
    """Inspect per-object variable-length arrays in their native dimensionality."""
    try:
        objects = list(value)
    except TypeError as exc:
        raise ValueError(f"{name} is not iterable by object") from exc
    lengths: list[int] = []
    shapes: list[list[int]] = []
    finite = True
    sample_values: list[Any] = []
    for obj_index, item in enumerate(objects):
        arr = np.asarray(item)
        if name == "bboxes":
            if arr.ndim != 2 or arr.shape[1] != 4:
                raise ValueError(f"{name}[{obj_index}] has unexpected shape {arr.shape}")
            item_length = arr.shape[0]
        else:
            if arr.ndim != 1:
                raise ValueError(f"{name}[{obj_index}] has unexpected shape {arr.shape}")
            item_length = arr.shape[0]
        lengths.append(int(item_length))
        shapes.append(list(arr.shape))
        if name == "bboxes":
            finite = finite and bool(np.isfinite(arr).all())
            if arr.size and len(sample_values) < 3:
                sample_values.append(arr[:min(2, len(arr))].astype(float).tolist())
        else:
            if arr.size:
                finite = finite and bool(np.isfinite(arr).all())
                frames = arr.astype(np.int64)
                if np.any(frames < 0) or np.any(frames >= frame_count):
                    raise ValueError(f"{name}[{obj_index}] contains out-of-range frame indices")
                if len(sample_values) < 3:
                    sample_values.append(frames[:min(4, len(frames))].tolist())
    return {
        "object_count": len(objects),
        "per_object_lengths": lengths,
        "per_object_shapes": shapes,
        "all_values_finite": finite,
        "first_three_nonempty_objects_sample": sample_values,
    }


def audit_dataset(name: str) -> dict[str, Any]:
    builder = tfds.builder(name, data_dir=DATA_DIR)
    if "validation" not in builder.info.splits:
        raise ValueError(f"{name} has no validation split")
    ds = tfds.load(name, split="validation", data_dir=DATA_DIR,
                   download=False, shuffle_files=False)
    sample = next(iter(tfds.as_numpy(ds.take(1))))
    video = np.asarray(sample["video"])
    frame_count = int(video.shape[0])
    instances = sample["instances"]
    required = ("bboxes", "bbox_frames", "bboxes_3d")
    missing = [key for key in required if key not in instances]
    if missing:
        raise ValueError(f"{name}: missing native annotation fields {missing}")
    boxes = describe_ragged_feature(instances["bboxes"], frame_count, "bboxes")
    frames = describe_ragged_feature(instances["bbox_frames"], frame_count, "bbox_frames")
    if boxes["object_count"] != frames["object_count"]:
        raise ValueError(f"{name}: bboxes and bbox_frames object counts differ")
    if boxes["per_object_lengths"] != frames["per_object_lengths"]:
        raise ValueError(f"{name}: bboxes and bbox_frames lengths do not match per object")
    bboxes3d = np.asarray(instances["bboxes_3d"])
    if bboxes3d.ndim != 4 or bboxes3d.shape[1:] != (frame_count, 8, 3):
        raise ValueError(f"{name}: unexpected bboxes_3d shape {bboxes3d.shape}")
    if boxes["object_count"] != int(bboxes3d.shape[0]):
        raise ValueError(f"{name}: native 2D and 3D box object counts differ")
    return {
        "dataset": name, "split": "validation", "video_shape": list(video.shape),
        "native_bboxes": boxes, "native_bbox_frames": frames,
        "bboxes_3d_shape": list(bboxes3d.shape),
        "native_bbox_format_from_dataset_schema": "[ymin, xmin, ymax, xmax]",
        "frame_matching_rule": "For each object row i, bboxes[i][j] corresponds to bbox_frames[i][j]; do not index as a dense object-by-frame tensor.",
        "training_performed": False, "model_loaded_or_created": False,
        "optimizer_created": False, "checkpoint_written": False,
        "test_split_accessed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = [audit_dataset(name) for name in DATASETS]
    result = {
        "status": "PASS" if len(reports) == 2 else "FAIL",
        "datasets": reports, "datasets_audited": len(reports),
        "split": "validation", "training_performed": False,
        "model_loaded_or_created": False, "optimizer_created": False,
        "checkpoint_written": False, "test_split_accessed": False,
        "interpretation": "Schema/shape inspection only. This does not validate projection accuracy or establish real-world geometry accuracy.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
