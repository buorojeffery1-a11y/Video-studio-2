"""Per-frame width/height residual and clipping audit for MOVi validation clips."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow_datasets as tfds

from research.p53_multi_clip_box_residual_audit import as_rows, project_box, summarize

DATA_DIR = "gs://kubric-public/tfds"
DATASETS = ("movi_c/128x128", "movi_e/128x128")
CLIP_INDICES = tuple(range(8))


def dimension_metrics(raw_box: np.ndarray, native_box: np.ndarray) -> dict[str, float | int]:
    """Compare predicted and native normalized YXYX dimensions."""
    raw = np.asarray(raw_box, dtype=np.float64)
    native = np.asarray(native_box, dtype=np.float64)
    clipped = np.clip(raw, 0.0, 1.0)
    raw_h, raw_w = raw[2] - raw[0], raw[3] - raw[1]
    native_h, native_w = native[2] - native[0], native[3] - native[1]
    clipped_h, clipped_w = clipped[2] - clipped[0], clipped[3] - clipped[1]
    return {
        "raw_height_error": float(raw_h - native_h),
        "raw_width_error": float(raw_w - native_w),
        "raw_abs_height_error": float(abs(raw_h - native_h)),
        "raw_abs_width_error": float(abs(raw_w - native_w)),
        "clipped_height_error": float(clipped_h - native_h),
        "clipped_width_error": float(clipped_w - native_w),
        "clipped_abs_height_error": float(abs(clipped_h - native_h)),
        "clipped_abs_width_error": float(abs(clipped_w - native_w)),
        "native_height": float(native_h),
        "native_width": float(native_w),
        "raw_height": float(raw_h),
        "raw_width": float(raw_w),
        "clipped_height": float(clipped_h),
        "clipped_width": float(clipped_w),
        "clipped_boundary_count": int(sum([
            raw[0] < 0.0, raw[1] < 0.0, raw[2] > 1.0, raw[3] > 1.0
        ])),
        "raw_outside_image": int(bool(
            raw[0] < 0.0 or raw[1] < 0.0 or raw[2] > 1.0 or raw[3] > 1.0
        )),
    }


def summarize_metric(records: list[dict[str, Any]], key: str) -> dict[str, Any]:
    return summarize([float(record[key]) for record in records])


def audit_clip(sample: dict[str, Any], dataset: str, clip_index: int) -> dict[str, Any]:
    video = np.asarray(sample["video"])
    frames, height, width = video.shape[:3]
    camera = sample["camera"]
    instances = sample["instances"]
    positions = np.asarray(camera["positions"], dtype=np.float64)
    quaternions = np.asarray(camera["quaternions"], dtype=np.float64)
    focal = float(np.asarray(camera["focal_length"]))
    sensor = float(np.asarray(camera["sensor_width"]))
    boxes3d = np.asarray(instances["bboxes_3d"], dtype=np.float64)
    native_boxes = as_rows(instances["bboxes"])
    native_frames = as_rows(instances["bbox_frames"])
    if boxes3d.shape != (len(native_boxes), frames, 8, 3):
        raise ValueError(f"{dataset} clip {clip_index}: incompatible 3D/native box shapes")
    if len(native_frames) != len(native_boxes):
        raise ValueError("bbox_frames and bboxes track counts differ")

    records: list[dict[str, Any]] = []
    for track, (box_row, frame_row) in enumerate(zip(native_boxes, native_frames)):
        if box_row.ndim != 2 or box_row.shape[1] != 4 or frame_row.ndim != 1 or len(box_row) != len(frame_row):
            raise ValueError(f"Malformed native annotation row for track {track}")
        for native_box, frame_value in zip(box_row, frame_row):
            frame = int(frame_value)
            if frame < 0 or frame >= frames:
                raise ValueError("Native bbox frame is outside video")
            if (not np.isfinite(native_box).all() or np.any(native_box < 0) or
                    np.any(native_box > 1) or native_box[0] > native_box[2] or
                    native_box[1] > native_box[3]):
                raise ValueError("Native box is not ordered normalized YXYX")
            projected = project_box(
                boxes3d[track, frame], positions[frame], quaternions[frame],
                focal, sensor, height, width
            )
            if projected is None:
                raise RuntimeError(f"Identity projection invalid: {dataset} clip {clip_index}, track {track}, frame {frame}")
            raw, _ = projected
            metrics = dimension_metrics(raw, native_box)
            records.append({"track": track, "frame": frame, **metrics})

    tracks = []
    for track in sorted({record["track"] for record in records}):
        rows = [record for record in records if record["track"] == track]
        tracks.append({
            "track": track,
            "pairs": len(rows),
            **{key: summarize_metric(rows, key) for key in (
                "raw_abs_height_error", "raw_abs_width_error",
                "clipped_abs_height_error", "clipped_abs_width_error",
                "raw_height_error", "raw_width_error",
                "clipped_height_error", "clipped_width_error",
            )},
            "outside_image_fraction": float(np.mean([r["raw_outside_image"] for r in rows])),
            "mean_clipped_boundaries": float(np.mean([r["clipped_boundary_count"] for r in rows])),
        })
    return {
        "dataset": dataset,
        "clip_index": clip_index,
        "frame_count": int(frames),
        "matched_pairs": len(records),
        "metrics": {
            key: summarize_metric(records, key) for key in (
                "raw_abs_height_error", "raw_abs_width_error",
                "clipped_abs_height_error", "clipped_abs_width_error",
                "raw_height_error", "raw_width_error",
                "clipped_height_error", "clipped_width_error",
            )
        },
        "outside_image_fraction": float(np.mean([r["raw_outside_image"] for r in records])) if records else 0.0,
        "mean_clipped_boundaries": float(np.mean([r["clipped_boundary_count"] for r in records])) if records else 0.0,
        "tracks": tracks,
        "frames": records,
    }


def audit_dataset(name: str) -> dict[str, Any]:
    builder = tfds.builder(name, data_dir=DATA_DIR)
    if "validation" not in builder.info.splits:
        raise ValueError(f"{name} has no validation split")
    ds = builder.as_dataset(
        split="validation", shuffle_files=False,
        read_config=tfds.ReadConfig(shuffle_seed=0)
    )
    reports = []
    for index in CLIP_INDICES:
        selected = list(tfds.as_numpy(ds.skip(index).take(1)))
        if not selected:
            raise ValueError(f"{name}: missing validation clip {index}")
        reports.append(audit_clip(selected[0], name, index))
    all_records = [record for clip in reports for record in clip["frames"]]
    return {
        "dataset": name,
        "split": "validation",
        "clips_audited": len(reports),
        "matched_pairs": len(all_records),
        "metrics": {
            key: summarize_metric(all_records, key) for key in (
                "raw_abs_height_error", "raw_abs_width_error",
                "clipped_abs_height_error", "clipped_abs_width_error",
                "raw_height_error", "raw_width_error",
                "clipped_height_error", "clipped_width_error",
            )
        },
        "outside_image_fraction": float(np.mean([r["raw_outside_image"] for r in all_records])),
        "mean_clipped_boundaries": float(np.mean([r["clipped_boundary_count"] for r in all_records])),
        "per_clip": reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {
        "phase": "5.3.26",
        "purpose": "separate absolute width and height residuals before and after clipping",
        "datasets": [audit_dataset(name) for name in DATASETS],
        "training_performed": False,
        "model_loaded_or_created": False,
        "optimizer_created": False,
        "checkpoint_written": False,
        "test_split_accessed": False,
        "shared_projection_modified": False,
        "coordinate_contract": "candidate projector [y,x] -> YXYX; native boxes YXYX",
        "interpretation": "Synthetic validation diagnostics only; absolute dimension errors and clipping frequency do not by themselves prove a camera-intrinsic or geometry correction.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
