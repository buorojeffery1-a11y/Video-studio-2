"""Boundary-exposure stratification of raw and clipped projected boxes.

Validation-only diagnostic. Reuses the unchanged Phase 5.3.25 projection helper.
For each native object/frame pair, compares the raw projected box and its
image-clipped version against the native visible 2D box.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow_datasets as tfds

from research.p53_multi_clip_box_residual_audit import (
    DATA_DIR, DATASETS, CLIP_INDICES, as_rows, project_box, box_metrics,
)

SEVERITY_ORDER = ("fully_inside", "minor", "moderate", "severe")


def boundary_exposure(raw_box: list[float] | np.ndarray) -> dict[str, Any]:
    box = np.asarray(raw_box, dtype=np.float64)
    if box.shape != (4,) or not np.isfinite(box).all():
        raise ValueError("raw_box must contain four finite YXYX coordinates")
    ymin, xmin, ymax, xmax = map(float, box)
    if ymax <= ymin or xmax <= xmin:
        raise ValueError("raw_box must have positive height and width")
    raw_area = (ymax - ymin) * (xmax - xmin)
    iy = max(0.0, min(ymax, 1.0) - max(ymin, 0.0))
    ix = max(0.0, min(xmax, 1.0) - max(xmin, 0.0))
    outside_fraction = float(np.clip(1.0 - (iy * ix / raw_area), 0.0, 1.0))
    edge_count = int(ymin < 0) + int(xmin < 0) + int(ymax > 1) + int(xmax > 1)
    if edge_count == 0:
        severity = "fully_inside"
    elif outside_fraction <= 0.10:
        severity = "minor"
    elif outside_fraction <= 0.35:
        severity = "moderate"
    else:
        severity = "severe"
    return {
        "outside_area_fraction": outside_fraction,
        "edge_crossings": edge_count,
        "severity": severity,
    }


def summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"pairs": 0}
    fields = (
        "outside_area_fraction", "edge_crossings",
        "raw_box_mae", "clipped_box_mae", "clipping_delta_box_mae",
        "raw_center_mae", "clipped_center_mae",
        "raw_size_mae", "clipped_size_mae",
        "raw_abs_height_error", "clipped_abs_height_error",
        "raw_abs_width_error", "clipped_abs_width_error",
    )
    result: dict[str, Any] = {"pairs": len(rows)}
    for field in fields:
        result[f"mean_{field}"] = float(np.mean([r[field] for r in rows]))
        result[f"median_{field}"] = float(np.median([r[field] for r in rows]))
    result["clipping_improved_box_mae_pairs"] = sum(
        r["clipping_delta_box_mae"] < 0 for r in rows
    )
    result["clipping_worsened_box_mae_pairs"] = sum(
        r["clipping_delta_box_mae"] > 0 for r in rows
    )
    result["clipping_unchanged_box_mae_pairs"] = sum(
        r["clipping_delta_box_mae"] == 0 for r in rows
    )
    return result


def analyze_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    groups = {
        severity: [row for row in records if row["severity"] == severity]
        for severity in SEVERITY_ORDER
    }
    return {
        "matched_pairs": len(records),
        "severity_groups": {
            severity: summarize_group(groups[severity])
            for severity in SEVERITY_ORDER
        },
        "clipped_pairs": len(records) - len(groups["fully_inside"]),
        "overall": summarize_group(records),
        "interpretation_limit": (
            "Severity is based on the area of the raw projected rectangle "
            "outside the image, not on a causal diagnosis. Raw-versus-clipped "
            "error differences quantify the effect of the clipping operation "
            "for these matched pairs; they do not identify camera or geometry "
            "as the upstream source of projection residuals."
        ),
    }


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
        raise ValueError(f"{dataset} clip {clip_index}: bbox frame rows mismatch")

    records: list[dict[str, Any]] = []
    for track, (box_row, frame_row) in enumerate(zip(native_boxes, native_frames)):
        if box_row.ndim != 2 or box_row.shape[1] != 4 or frame_row.ndim != 1:
            raise ValueError(f"{dataset} clip {clip_index}: malformed annotation row {track}")
        if len(box_row) != len(frame_row):
            raise ValueError(f"{dataset} clip {clip_index}: annotation/frame count mismatch")
        for native_box, frame_value in zip(box_row, frame_row):
            frame = int(frame_value)
            if frame < 0 or frame >= frames:
                raise ValueError("native annotation frame outside video")
            projected = project_box(
                boxes3d[track, frame], positions[frame], quaternions[frame],
                focal, sensor, height, width,
            )
            if projected is None:
                raise ValueError(f"invalid projection: {dataset} clip {clip_index}, track {track}, frame {frame}")
            raw_box, clipped_box = projected
            exposure = boundary_exposure(raw_box)
            raw_metrics = box_metrics(raw_box, native_box)
            clipped_metrics = box_metrics(clipped_box, native_box)
            records.append({
                "track": track,
                "frame": frame,
                **exposure,
                "raw_box_mae": raw_metrics["box_mae"],
                "clipped_box_mae": clipped_metrics["box_mae"],
                "clipping_delta_box_mae": clipped_metrics["box_mae"] - raw_metrics["box_mae"],
                "raw_center_mae": raw_metrics["center_mae"],
                "clipped_center_mae": clipped_metrics["center_mae"],
                "raw_size_mae": raw_metrics["size_mae"],
                "clipped_size_mae": clipped_metrics["size_mae"],
                "raw_abs_height_error": abs(raw_metrics["height_error"]),
                "clipped_abs_height_error": abs(clipped_metrics["height_error"]),
                "raw_abs_width_error": abs(raw_metrics["width_error"]),
                "clipped_abs_width_error": abs(clipped_metrics["width_error"]),
            })
    summary = analyze_records(records)
    return {
        "dataset": dataset,
        "clip_index": clip_index,
        **summary,
    }


def audit_dataset(name: str) -> dict[str, Any]:
    builder = tfds.builder(name, data_dir=DATA_DIR)
    if "validation" not in builder.info.splits:
        raise ValueError(f"{name} has no validation split")
    dataset = builder.as_dataset(
        split="validation", shuffle_files=False,
        read_config=tfds.ReadConfig(shuffle_seed=0),
    )
    clips = []
    for clip_index in CLIP_INDICES:
        selected = list(tfds.as_numpy(dataset.skip(clip_index).take(1)))
        if not selected:
            raise ValueError(f"{name}: missing validation clip {clip_index}")
        clips.append(audit_clip(selected[0], name, clip_index))
    all_records = []
    for clip in clips:
        # Aggregate clip summaries with pair-count weights using the per-clip
        # severity group summaries; exact pair records are retained in memory
        # only within audit_clip, so aggregate directly from its group counts.
        pass
    dataset_summary: dict[str, Any] = {
        "dataset": name,
        "split": "validation",
        "clips_audited": len(clips),
        "matched_pairs": sum(c["matched_pairs"] for c in clips),
        "per_clip": clips,
    }
    for severity in SEVERITY_ORDER:
        group_rows = [c["severity_groups"][severity] for c in clips]
        total = sum(g.get("pairs", 0) for g in group_rows)
        combined = {"pairs": total}
        numeric_keys = sorted({
            key for group in group_rows for key, value in group.items()
            if key.startswith(("mean_", "median_")) and isinstance(value, (int, float))
        })
        for key in numeric_keys:
            combined[f"pair_weighted_{key}"] = (
                sum(g.get(key, 0.0) * g.get("pairs", 0) for g in group_rows) / total
                if total else None
            )
        for count_key in (
            "clipping_improved_box_mae_pairs",
            "clipping_worsened_box_mae_pairs",
            "clipping_unchanged_box_mae_pairs",
        ):
            combined[count_key] = sum(g.get(count_key, 0) for g in group_rows)
        dataset_summary.setdefault("severity_groups_pair_weighted", {})[severity] = combined
    return dataset_summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {
        "phase": "5.3.29",
        "purpose": "stratify validation projection residuals by raw projected-box boundary exposure and quantify raw-versus-clipped error changes",
        "severity_definition": {
            "fully_inside": "zero box edges outside image",
            "minor": "positive outside rectangle area fraction <= 0.10",
            "moderate": "outside area fraction > 0.10 and <= 0.35",
            "severe": "outside area fraction > 0.35",
        },
        "datasets": [audit_dataset(name) for name in DATASETS],
        "training_performed": False,
        "model_loaded_or_created": False,
        "optimizer_created": False,
        "checkpoint_written": False,
        "test_split_accessed": False,
        "shared_projection_modified": False,
        "interpretation": (
            "Validation-only stratification. Raw-versus-clipped comparisons "
            "measure clipping-operation effects, not the upstream cause of "
            "projection residuals. No projection correction is proposed."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
