"""Exhaustive geometry-row comparison for MOVi-E validation clip 18.

Diagnostic only: no training, test split, or shared projection changes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow_datasets as tfds

from research.p53_clip18_geometry_forensics import (
    DATA_DIR,
    DATASET,
    frame_geometry_record,
)

NATIVE_TRACK_INDEX = 7


def summarize_candidate_rows(frames: list[dict[str, Any]], row_count: int) -> dict[str, Any]:
    annotated = [f for f in frames if f["native_annotation_present"]]
    rows = []
    for row in range(row_count):
        vals = [
            f["candidate_rows"][str(row)]["clipped_box_mae"]
            for f in annotated
            if f["candidate_rows"][str(row)]["clipped_box_mae"] is not None
        ]
        wins = sum(
            min(
                (f["candidate_rows"][str(r)]["clipped_box_mae"], r)
                for r in range(row_count)
                if f["candidate_rows"][str(r)]["clipped_box_mae"] is not None
            )[1] == row
            for f in annotated
        )
        rows.append({
            "geometry_row": row,
            "annotated_frame_count": len(vals),
            "mean_clipped_mae": float(np.mean(vals)) if vals else None,
            "median_clipped_mae": float(np.median(vals)) if vals else None,
            "frame_win_count": int(wins),
        })
    rows.sort(key=lambda x: (float("inf") if x["mean_clipped_mae"] is None else x["mean_clipped_mae"], x["geometry_row"]))
    return {
        "annotated_frame_count": len(annotated),
        "candidate_rows_ranked": rows,
        "frame_winners": [
            {
                "frame": f["frame"],
                "winner": min(
                    (
                        (f["candidate_rows"][str(r)]["clipped_box_mae"], r)
                        for r in range(row_count)
                        if f["candidate_rows"][str(r)]["clipped_box_mae"] is not None
                    ),
                    default=(None, None),
                )[1],
            }
            for f in annotated
        ],
    }


def inspect_clip() -> dict[str, Any]:
    builder = tfds.builder(DATASET, data_dir=DATA_DIR)
    if "validation" not in builder.info.splits:
        raise ValueError("MOVi-E validation split unavailable")
    ds = builder.as_dataset(
        split="validation",
        shuffle_files=False,
        read_config=tfds.ReadConfig(shuffle_seed=0),
    )
    selected = list(tfds.as_numpy(ds.skip(18).take(1)))
    if not selected:
        raise ValueError("validation clip 18 not found")
    sample = selected[0]
    video = np.asarray(sample["video"])
    camera = sample["camera"]
    instances = sample["instances"]
    positions = np.asarray(camera["positions"], dtype=np.float64)
    quaternions = np.asarray(camera["quaternions"], dtype=np.float64)
    corners = np.asarray(instances["bboxes_3d"], dtype=np.float64)
    focal = float(np.asarray(camera["focal_length"]))
    sensor = float(np.asarray(camera["sensor_width"]))
    native_boxes = instances["bboxes"].to_list()
    native_frames = instances["bbox_frames"].to_list()
    if NATIVE_TRACK_INDEX >= len(native_boxes) or NATIVE_TRACK_INDEX >= len(corners):
        raise IndexError("native track 7 or geometry row 7 absent")
    native_map = {
        int(frame): np.asarray(box, dtype=np.float64)
        for box, frame in zip(native_boxes[NATIVE_TRACK_INDEX], native_frames[NATIVE_TRACK_INDEX])
    }
    height, width = int(video.shape[1]), int(video.shape[2])
    row_count = int(corners.shape[0])
    frame_records = []
    for frame in range(int(video.shape[0])):
        native = native_map.get(frame)
        candidates = {}
        for row in range(row_count):
            candidates[str(row)] = frame_geometry_record(
                corners[row, frame], native,
                positions[frame], quaternions[frame],
                focal, sensor, height, width,
            )
        frame_records.append({
            "frame": frame,
            "native_annotation_present": native is not None,
            "native_box_yxyx": native.tolist() if native is not None else None,
            "candidate_rows": candidates,
        })
    summary = summarize_candidate_rows(frame_records, row_count)
    return {
        "phase": "5.3.20",
        "dataset": DATASET,
        "split": "validation",
        "clip_index": 18,
        "native_track_index": NATIVE_TRACK_INDEX,
        "frame_count": len(frame_records),
        "geometry_row_count": row_count,
        "summary": summary,
        "frames": frame_records,
        "interpretation_limits": [
            "Single synthetic Kubric validation clip; not real-world accuracy evidence.",
            "A lower-error geometry row is diagnostic evidence, not proof of identity mapping.",
            "No training, test split access, model creation, or shared projection changes.",
        ],
        "training_performed": False,
        "test_split_accessed": False,
        "shared_projection_modified": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = inspect_clip()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
