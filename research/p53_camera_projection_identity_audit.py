"""Forensic audit of native-box to 3D-object track identity alignment.

Validation-only diagnostic. It does not alter shared projection code or train.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow_datasets as tfds

from research.p53_camera_projection_candidate import (
    EPS, project_world_points_candidate,
)

DATASETS = ("movi_c/128x128", "movi_e/128x128")
DATA_DIR = "gs://kubric-public/tfds"


def box_from_points(points: np.ndarray) -> np.ndarray:
    p = np.asarray(points, dtype=np.float64)
    return np.array([p[:, 0].min(), p[:, 1].min(),
                     p[:, 0].max(), p[:, 1].max()])


def build_frame_map(boxes: Any, frames: Any) -> dict[int, np.ndarray]:
    result: dict[int, np.ndarray] = {}
    for box, frame in zip(np.asarray(boxes), np.asarray(frames, dtype=int)):
        result[int(frame)] = np.asarray(box, dtype=np.float64)
    return result


def rank_geometry_matches(costs: np.ndarray, native_index: int) -> list[dict[str, Any]]:
    """Rank 3D geometry rows for one native track; NaN means no shared valid frames."""
    values = np.asarray(costs[:, native_index], dtype=np.float64)
    ranked = [
        {"geometry_index": int(i), "mean_clipped_mae": float(values[i])}
        for i in np.flatnonzero(np.isfinite(values))
    ]
    return sorted(ranked, key=lambda item: item["mean_clipped_mae"])


def audit_clip(sample: dict[str, Any], clip_index: int, dataset: str) -> dict[str, Any]:
    video = np.asarray(sample["video"])
    _, height, width = video.shape[:3]
    camera, instances = sample["camera"], sample["instances"]
    positions = np.asarray(camera["positions"], dtype=np.float64)
    quats = np.asarray(camera["quaternions"], dtype=np.float64)
    focal = float(np.asarray(camera["focal_length"]))
    sensor = float(np.asarray(camera["sensor_width"]))
    corners = np.asarray(instances["bboxes_3d"], dtype=np.float64)
    native_boxes = list(instances["bboxes"])
    native_frames = list(instances["bbox_frames"])
    n_native = len(native_boxes)
    n_geometry = int(corners.shape[0])
    costs = np.full((n_geometry, n_native), np.nan, dtype=np.float64)
    counts = np.zeros((n_geometry, n_native), dtype=np.int32)
    raw_costs = np.full((n_geometry, n_native), np.nan, dtype=np.float64)

    native_maps = [
        build_frame_map(b, f) for b, f in zip(native_boxes, native_frames)
    ]
    for geometry_index in range(n_geometry):
        for native_index, frame_map in enumerate(native_maps):
            errors, raw_errors = [], []
            for frame, native in frame_map.items():
                if frame < 0 or frame >= len(video):
                    continue
                world = corners[geometry_index, frame]
                projected, valid = project_world_points_candidate(
                    world, positions[frame], quats[frame], focal, sensor, height, width
                )
                if not bool(np.all(valid)):
                    continue
                raw_box = box_from_points(projected)
                clipped_box = np.clip(raw_box, 0.0, 1.0)
                errors.append(float(np.abs(clipped_box - native).mean()))
                raw_errors.append(float(np.abs(raw_box - native).mean()))
            if errors:
                costs[geometry_index, native_index] = float(np.mean(errors))
                raw_costs[geometry_index, native_index] = float(np.mean(raw_errors))
                counts[geometry_index, native_index] = len(errors)

    per_native = []
    diagonal = []
    best_off_diagonal = []
    for native_index in range(n_native):
        ranked = rank_geometry_matches(costs, native_index)
        identity = (
            float(costs[native_index, native_index])
            if native_index < n_geometry and np.isfinite(costs[native_index, native_index])
            else None
        )
        best = ranked[0] if ranked else None
        if identity is not None:
            diagonal.append(identity)
        off = [x for x in ranked if x["geometry_index"] != native_index]
        if off:
            best_off_diagonal.append(off[0]["mean_clipped_mae"])
        per_native.append({
            "native_index": native_index,
            "identity_geometry_mae": identity,
            "best_geometry_match": best,
            "top_geometry_matches": ranked[:5],
            "shared_valid_frames_for_identity": (
                int(counts[native_index, native_index])
                if native_index < n_geometry else 0
            ),
        })

    focus = next((x for x in per_native if x["native_index"] == 7), None)
    return {
        "dataset": dataset,
        "clip_index": clip_index,
        "native_track_count": n_native,
        "geometry_track_count": n_geometry,
        "track_count_difference": n_geometry - n_native,
        "identity_pair_count": len(diagonal),
        "identity_mean_clipped_mae": float(np.mean(diagonal)) if diagonal else None,
        "best_off_diagonal_mean_clipped_mae": (
            float(np.mean(best_off_diagonal)) if best_off_diagonal else None
        ),
        "native_tracks": per_native,
        "focus_native_object7": focus if clip_index == 18 else None,
        "segmentation_keys": sorted(str(k) for k in sample.get("segmentations", {}).keys())
            if isinstance(sample.get("segmentations"), dict) else None,
    }


def inspect_dataset(name: str, clips: int) -> dict[str, Any]:
    builder = tfds.builder(name, data_dir=DATA_DIR)
    if "validation" not in builder.info.splits:
        raise ValueError(f"{name}: validation split missing")
    ds = tfds.load(name, split="validation", data_dir=DATA_DIR,
                   download=False, shuffle_files=False)
    reports = [
        audit_clip(sample, clip_index, name)
        for clip_index, sample in enumerate(tfds.as_numpy(ds.take(clips)))
    ]
    focus = next((r for r in reports if r["clip_index"] == 18), None)
    identity = [r["identity_mean_clipped_mae"] for r in reports
                if r["identity_mean_clipped_mae"] is not None]
    off = [r["best_off_diagonal_mean_clipped_mae"] for r in reports
           if r["best_off_diagonal_mean_clipped_mae"] is not None]
    return {
        "dataset": name,
        "split": "validation",
        "clips_evaluated": len(reports),
        "mean_clip_identity_mae": float(np.mean(identity)) if identity else None,
        "mean_clip_best_off_diagonal_mae": float(np.mean(off)) if off else None,
        "focus_clip18": focus,
        "clip_summaries": [
            {k: r[k] for k in (
                "clip_index", "native_track_count", "geometry_track_count",
                "track_count_difference", "identity_mean_clipped_mae",
                "best_off_diagonal_mean_clipped_mae"
            )}
            for r in reports
        ],
        "limitations": [
            "A lower off-diagonal match suggests possible index misalignment, not proof.",
            "Similar or overlapping objects can create ambiguous cross-matches.",
            "Synthetic Kubric validation data only; no real-world accuracy claim.",
            "No shared projection code, model, optimizer, or checkpoint is modified or created.",
            "No training or test-split access."
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clips", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 2 <= args.clips <= 32:
        parser.error("--clips must be 2..32")
    report = {
        "phase": "5.3.18",
        "purpose": "test whether native 2D tracks and 3D box rows share the same object indexing",
        "datasets": [inspect_dataset(name, args.clips) for name in DATASETS],
        "training_performed": False,
        "test_split_accessed": False,
        "model_or_optimizer_created": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
