"""Compare the isolated camera projection candidate with the legacy projection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow_datasets as tfds

from research.p53_camera_projection_candidate import projected_box_candidate
from research.p53_geometry_projection_validation import project_world_points

DATASETS = ("movi_c/128x128", "movi_e/128x128")
DATA_DIR = "gs://kubric-public/tfds"


def legacy_projected_bounds(corners, position, quaternion, focal, sensor, height, width):
    points, valid = project_world_points(
        corners, position, quaternion, focal, sensor, height, width
    )
    if not bool(np.all(valid)):
        return None
    return np.clip([
        points[:, 0].min(), points[:, 1].min(),
        points[:, 0].max(), points[:, 1].max(),
    ], 0.0, 1.0)


def stats(errors: list[float]) -> dict[str, Any]:
    values = np.asarray(errors, dtype=np.float64)
    if values.size == 0:
        return {"count": 0, "mae": None, "p95": None, "max": None}
    return {
        "count": int(values.size),
        "mae": float(values.mean()),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }


def audit_dataset(name: str, clip_count: int) -> dict[str, Any]:
    builder = tfds.builder(name, data_dir=DATA_DIR)
    if "validation" not in builder.info.splits:
        raise ValueError(f"{name}: validation split missing")
    dataset = tfds.load(
        name, split="validation", data_dir=DATA_DIR,
        download=False, shuffle_files=False,
    )
    candidate_errors, legacy_errors = [], []
    per_clip = []
    total_pairs = matched = rejected = 0

    for clip_index, sample in enumerate(tfds.as_numpy(dataset.take(clip_count))):
        video = np.asarray(sample["video"])
        _, height, width = video.shape[:3]
        camera, instances = sample["camera"], sample["instances"]
        positions = np.asarray(camera["positions"], dtype=np.float64)
        quaternions = np.asarray(camera["quaternions"], dtype=np.float64)
        focal = float(np.asarray(camera["focal_length"]))
        sensor = float(np.asarray(camera["sensor_width"]))
        boxes3d = np.asarray(instances["bboxes_3d"], dtype=np.float64)
        native_boxes = list(instances["bboxes"])
        native_frames = list(instances["bbox_frames"])
        if len(native_boxes) != boxes3d.shape[0] or len(native_frames) != boxes3d.shape[0]:
            raise ValueError(f"{name}: native annotation rows do not match object count")

        clip_candidate, clip_legacy = [], []
        clip_pairs = clip_matched = clip_rejected = 0
        for object_index, (object_boxes, object_frames) in enumerate(zip(native_boxes, native_frames)):
            object_boxes = np.asarray(object_boxes, dtype=np.float64)
            object_frames = np.asarray(object_frames, dtype=np.int64)
            if object_boxes.ndim != 2 or object_boxes.shape[1] != 4 or len(object_boxes) != len(object_frames):
                raise ValueError(f"{name}: malformed native boxes for object {object_index}")
            for target, frame in zip(object_boxes, object_frames):
                if frame < 0 or frame >= len(video):
                    raise ValueError(f"{name}: native frame index out of bounds")
                candidate = projected_box_candidate(
                    boxes3d[object_index, frame], positions[frame], quaternions[frame],
                    focal, sensor, height, width,
                )
                legacy = legacy_projected_bounds(
                    boxes3d[object_index, frame], positions[frame], quaternions[frame],
                    focal, sensor, height, width,
                )
                clip_pairs += 1
                if candidate is None or legacy is None:
                    clip_rejected += 1
                    continue
                clip_candidate.extend(np.abs(candidate - target).tolist())
                clip_legacy.extend(np.abs(legacy - target).tolist())
                clip_matched += 1

        if not clip_candidate or not clip_legacy:
            raise RuntimeError(f"{name}: clip {clip_index} has no matched native boxes")
        candidate_mae = float(np.mean(clip_candidate))
        legacy_mae = float(np.mean(clip_legacy))
        per_clip.append({
            "clip_index": clip_index,
            "native_box_frame_pairs": clip_pairs,
            "matched": clip_matched,
            "rejected": clip_rejected,
            "candidate_mae": candidate_mae,
            "legacy_mae": legacy_mae,
            "candidate_wins": candidate_mae < legacy_mae,
        })
        candidate_errors.extend(clip_candidate)
        legacy_errors.extend(clip_legacy)
        total_pairs += clip_pairs
        matched += clip_matched
        rejected += clip_rejected

    if len(per_clip) != clip_count:
        raise ValueError(f"{name}: requested {clip_count} clips, received {len(per_clip)}")
    candidate_stats, legacy_stats = stats(candidate_errors), stats(legacy_errors)
    return {
        "dataset": name,
        "split": "validation",
        "clips_evaluated": len(per_clip),
        "native_box_frame_pairs": total_pairs,
        "matched": matched,
        "rejected": rejected,
        "candidate": candidate_stats,
        "legacy": legacy_stats,
        "mae_relative_reduction": (
            1.0 - candidate_stats["mae"] / legacy_stats["mae"]
            if legacy_stats["mae"] else None
        ),
        "candidate_wins_per_clip": sum(row["candidate_wins"] for row in per_clip),
        "per_clip": per_clip,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 2 <= args.clips <= 32:
        parser.error("--clips must be between 2 and 32")
    rows = [audit_dataset(name, args.clips) for name in DATASETS]
    passed = all(
        row["candidate"]["mae"] < row["legacy"]["mae"]
        and row["candidate_wins_per_clip"] >= int(np.ceil(args.clips * 0.9))
        for row in rows
    )
    report = {
        "status": "PASS" if passed else "FAIL",
        "diagnostic_only": True,
        "candidate_convention": {
            "quaternion_order": "wxyz",
            "rotation_transposed": False,
            "forward_axis": "-Z",
            "screen_x_sign": 1,
            "screen_y_sign": -1,
        },
        "clips_per_dataset_requested": args.clips,
        "datasets": rows,
        "interpretation": (
            "PASS means the isolated candidate improves normalized native-box coordinate MAE "
            "over the legacy projection on both validation datasets and at least 90% of clips. "
            "It does not authorize changing shared projection code or establish real-world accuracy."
        ),
        "training_performed": False,
        "model_loaded_or_created": False,
        "optimizer_created": False,
        "checkpoint_written": False,
        "test_split_accessed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
