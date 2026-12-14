"""Residual decomposition and per-track alignment audit for Kubric MOVi validation clips."""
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


def as_rows(value: Any) -> list[np.ndarray]:
    if hasattr(value, "to_list"):
        value = value.to_list()
    return [np.asarray(row) for row in value]


def box_metrics(predicted: np.ndarray, native: np.ndarray) -> dict[str, float]:
    predicted = np.asarray(predicted, dtype=np.float64)
    native = np.asarray(native, dtype=np.float64)
    pc = np.asarray([(predicted[0] + predicted[2]) / 2, (predicted[1] + predicted[3]) / 2])
    nc = np.asarray([(native[0] + native[2]) / 2, (native[1] + native[3]) / 2])
    ps = np.asarray([predicted[2] - predicted[0], predicted[3] - predicted[1]])
    ns = np.asarray([native[2] - native[0], native[3] - native[1]])
    return {
        "box_mae": float(np.mean(np.abs(predicted - native))),
        "center_mae": float(np.mean(np.abs(pc - nc))),
        "size_mae": float(np.mean(np.abs(ps - ns))),
        "height_error": float(ps[0] - ns[0]),
        "width_error": float(ps[1] - ns[1]),
    }


def summarize(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "median": None, "p95": None}
    a = np.asarray(values, dtype=np.float64)
    return {"count": int(a.size), "mean": float(a.mean()),
            "median": float(np.median(a)), "p95": float(np.percentile(a, 95))}


def project_box(corners: np.ndarray, camera_position: np.ndarray,
                camera_quaternion: np.ndarray, focal: float, sensor: float,
                height: int, width: int) -> tuple[np.ndarray, np.ndarray] | None:
    points, valid = project_world_points_candidate(
        corners, camera_position, camera_quaternion, focal, sensor, height, width
    )
    if not bool(np.all(valid)):
        return None
    raw = np.asarray([points[:, 0].min(), points[:, 1].min(),
                      points[:, 0].max(), points[:, 1].max()], dtype=np.float64)
    return raw, np.clip(raw, 0.0, 1.0)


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

    pair_records: list[dict[str, Any]] = []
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
            candidates = []
            for geometry_row in range(boxes3d.shape[0]):
                projected = project_box(
                    boxes3d[geometry_row, frame], positions[frame], quaternions[frame],
                    focal, sensor, height, width
                )
                if projected is None:
                    candidates.append(None)
                    continue
                raw, clipped = projected
                candidates.append({
                    "geometry_row": geometry_row,
                    "raw": box_metrics(raw, native_box),
                    "clipped": box_metrics(clipped, native_box),
                    "raw_box": raw.tolist(),
                    "clipped_box": clipped.tolist(),
                })
            identity = candidates[track]
            if identity is None:
                raise RuntimeError(f"Identity projection invalid: clip {clip_index}, track {track}, frame {frame}")
            valid_candidates = [x for x in candidates if x is not None]
            best = min(valid_candidates, key=lambda x: x["clipped"]["box_mae"])
            pair_records.append({
                "native_track": track, "frame": frame,
                "identity": identity, "best": best,
                "identity_is_best": identity["geometry_row"] == best["geometry_row"],
                "valid_geometry_rows": len(valid_candidates),
            })

    tracks = []
    for track in range(len(native_boxes)):
        rows = [x for x in pair_records if x["native_track"] == track]
        if not rows:
            continue
        tracks.append({
            "native_track": track,
            "annotated_pairs": len(rows),
            "identity_clipped_box_mae": summarize([x["identity"]["clipped"]["box_mae"] for x in rows]),
            "identity_raw_box_mae": summarize([x["identity"]["raw"]["box_mae"] for x in rows]),
            "identity_center_mae": summarize([x["identity"]["clipped"]["center_mae"] for x in rows]),
            "identity_size_mae": summarize([x["identity"]["clipped"]["size_mae"] for x in rows]),
            "identity_height_error_mean": float(np.mean([x["identity"]["clipped"]["height_error"] for x in rows])),
            "identity_width_error_mean": float(np.mean([x["identity"]["clipped"]["width_error"] for x in rows])),
            "best_row_win_counts": {
                str(row): sum(x["best"]["geometry_row"] == row for x in rows)
                for row in range(boxes3d.shape[0])
                if any(x["best"]["geometry_row"] == row for x in rows)
            },
            "identity_row_was_best_pairs": sum(x["identity_is_best"] for x in rows),
            "best_vs_identity_mean_improvement": float(np.mean([
                x["identity"]["clipped"]["box_mae"] - x["best"]["clipped"]["box_mae"]
                for x in rows
            ])),
            "frames": [{
                "frame": x["frame"],
                "identity_box_mae": x["identity"]["clipped"]["box_mae"],
                "identity_center_mae": x["identity"]["clipped"]["center_mae"],
                "identity_size_mae": x["identity"]["clipped"]["size_mae"],
                "identity_height_error": x["identity"]["clipped"]["height_error"],
                "identity_width_error": x["identity"]["clipped"]["width_error"],
                "best_geometry_row": x["best"]["geometry_row"],
                "best_box_mae": x["best"]["clipped"]["box_mae"],
            } for x in rows],
        })

    identity = [x["identity"]["clipped"] for x in pair_records]
    raw = [x["identity"]["raw"]["box_mae"] for x in pair_records]
    return {
        "dataset": dataset, "clip_index": clip_index, "frame_count": int(frames),
        "track_count": len(native_boxes), "matched_pairs": len(pair_records),
        "identity_clipped_box_mae": summarize([x["box_mae"] for x in identity]),
        "identity_raw_box_mae": summarize(raw),
        "identity_center_mae": summarize([x["center_mae"] for x in identity]),
        "identity_size_mae": summarize([x["size_mae"] for x in identity]),
        "identity_row_was_best_pairs": sum(x["identity_is_best"] for x in pair_records),
        "tracks": tracks,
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
    all_pairs = sum(x["matched_pairs"] for x in reports)
    return {
        "dataset": name, "split": "validation", "clips_audited": len(reports),
        "matched_pairs": all_pairs,
        "pair_weighted_identity_clipped_mae": float(sum(
            x["identity_clipped_box_mae"]["mean"] * x["matched_pairs"] for x in reports
        ) / all_pairs),
        "pair_weighted_identity_raw_mae": float(sum(
            x["identity_raw_box_mae"]["mean"] * x["matched_pairs"] for x in reports
        ) / all_pairs),
        "per_clip": reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {
        "phase": "5.3.25",
        "purpose": "decompose residual box error and audit per-track geometry-row alignment",
        "datasets": [audit_dataset(name) for name in DATASETS],
        "training_performed": False, "model_loaded_or_created": False,
        "optimizer_created": False, "checkpoint_written": False,
        "test_split_accessed": False, "shared_projection_modified": False,
        "coordinate_contract": "candidate projector [y,x] -> YXYX; native boxes YXYX",
        "interpretation": "Synthetic validation diagnostics only; geometry-row winners are not automatic remapping evidence.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
