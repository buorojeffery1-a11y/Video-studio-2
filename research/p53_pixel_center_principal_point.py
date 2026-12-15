"""Phase 5.3.36: audit half-pixel principal-point conventions on MOVi validation only."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import tensorflow_datasets as tfds
from research.p53_camera_coordinate_semantics import (
    DATASETS, DATA_DIR, quat_wxyz_matrix, camera_to_world_matrix,
    project_via_homogeneous, kubric_intrinsics,
)

PIXEL_OFFSETS = (-0.5, 0.0, 0.5)
EPS = 1e-8

def shifted_intrinsics(K, height, width, dx_pixels=0.0, dy_pixels=0.0):
    """Shift the normalized principal point by pixel units; preserve all other K terms."""
    K = np.asarray(K, dtype=np.float64).copy()
    if K.shape != (3, 3) or height <= 0 or width <= 0:
        raise ValueError("K must be 3x3 and image dimensions must be positive")
    if not np.isfinite(K).all() or not np.isfinite([dx_pixels, dy_pixels]).all():
        raise ValueError("intrinsics and offsets must be finite")
    # project_via_homogeneous divides by the -1 in K[2,2], so a positive
    # image-coordinate shift requires subtracting the shift from K's offset.
    K[0, 2] -= float(dx_pixels) / float(width)
    K[1, 2] -= float(dy_pixels) / float(height)
    return K

def projected_box(points_world, T, K):
    xy, valid, _ = project_via_homogeneous(points_world, T, K)
    if not valid.all():
        return None
    return np.array([xy[:, 0].min(), xy[:, 1].min(),
                     xy[:, 0].max(), xy[:, 1].max()], dtype=np.float64)

def audit_clip(sample, dataset, clip_index):
    video = np.asarray(sample["video"])
    _, height, width = video.shape[:3]
    camera = sample["camera"]
    positions = np.asarray(camera["positions"], dtype=np.float64)
    quats = np.asarray(camera["quaternions"], dtype=np.float64)
    focal = float(np.asarray(camera["focal_length"]))
    sensor = float(np.asarray(camera["sensor_width"]))
    boxes3d = np.asarray(sample["instances"]["bboxes_3d"], dtype=np.float64)
    native_boxes = list(sample["instances"]["bboxes"])
    box_frames = list(sample["instances"]["bbox_frames"])
    base_K = kubric_intrinsics(focal, sensor, height, width)
    variants = {(dx, dy): [] for dx in PIXEL_OFFSETS for dy in PIXEL_OFFSETS}
    matched = 0
    rejected = 0
    for obj_i, (obj_boxes, frames) in enumerate(zip(native_boxes, box_frames)):
        for target, frame in zip(np.asarray(obj_boxes, dtype=np.float64),
                                 np.asarray(frames, dtype=np.int64)):
            if frame < 0 or frame >= len(positions) or obj_i >= len(boxes3d):
                rejected += 1
                continue
            T = camera_to_world_matrix(positions[frame], quats[frame])
            corners = boxes3d[obj_i, frame]
            for dx, dy in variants:
                K = shifted_intrinsics(base_K, height, width, dx, dy)
                pred = projected_box(corners, T, K)
                if pred is None or not np.isfinite(target).all():
                    continue
                variants[(dx, dy)].extend(np.abs(pred - target).tolist())
            matched += 1
    scores = {}
    for (dx, dy), errors in variants.items():
        scores[f"dx={dx:+.1f}px,dy={dy:+.1f}px"] = {
            "mean_absolute_box_coordinate_error": float(np.mean(errors)) if errors else None,
            "coordinate_count": len(errors),
        }
    ranked = sorted(
        ((v["mean_absolute_box_coordinate_error"], k) for k, v in scores.items()
         if v["mean_absolute_box_coordinate_error"] is not None),
        key=lambda item: item[0],
    )
    return {
        "dataset": dataset, "clip_index": int(clip_index),
        "resolution": [int(height), int(width)],
        "matched_object_frame_boxes": int(matched),
        "rejected_pairs": int(rejected),
        "candidate_scores": scores,
        "best_candidate": ranked[0][1] if ranked else None,
        "best_error": ranked[0][0] if ranked else None,
        "runner_up": ranked[1][1] if len(ranked) > 1 else None,
        "runner_up_error": ranked[1][0] if len(ranked) > 1 else None,
    }

def audit_dataset(name, clips):
    builder = tfds.builder(name, data_dir=DATA_DIR)
    if "validation" not in builder.info.splits:
        raise RuntimeError(f"{name}: validation split unavailable")
    ds = tfds.load(name, split="validation", data_dir=DATA_DIR,
                   download=False, shuffle_files=False)
    rows = [audit_clip(x, name, i) for i, x in
            enumerate(tfds.as_numpy(ds.take(clips)))]
    if len(rows) != clips:
        raise RuntimeError(f"{name}: expected {clips} clips, got {len(rows)}")
    return {"dataset": name, "split": "validation", "clips_checked": len(rows),
            "clips": rows}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clips", type=int, default=8)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if not 2 <= a.clips <= 16:
        p.error("--clips must be between 2 and 16")
    datasets = [audit_dataset(name, a.clips) for name in DATASETS]
    keys = [f"dx={dx:+.1f}px,dy={dy:+.1f}px"
            for dx in PIXEL_OFFSETS for dy in PIXEL_OFFSETS]
    aggregate = {}
    for key in keys:
        errors = [c["candidate_scores"][key]["mean_absolute_box_coordinate_error"]
                  for d in datasets for c in d["clips"]
                  if c["candidate_scores"][key]["mean_absolute_box_coordinate_error"] is not None]
        aggregate[key] = {"mean_absolute_box_coordinate_error":
                          float(np.mean(errors)) if errors else None,
                          "clips_with_score": len(errors)}
    winners = [min(d["clips"], key=lambda c: c["best_error"] or float("inf"))["best_candidate"]
               for d in datasets for _ in [0] for c in []]
    clip_winners = [c["best_candidate"] for d in datasets for c in d["clips"]]
    result = {
        "phase": "5.3.36",
        "status": "PASS" if all(c["best_candidate"] for d in datasets for c in d["clips"]) else "REVIEW_REQUIRED",
        "purpose": "validation-only comparison of normalized principal-point offsets corresponding to -0.5, 0, and +0.5 pixels on each image axis",
        "datasets": datasets,
        "aggregate_candidate_scores": aggregate,
        "clip_winner_counts": {k: clip_winners.count(k) for k in keys},
        "interpretation_limits": [
            "MOVi bboxes are normalized edge-coordinate boxes; this is a comparative audit against synthetic annotations, not independent physical camera calibration.",
            "Bounding-box residuals also include object geometry, annotation, and projection-model error; a tiny score difference must not be treated as proof of a universal pixel convention.",
            "A native K field is not required for this audit; K is reconstructed using the established Phase 5.3.34 convention and only its principal-point offsets are varied.",
        ],
        "safety_scope": {
            "split_accessed": "validation only", "training_performed": False,
            "model_loaded_or_created": False, "optimizer_created": False,
            "checkpoint_written": False, "test_split_accessed": False,
            "shared_projection_modified": False, "camera_values_modified": False,
        },
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if result["status"] != "PASS":
        raise SystemExit(1)

if __name__ == "__main__":
    main()
