"""Validation-only global focal-length multiplier sweep for MOVi boxes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow_datasets as tfds

from research.p53_multi_clip_box_residual_audit import as_rows, project_box

DATA_DIR = "gs://kubric-public/tfds"
DATASETS = ("movi_c/128x128", "movi_e/128x128")
CLIP_INDICES = tuple(range(8))
FOCAL_MULTIPLIERS = tuple(round(x, 3) for x in np.arange(0.60, 1.0001, 0.025))


def scaled_focal_length(focal_length: float, multiplier: float) -> float:
    if not np.isfinite(focal_length) or focal_length <= 0:
        raise ValueError("focal length must be finite and positive")
    if not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("focal multiplier must be finite and positive")
    return float(focal_length * multiplier)


def metric_row(raw: np.ndarray, native: np.ndarray) -> dict[str, float | int]:
    clipped = np.clip(raw, 0.0, 1.0)
    def parts(box: np.ndarray) -> tuple[float, float, float, float]:
        h, w = float(box[2] - box[0]), float(box[3] - box[1])
        cy, cx = float((box[0] + box[2]) / 2), float((box[1] + box[3]) / 2)
        return h, w, cy, cx
    rh, rw, rcy, rcx = parts(raw)
    ch, cw, ccy, ccx = parts(clipped)
    nh, nw, ncy, ncx = parts(native)
    return {
        "raw_abs_height_error": abs(rh - nh),
        "raw_abs_width_error": abs(rw - nw),
        "clipped_abs_height_error": abs(ch - nh),
        "clipped_abs_width_error": abs(cw - nw),
        "raw_height_error": rh - nh,
        "raw_width_error": rw - nw,
        "clipped_height_error": ch - nh,
        "clipped_width_error": cw - nw,
        "raw_center_mae": (abs(rcy - ncy) + abs(rcx - ncx)) / 2,
        "clipped_center_mae": (abs(ccy - ncy) + abs(ccx - ncx)) / 2,
        "raw_box_mae": float(np.mean(np.abs(raw - native))),
        "clipped_box_mae": float(np.mean(np.abs(clipped - native))),
        "raw_size_mae": (abs(rh - nh) + abs(rw - nw)) / 2,
        "clipped_size_mae": (abs(ch - nh) + abs(cw - nw)) / 2,
        "outside_image": int(bool(raw[0] < 0 or raw[1] < 0 or raw[2] > 1 or raw[3] > 1)),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    keys = (
        "raw_abs_height_error", "raw_abs_width_error",
        "clipped_abs_height_error", "clipped_abs_width_error",
        "raw_height_error", "raw_width_error",
        "clipped_height_error", "clipped_width_error",
        "raw_center_mae", "clipped_center_mae",
        "raw_box_mae", "clipped_box_mae",
        "raw_size_mae", "clipped_size_mae",
    )
    result: dict[str, Any] = {"pairs": len(rows)}
    for key in keys:
        values = np.asarray([float(r[key]) for r in rows], dtype=np.float64)
        result[key] = {
            "mean": float(values.mean()) if len(values) else None,
            "median": float(np.median(values)) if len(values) else None,
            "p95": float(np.percentile(values, 95)) if len(values) else None,
        }
    result["outside_image_fraction"] = float(np.mean([r["outside_image"] for r in rows])) if rows else 0.0
    return result


def audit_dataset(name: str) -> dict[str, Any]:
    builder = tfds.builder(name, data_dir=DATA_DIR)
    if "validation" not in builder.info.splits:
        raise ValueError(f"{name} has no validation split")
    ds = builder.as_dataset(
        split="validation", shuffle_files=False,
        read_config=tfds.ReadConfig(shuffle_seed=0)
    )
    all_rows: dict[float, list[dict[str, Any]]] = {m: [] for m in FOCAL_MULTIPLIERS}
    per_clip: list[dict[str, Any]] = []
    for clip_index in CLIP_INDICES:
        selected = list(tfds.as_numpy(ds.skip(clip_index).take(1)))
        if not selected:
            raise ValueError(f"{name}: missing validation clip {clip_index}")
        sample = selected[0]
        video = np.asarray(sample["video"])
        frames, height, width = video.shape[:3]
        camera, instances = sample["camera"], sample["instances"]
        positions = np.asarray(camera["positions"], dtype=np.float64)
        quaternions = np.asarray(camera["quaternions"], dtype=np.float64)
        focal = float(np.asarray(camera["focal_length"]))
        sensor = float(np.asarray(camera["sensor_width"]))
        boxes3d = np.asarray(instances["bboxes_3d"], dtype=np.float64)
        native_boxes, native_frames = as_rows(instances["bboxes"]), as_rows(instances["bbox_frames"])
        if boxes3d.shape != (len(native_boxes), frames, 8, 3) or len(native_frames) != len(native_boxes):
            raise ValueError(f"{name} clip {clip_index}: incompatible box shapes")
        clip_rows: dict[float, list[dict[str, Any]]] = {m: [] for m in FOCAL_MULTIPLIERS}
        for track, (box_row, frame_row) in enumerate(zip(native_boxes, native_frames)):
            if box_row.ndim != 2 or box_row.shape[1] != 4 or frame_row.ndim != 1 or len(box_row) != len(frame_row):
                raise ValueError(f"{name} clip {clip_index}: malformed annotation row {track}")
            for native, frame_value in zip(box_row, frame_row):
                frame = int(frame_value)
                if frame < 0 or frame >= frames or not np.isfinite(native).all():
                    raise ValueError("invalid native annotation")
                if np.any(native < 0) or np.any(native > 1) or native[0] > native[2] or native[1] > native[3]:
                    raise ValueError("native annotation is not ordered normalized YXYX")
                for multiplier in FOCAL_MULTIPLIERS:
                    projected = project_box(
                        boxes3d[track, frame], positions[frame], quaternions[frame],
                        scaled_focal_length(focal, multiplier), sensor, height, width
                    )
                    if projected is None:
                        raise RuntimeError(f"invalid projection: {name} clip {clip_index}, track {track}, frame {frame}, scale {multiplier}")
                    raw, _ = projected
                    row = metric_row(raw, native)
                    row.update({"track": track, "frame": frame})
                    clip_rows[multiplier].append(row)
                    all_rows[multiplier].append(row)
        per_clip.append({
            "clip_index": clip_index,
            "pairs": len(clip_rows[1.0]),
            "scales": {str(m): summarize(clip_rows[m]) for m in FOCAL_MULTIPLIERS},
        })
    scale_reports = {str(m): summarize(all_rows[m]) for m in FOCAL_MULTIPLIERS}
    best_box = min(FOCAL_MULTIPLIERS, key=lambda m: scale_reports[str(m)]["clipped_box_mae"]["mean"])
    best_dims = min(FOCAL_MULTIPLIERS, key=lambda m: (
        scale_reports[str(m)]["clipped_abs_height_error"]["mean"] +
        scale_reports[str(m)]["clipped_abs_width_error"]["mean"]
    ))
    return {
        "dataset": name, "split": "validation", "clips_audited": len(per_clip),
        "matched_pairs": len(all_rows[1.0]),
        "best_scale_by_clipped_box_mae": best_box,
        "best_scale_by_clipped_dimension_error": best_dims,
        "scale_metrics": scale_reports,
        "per_clip": per_clip,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    datasets = [audit_dataset(name) for name in DATASETS]
    combined: dict[float, list[dict[str, Any]]] = {m: [] for m in FOCAL_MULTIPLIERS}
    for ds in datasets:
        for scale in FOCAL_MULTIPLIERS:
            # Reconstruct combined summary from dataset means weighted by pair count.
            combined[scale].append({
                "pairs": ds["matched_pairs"],
                "summary": ds["scale_metrics"][str(scale)],
            })
    global_metrics = {}
    for scale in FOCAL_MULTIPLIERS:
        weighted = {}
        for key in ("clipped_box_mae", "clipped_center_mae", "clipped_size_mae",
                    "clipped_abs_height_error", "clipped_abs_width_error",
                    "raw_box_mae", "outside_image_fraction"):
            weighted[key] = float(sum(
                item["pairs"] * (item["summary"][key] if key == "outside_image_fraction"
                                 else item["summary"][key]["mean"])
                for item in combined[scale]
            ) / sum(item["pairs"] for item in combined[scale]))
        global_metrics[str(scale)] = weighted
    best_global_box = min(FOCAL_MULTIPLIERS, key=lambda m: global_metrics[str(m)]["clipped_box_mae"])
    best_global_dims = min(FOCAL_MULTIPLIERS, key=lambda m: (
        global_metrics[str(m)]["clipped_abs_height_error"] +
        global_metrics[str(m)]["clipped_abs_width_error"]
    ))
    result = {
        "phase": "5.3.27",
        "purpose": "isolated global focal-length multiplier sweep for systematic projected-box size residuals",
        "focal_multipliers": list(FOCAL_MULTIPLIERS),
        "datasets": datasets,
        "global_scale_metrics": global_metrics,
        "best_global_scale_by_clipped_box_mae": best_global_box,
        "best_global_scale_by_clipped_dimension_error": best_global_dims,
        "training_performed": False,
        "model_loaded_or_created": False,
        "optimizer_created": False,
        "checkpoint_written": False,
        "test_split_accessed": False,
        "shared_projection_modified": False,
        "interpretation": "Diagnostic sweep on synthetic validation clips only. A shared focal multiplier is not accepted as a correction unless box and center metrics improve consistently across both datasets and clips; this does not prove the physical cause.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
