"""Multi-clip validation of camera convention hypotheses; diagnostic only."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import tensorflow_datasets as tfds

DATASETS = ("movi_c/128x128", "movi_e/128x128")
DATA_DIR = "gs://kubric-public/tfds"
EPS = 1e-6
CONVENTIONS = tuple(itertools.product(("wxyz", "xyzw"), (False, True), (-1, 1), (-1, 1), (-1, 1)))


def quat_matrix(q, order):
    q = np.asarray(q, dtype=np.float64)
    if order == "xyzw":
        x, y, z, w = q
    else:
        w, x, y, z = q
    norm = np.linalg.norm([w, x, y, z])
    if norm < EPS:
        raise ValueError("zero quaternion")
    w, x, y, z = np.array([w, x, y, z]) / norm
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ])


def project_box(corners, pos, quat, focal, sensor, height, width,
                order, transpose, forward, sx, sy):
    rotation = quat_matrix(quat, order)
    camera = (np.asarray(corners, dtype=np.float64) -
              np.asarray(pos, dtype=np.float64)) @ (rotation.T if transpose else rotation)
    depth = forward * camera[:, 2]
    if not np.isfinite(camera).all() or np.any(depth <= EPS):
        return None
    sensor_height = sensor * height / width
    x = 0.5 + sx * (camera[:, 0] / depth) * (focal / sensor)
    y = 0.5 + sy * (camera[:, 1] / depth) * (focal / sensor_height)
    return np.array([y.min(), x.min(), y.max(), x.max()])


def convention_key(order, transpose, forward, sx, sy):
    return (order, bool(transpose), int(forward), int(sx), int(sy))


def evaluate_clip(sample):
    video = np.asarray(sample["video"])
    _, height, width = video.shape[:3]
    camera = sample["camera"]
    instances = sample["instances"]
    positions = np.asarray(camera["positions"], dtype=np.float64)
    quaternions = np.asarray(camera["quaternions"], dtype=np.float64)
    focal = float(np.asarray(camera["focal_length"]))
    sensor = float(np.asarray(camera["sensor_width"]))
    boxes3d = np.asarray(instances["bboxes_3d"], dtype=np.float64)
    native_boxes = list(instances["bboxes"])
    native_frames = list(instances["bbox_frames"])
    results = {}
    for order, transpose, forward, sx, sy in CONVENTIONS:
        errors, matched, rejected = [], 0, 0
        for object_index, (object_boxes, object_frames) in enumerate(zip(native_boxes, native_frames)):
            object_boxes = np.asarray(object_boxes, dtype=np.float64)
            object_frames = np.asarray(object_frames, dtype=np.int64)
            for target_box, frame in zip(object_boxes, object_frames):
                predicted = project_box(
                    boxes3d[object_index, frame], positions[frame], quaternions[frame],
                    focal, sensor, height, width, order, transpose, forward, sx, sy
                )
                if predicted is None:
                    rejected += 1
                    continue
                errors.extend(np.abs(predicted - target_box).tolist())
                matched += 1
        if errors:
            values = np.asarray(errors, dtype=np.float64)
            results[convention_key(order, transpose, forward, sx, sy)] = {
                "errors": values, "matched_boxes": matched, "rejected_boxes": rejected
            }
    return {
        "video_shape": list(video.shape),
        "objects": int(boxes3d.shape[0]),
        "native_box_frame_pairs": int(sum(len(x) for x in native_frames)),
        "results": results,
    }


def summarize_dataset(name, clip_count):
    builder = tfds.builder(name, data_dir=DATA_DIR)
    if "validation" not in builder.info.splits:
        raise ValueError("validation split missing")
    dataset = tfds.load(
        name, split="validation", data_dir=DATA_DIR,
        download=False, shuffle_files=False
    )
    aggregate = {key: {"errors": [], "matched_boxes": 0, "rejected_boxes": 0}
                 for key in map(lambda c: convention_key(*c), CONVENTIONS)}
    per_clip = []
    for clip_index, sample in enumerate(tfds.as_numpy(dataset.take(clip_count))):
        clip = evaluate_clip(sample)
        clip_best = None
        for key, result in clip["results"].items():
            aggregate[key]["errors"].extend(result["errors"].tolist())
            aggregate[key]["matched_boxes"] += result["matched_boxes"]
            aggregate[key]["rejected_boxes"] += result["rejected_boxes"]
            mae = float(np.mean(result["errors"]))
            if clip_best is None or mae < clip_best["mae"]:
                clip_best = {"convention": list(key), "mae": mae}
        per_clip.append({
            "clip_index": clip_index,
            "video_shape": clip["video_shape"],
            "objects": clip["objects"],
            "native_box_frame_pairs": clip["native_box_frame_pairs"],
            "best_candidate": clip_best,
        })
    if len(per_clip) != clip_count:
        raise ValueError(f"Requested {clip_count} clips but received {len(per_clip)}")
    ranked = []
    for key, result in aggregate.items():
        if not result["errors"]:
            continue
        errors = np.asarray(result["errors"], dtype=np.float64)
        ranked.append({
            "quaternion_order": key[0],
            "rotation_transposed": key[1],
            "forward_axis_sign": key[2],
            "screen_x_sign": key[3],
            "screen_y_sign": key[4],
            "matched_boxes": result["matched_boxes"],
            "rejected_boxes": result["rejected_boxes"],
            "coordinate_count": int(errors.size),
            "mae": float(errors.mean()),
            "p95": float(np.percentile(errors, 95)),
            "max": float(errors.max()),
        })
    ranked.sort(key=lambda row: (row["mae"], -row["matched_boxes"]))
    best_key = tuple([
        ranked[0]["quaternion_order"], ranked[0]["rotation_transposed"],
        ranked[0]["forward_axis_sign"], ranked[0]["screen_x_sign"],
        ranked[0]["screen_y_sign"]
    ])
    consistency = sum(tuple(x["best_candidate"]["convention"]) == best_key for x in per_clip)
    return {
        "dataset": name,
        "split": "validation",
        "clips_evaluated": len(per_clip),
        "total_native_box_frame_pairs": sum(x["native_box_frame_pairs"] for x in per_clip),
        "best_candidate_wins_per_clip": consistency,
        "per_clip": per_clip,
        "top_candidates": ranked[:8],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clips", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 2 <= args.clips <= 32:
        parser.error("--clips must be between 2 and 32")
    rows = [summarize_dataset(name, args.clips) for name in DATASETS]
    report = {
        "status": "PASS",
        "diagnostic_only": True,
        "clips_per_dataset_requested": args.clips,
        "datasets": rows,
        "interpretation": (
            "Aggregates all native 2D box coordinates across multiple validation clips. "
            "A leading convention is still a hypothesis; no shared projection code is changed."
        ),
        "training_performed": False,
        "model_loaded_or_created": False,
        "optimizer_created": False,
        "checkpoint_written": False,
        "test_split_accessed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
