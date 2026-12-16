#!/usr/bin/env python3
"""Read-only P5-B4A audit of MOVi-A primary-object trajectories and grounded captions."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow_datasets as tfds

DATASET = "movi_a/128x128"
DATA_DIR = "gs://kubric-public/tfds"
LABELS = {
    "color_label": ("blue", "brown", "cyan", "gray", "green", "purple", "red", "yellow"),
    "material_label": ("metal", "rubber"),
    "shape_label": ("cube", "cylinder", "sphere"),
    "size_label": ("small", "large"),
}
MIN_VISIBLE_FRAMES = 6
MIN_ADJACENT_TRANSITIONS = 5
MAX_MISSING_RUN = 1
MIN_NET_DISPLACEMENT = 0.04
MAX_STATIONARY_MEAN_STEP = 0.010
MAX_STATIONARY_NET = 0.020
MIN_STRAIGHTNESS = 0.55
AXIS_DOMINANCE = 1.25
DIRECTIONAL = {"left", "right", "up", "down", "up_left", "up_right", "down_left", "down_right"}


def scalar_label(value, field):
    arr = np.asarray(value)
    if arr.size != 1:
        raise ValueError(f"Expected scalar {field}, got {arr.shape}")
    raw = arr.reshape(()).item()
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", "strict")
    if isinstance(raw, str) and raw in LABELS[field]:
        return raw
    index = int(raw)
    if not 0 <= index < len(LABELS[field]):
        raise ValueError(f"Unknown {field} index: {index}")
    return LABELS[field][index]


def max_missing_run(visible_frames, frame_count):
    visible = set(visible_frames)
    longest = current = 0
    for frame in range(frame_count):
        if frame in visible:
            current = 0
        else:
            current += 1
            longest = max(longest, current)
    return longest


def classify_track(points_by_frame, frame_count):
    """Classify only image-plane movement supported by reliable adjacent observations."""
    visible = sorted(points_by_frame)
    if len(visible) < 2:
        return "insufficient_track", {}
    missing_run = max_missing_run(visible, frame_count)
    adjacent = [
        np.asarray(points_by_frame[b], dtype=np.float64) - np.asarray(points_by_frame[a], dtype=np.float64)
        for a, b in zip(visible, visible[1:]) if b == a + 1
    ]
    first = np.asarray(points_by_frame[visible[0]], dtype=np.float64)
    last = np.asarray(points_by_frame[visible[-1]], dtype=np.float64)
    net = last - first
    net_distance = float(np.linalg.norm(net))
    steps = np.linalg.norm(np.asarray(adjacent), axis=1) if adjacent else np.asarray([], dtype=np.float64)
    path_length = float(steps.sum())
    mean_step = float(steps.mean()) if len(steps) else None
    straightness = net_distance / path_length if path_length > 1e-9 and missing_run == 0 else None

    metrics = {
        "net_dx_normalized": float(net[0]),
        "net_dy_normalized": float(net[1]),
        "net_displacement_normalized": net_distance,
        "adjacent_transition_count": int(len(adjacent)),
        "path_length_from_adjacent_steps": path_length,
        "mean_adjacent_step_normalized": mean_step,
        "straightness_ratio": straightness,
        "max_missing_run": int(missing_run),
    }
    if missing_run > 0:
        return "ambiguous_visibility_gap", metrics

    if net_distance >= MIN_NET_DISPLACEMENT and straightness is not None and straightness >= MIN_STRAIGHTNESS:
        dx, dy = float(net[0]), float(net[1])
        ax, ay = abs(dx), abs(dy)
        if ax >= ay * AXIS_DOMINANCE:
            label = "right" if dx > 0 else "left"
        elif ay >= ax * AXIS_DOMINANCE:
            label = "down" if dy > 0 else "up"
        elif ax >= MIN_NET_DISPLACEMENT * 0.5 and ay >= MIN_NET_DISPLACEMENT * 0.5:
            label = "down_right" if dx > 0 and dy > 0 else (
                "up_right" if dx > 0 else ("down_left" if dy > 0 else "up_left")
            )
        else:
            label = "ambiguous_or_complex"
    elif mean_step is not None and mean_step <= MAX_STATIONARY_MEAN_STEP and net_distance <= MAX_STATIONARY_NET:
        label = "stationary"
    else:
        label = "ambiguous_or_complex"
    return label, metrics


def select_primary_object(objects):
    """Deterministic: most visible frames, then most adjacent transitions, then lowest ID."""
    eligible = [
        obj for obj in objects
        if obj["visible_frame_count"] >= MIN_VISIBLE_FRAMES
        and obj["adjacent_transition_count"] >= MIN_ADJACENT_TRANSITIONS
        and obj["max_missing_run"] <= MAX_MISSING_RUN
    ]
    if not eligible:
        return None
    return sorted(
        eligible,
        key=lambda obj: (-obj["visible_frame_count"], -obj["adjacent_transition_count"], obj["object_id"]),
    )[0]


def motion_phrase(label):
    return {
        "right": "moves right in the image",
        "left": "moves left in the image",
        "up": "moves upward in the image",
        "down": "moves downward in the image",
        "up_left": "moves diagonally up and left in the image",
        "up_right": "moves diagonally up and right in the image",
        "down_left": "moves diagonally down and left in the image",
        "down_right": "moves diagonally down and right in the image",
        "stationary": "stays nearly in the same image position",
    }.get(label)


def inspect_clip(sample, split, clip_index):
    video = np.asarray(sample["video"])
    seg = np.asarray(sample["segmentations"])
    if seg.ndim == 4 and seg.shape[-1] == 1:
        seg = seg[..., 0]
    if video.ndim != 4 or video.shape[-1] != 3:
        raise ValueError(f"{split} clip {clip_index}: invalid video shape {video.shape}")
    if seg.ndim != 3 or seg.shape[0] != video.shape[0] or seg.shape[1:] != video.shape[1:3]:
        raise ValueError(f"{split} clip {clip_index}: video/segmentation mismatch")
    if not np.issubdtype(seg.dtype, np.integer):
        raise ValueError(f"{split} clip {clip_index}: segmentation must be integer")
    instances = sample.get("instances")
    if not isinstance(instances, dict):
        raise ValueError(f"{split} clip {clip_index}: missing instances mapping")
    attrs = {}
    lengths = []
    for field in LABELS:
        if field not in instances:
            raise ValueError(f"{split} clip {clip_index}: missing instances.{field}")
        attrs[field] = np.asarray(instances[field]).reshape(-1)
        lengths.append(len(attrs[field]))
    if len(set(lengths)) != 1:
        raise ValueError(f"{split} clip {clip_index}: instance attribute lengths differ {lengths}")
    if not np.isfinite(video).all():
        raise ValueError(f"{split} clip {clip_index}: RGB contains non-finite values")

    frame_count, height, width = seg.shape
    centers = {}
    for t in range(frame_count):
        for oid in (int(v) for v in np.unique(seg[t]) if int(v) > 0):
            if oid > lengths[0]:
                raise ValueError(f"{split} clip {clip_index}: segmentation ID {oid} exceeds metadata slots {lengths[0]}")
            ys, xs = np.where(seg[t] == oid)
            if len(xs):
                centers.setdefault(oid, {})[t] = (
                    float(xs.mean() / max(width - 1, 1)),
                    float(ys.mean() / max(height - 1, 1)),
                )

    objects = []
    for oid, points in sorted(centers.items()):
        visible = sorted(points)
        label, metrics = classify_track(points, frame_count)
        gaps = frame_count - len(visible)
        max_gap = max_missing_run(visible, frame_count)
        attrs_for_object = {
            field.removesuffix("_label"): scalar_label(attrs[field][oid - 1], field)
            for field in LABELS
        }
        objects.append({
            "object_id": int(oid),
            **attrs_for_object,
            "visible_frame_count": len(visible),
            "visibility_fraction": float(len(visible) / frame_count),
            "visible_frames": visible,
            "missing_frame_count": int(gaps),
            "max_missing_run": int(max_gap),
            "adjacent_transition_count": int(metrics.get("adjacent_transition_count", 0)),
            "motion_class": label,
            "centroid_path_normalized": [
                [round(float(points[t][0]), 6), round(float(points[t][1]), 6)] if t in points else None
                for t in range(frame_count)
            ],
            **metrics,
        })

    primary = select_primary_object(objects)
    eligible_directional = [
        obj for obj in objects
        if obj["visible_frame_count"] >= MIN_VISIBLE_FRAMES
        and obj["adjacent_transition_count"] >= MIN_ADJACENT_TRANSITIONS
        and obj["max_missing_run"] == 0
        and obj["motion_class"] in DIRECTIONAL
    ]
    multiple_moving_ambiguous = False
    if primary and len(eligible_directional) > 1:
        ranked = sorted(eligible_directional, key=lambda obj: (-obj["visible_frame_count"], -obj["adjacent_transition_count"], obj["object_id"]))
        multiple_moving_ambiguous = ranked[0]["visible_frame_count"] - ranked[1]["visible_frame_count"] <= 1

    caption = None
    exclusion_reason = None
    if primary is None:
        exclusion_reason = "no_track_meets_primary_visibility_criteria"
    elif multiple_moving_ambiguous:
        exclusion_reason = "multiple_similarly_visible_moving_objects"
    else:
        phrase = motion_phrase(primary["motion_class"])
        if phrase is None:
            exclusion_reason = primary["motion_class"]
        else:
            noun = f"a {primary['size']} {primary['color']} {primary['material']} {primary['shape']} object"
            caption = f"{noun} {phrase}."

    return {
        "split": split,
        "clip_index": int(clip_index),
        "frame_count": int(frame_count),
        "frame_size": [int(width), int(height)],
        "visible_object_count": len(objects),
        "objects": objects,
        "eligible_primary_object_id": primary["object_id"] if primary else None,
        "eligible_primary_motion_class": primary["motion_class"] if primary else None,
        "multiple_moving_objects_ambiguous": bool(multiple_moving_ambiguous),
        "grounded_motion_caption": caption,
        "caption_exclusion_reason": exclusion_reason,
    }


def load_split(split, count):
    ds = tfds.load(
        DATASET, split=f"{split}[:{count}]", data_dir=DATA_DIR,
        shuffle_files=False, download=False,
    )
    rows = [
        inspect_clip(sample, split, i)
        for i, sample in enumerate(tfds.as_numpy(ds))
    ]
    if len(rows) != count:
        raise RuntimeError(f"{split}: expected {count} clips, received {len(rows)}")
    return rows


def summarize(rows):
    reasons = Counter(row["caption_exclusion_reason"] for row in rows if row["caption_exclusion_reason"])
    motion = Counter(
        row["eligible_primary_motion_class"]
        for row in rows if row["eligible_primary_motion_class"] is not None
    )
    all_objects = [obj for row in rows for obj in row["objects"]]
    eligible = [
        obj for obj in all_objects
        if obj["visible_frame_count"] >= MIN_VISIBLE_FRAMES
        and obj["adjacent_transition_count"] >= MIN_ADJACENT_TRANSITIONS
        and obj["max_missing_run"] <= MAX_MISSING_RUN
    ]
    return {
        "clips": len(rows),
        "clips_with_any_visible_objects": sum(row["visible_object_count"] > 0 for row in rows),
        "clips_with_eligible_primary_object": sum(row["eligible_primary_object_id"] is not None for row in rows),
        "clips_with_grounded_motion_caption": sum(row["grounded_motion_caption"] is not None for row in rows),
        "clips_with_multiple_moving_object_ambiguity": sum(row["multiple_moving_objects_ambiguous"] for row in rows),
        "eligible_object_tracks": len(eligible),
        "eligible_primary_motion_class_counts": dict(sorted(motion.items())),
        "caption_exclusion_reasons": dict(sorted(reasons.items())),
        "primary_caption_coverage_fraction": (
            sum(row["grounded_motion_caption"] is not None for row in rows) / len(rows) if rows else 0.0
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-clips", type=int, default=256)
    parser.add_argument("--validation-clips", type=int, default=64)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if min(args.train_clips, args.validation_clips) < 2:
        parser.error("train and validation clip counts must each be at least 2")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("Read-only audit: loading only MOVi-A train and official validation prefixes.", flush=True)
    train = load_split("train", args.train_clips)
    validation = load_split("validation", args.validation_clips)
    train_keys = {(row["split"], row["clip_index"]) for row in train}
    validation_keys = {(row["split"], row["clip_index"]) for row in validation}
    if not train_keys.isdisjoint(validation_keys):
        raise RuntimeError("Train/official-validation clip key isolation failed")

    report = {
        "phase": "P5-B4A",
        "status": "READ_ONLY_TRAJECTORY_DATA_AUDIT_COMPLETE",
        "dataset": DATASET,
        "train": summarize(train),
        "official_validation": summarize(validation),
        "selection_rule": {
            "eligible_track_min_visible_frames": MIN_VISIBLE_FRAMES,
            "eligible_track_min_adjacent_transitions": MIN_ADJACENT_TRANSITIONS,
            "eligible_track_max_consecutive_missing_frames": MAX_MISSING_RUN,
            "primary_rank_order": ["most_visible_frames", "most_adjacent_transitions", "lowest_object_id"],
            "multiple_moving_object_ambiguity": "exclude caption if two or more fully visible eligible directional tracks differ by at most one visible frame",
        },
        "motion_thresholds": {
            "minimum_net_displacement_normalized": MIN_NET_DISPLACEMENT,
            "maximum_stationary_mean_adjacent_step": MAX_STATIONARY_MEAN_STEP,
            "maximum_stationary_net_displacement": MAX_STATIONARY_NET,
            "minimum_straightness_ratio": MIN_STRAIGHTNESS,
            "axis_dominance_ratio": AXIS_DOMINANCE,
        },
        "coordinate_convention": "centroids normalized to [0,1]; x increases right; y increases down",
        "safeguards": {
            "training_performed": False,
            "model_loaded_or_created": False,
            "optimizer_created": False,
            "checkpoint_written_or_modified": False,
            "checkpoint_promoted": False,
            "tfds_test_split_accessed": False,
            "splits_read": ["train", "validation"],
        },
        "limitations": [
            "MOVi-A is synthetic; this audit does not establish real-world generalization.",
            "Centroid paths are image-plane measurements and are not camera-motion compensated.",
            "A dataset instance ID is treated as a within-clip track identity, not a semantic identity guarantee.",
            "Single-primary-object captions do not represent multi-object interactions.",
            "Direction captions describe image-plane translation, not actions such as walking, running, or jumping.",
            "A successful data audit does not demonstrate that a video generator follows the captions.",
        ],
        "train_examples": train[:8],
        "official_validation_examples": validation[:8],
    }
    (args.output_dir / "p5b4a_trajectory_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output_dir / "p5b4a_train_clip_tracks.json").write_text(json.dumps(train, indent=2) + "\n")
    (args.output_dir / "p5b4a_validation_clip_tracks.json").write_text(json.dumps(validation, indent=2) + "\n")

    lines = [
        "# P5-B4A MOVi Trajectory Data Audit", "",
        "- Status: read-only audit complete",
        "- Training performed: no",
        "- Model or optimizer created: no",
        "- Checkpoint changed or promoted: no",
        "- TFDS test split accessed: no", "",
        "## Training split", "",
        f"- Clips audited: {report['train']['clips']}",
        f"- Eligible primary tracks: {report['train']['clips_with_eligible_primary_object']}",
        f"- Grounded primary-motion captions: {report['train']['clips_with_grounded_motion_caption']}",
        f"- Caption coverage: {report['train']['primary_caption_coverage_fraction']:.1%}",
        f"- Ambiguous multi-object clips: {report['train']['clips_with_multiple_moving_object_ambiguity']}",
        f"- Motion classes: {report['train']['eligible_primary_motion_class_counts']}",
        f"- Exclusions: {report['train']['caption_exclusion_reasons']}", "",
        "## Official validation split", "",
        f"- Clips audited: {report['official_validation']['clips']}",
        f"- Eligible primary tracks: {report['official_validation']['clips_with_eligible_primary_object']}",
        f"- Grounded primary-motion captions: {report['official_validation']['clips_with_grounded_motion_caption']}",
        f"- Caption coverage: {report['official_validation']['primary_caption_coverage_fraction']:.1%}",
        f"- Ambiguous multi-object clips: {report['official_validation']['clips_with_multiple_moving_object_ambiguity']}",
        f"- Motion classes: {report['official_validation']['eligible_primary_motion_class_counts']}",
        f"- Exclusions: {report['official_validation']['caption_exclusion_reasons']}", "",
        "## Limitations", "",
    ]
    lines.extend(f"- {item}" for item in report["limitations"])
    (args.output_dir / "P5B4A_AUDIT_REPORT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({
        "phase": report["phase"],
        "status": report["status"],
        "train": report["train"],
        "official_validation": report["official_validation"],
        "safeguards": report["safeguards"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
