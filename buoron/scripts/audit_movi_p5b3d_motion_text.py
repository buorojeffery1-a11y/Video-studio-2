#!/usr/bin/env python3
"""Read-only P5-B3D audit: derive conservative motion captions from MOVi-A tracks."""
from __future__ import annotations
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow_datasets as tfds
from PIL import Image, ImageDraw

DATASET = "movi_a/128x128"
DATA_DIR = "gs://kubric-public/tfds"
LABELS = {
    "color_label": ("blue", "brown", "cyan", "gray", "green", "purple", "red", "yellow"),
    "material_label": ("metal", "rubber"),
    "shape_label": ("cube", "cylinder", "sphere"),
    "size_label": ("small", "large"),
}
# Thresholds are normalized to image width/height, not world-space units.
MIN_NET_DISPLACEMENT = 0.04
MAX_STATIONARY_STEP = 0.010
MAX_STATIONARY_NET = 0.020
MIN_STRAIGHTNESS = 0.55
AXIS_DOMINANCE = 1.25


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


def classify_track(points):
    """Return a conservative image-plane label and supporting measurements."""
    if len(points) < 2:
        return "insufficient_track", {}
    delta = np.diff(np.asarray(points, dtype=np.float64), axis=0)
    steps = np.linalg.norm(delta, axis=1)
    net = np.asarray(points[-1], dtype=np.float64) - np.asarray(points[0], dtype=np.float64)
    net_distance = float(np.linalg.norm(net))
    path_length = float(steps.sum())
    straightness = net_distance / path_length if path_length > 1e-9 else 0.0
    mean_step = float(steps.mean()) if len(steps) else 0.0
    dx, dy = float(net[0]), float(net[1])
    label = "ambiguous_or_complex"
    if net_distance >= MIN_NET_DISPLACEMENT and straightness >= MIN_STRAIGHTNESS:
        ax, ay = abs(dx), abs(dy)
        if ax >= ay * AXIS_DOMINANCE:
            label = "right" if dx > 0 else "left"
        elif ay >= ax * AXIS_DOMINANCE:
            # Image coordinates increase downward.
            label = "down" if dy > 0 else "up"
        elif ax >= MIN_NET_DISPLACEMENT * 0.5 and ay >= MIN_NET_DISPLACEMENT * 0.5:
            label = "down_right" if dx > 0 and dy > 0 else (
                "up_right" if dx > 0 else ("down_left" if dy > 0 else "up_left")
            )
    elif mean_step <= MAX_STATIONARY_STEP and net_distance <= MAX_STATIONARY_NET:
        label = "stationary"
    return label, {
        "net_dx_normalized": dx,
        "net_dy_normalized": dy,
        "net_displacement_normalized": net_distance,
        "path_length_normalized": path_length,
        "straightness_ratio": straightness,
        "mean_adjacent_step_normalized": mean_step,
    }


def motion_phrase(label):
    phrases = {
        "right": "shifts right in the frame",
        "left": "shifts left in the frame",
        "up": "shifts upward in the frame",
        "down": "shifts downward in the frame",
        "down_right": "shifts diagonally down and right in the frame",
        "up_right": "shifts diagonally up and right in the frame",
        "down_left": "shifts diagonally down and left in the frame",
        "up_left": "shifts diagonally up and left in the frame",
        "stationary": "stays nearly in the same image position",
        "ambiguous_or_complex": "has an unclear or changing image-plane path",
        "insufficient_track": "has insufficient visible frames to classify motion",
    }
    return phrases[label]


def inspect_clip(sample, split, clip_index):
    video = np.asarray(sample["video"])
    seg = np.asarray(sample["segmentations"])
    if seg.ndim == 4 and seg.shape[-1] == 1:
        seg = seg[..., 0]
    if video.ndim != 4 or video.shape[-1] != 3:
        raise ValueError(f"{split} clip {clip_index}: invalid video shape {video.shape}")
    if seg.ndim != 3 or seg.shape[0] != video.shape[0] or seg.shape[1:] != video.shape[1:3]:
        raise ValueError(f"{split} clip {clip_index}: video/segmentation mismatch")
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
        raise ValueError(f"{split} clip {clip_index}: attribute lengths differ {lengths}")
    slots = lengths[0]
    if not np.issubdtype(seg.dtype, np.integer):
        raise ValueError(f"{split} clip {clip_index}: segmentation is not integer")
    if not np.isfinite(video).all():
        raise ValueError(f"{split} clip {clip_index}: RGB contains non-finite values")

    height, width = seg.shape[1:]
    centers = {}
    visible_by_frame = []
    for frame_index in range(seg.shape[0]):
        ids = [int(x) for x in np.unique(seg[frame_index]) if int(x) > 0]
        frame_ids = set()
        for object_id in ids:
            if object_id > slots:
                raise ValueError(f"{split} clip {clip_index}: object ID {object_id} exceeds {slots} slots")
            ys, xs = np.where(seg[frame_index] == object_id)
            if len(xs):
                centers[(frame_index, object_id)] = (
                    float(xs.mean() / max(width - 1, 1)),
                    float(ys.mean() / max(height - 1, 1)),
                )
                frame_ids.add(object_id)
        visible_by_frame.append(frame_ids)

    object_rows = []
    caption_parts = []
    for object_id in sorted(set().union(*visible_by_frame) if visible_by_frame else set()):
        visible_frames = [i for i, ids in enumerate(visible_by_frame) if object_id in ids]
        points = [centers[(i, object_id)] for i in visible_frames]
        label, metrics = classify_track(points)
        attr = {
            field.removesuffix("_label"): scalar_label(attrs[field][object_id - 1], field)
            for field in LABELS
        }
        gaps = sum(1 for a, b in zip(visible_frames, visible_frames[1:]) if b > a + 1)
        noun = f"a {attr['size']} {attr['color']} {attr['material']} {attr['shape']}"
        caption = f"{noun} (object ID {object_id}) {motion_phrase(label)}"
        caption_parts.append(caption)
        object_rows.append({
            "object_id": object_id,
            **attr,
            "visible_frame_count": len(visible_frames),
            "first_visible_frame": visible_frames[0],
            "last_visible_frame": visible_frames[-1],
            "visibility_gap_count": gaps,
            "motion_class": label,
            "caption": caption,
            "centroid_path_normalized": [[round(x, 6), round(y, 6)] for x, y in points],
            **metrics,
        })
    full_caption = (
        "A synthetic scene: " + "; ".join(caption_parts) + "."
        if caption_parts else
        "A synthetic scene with no visible foreground object tracks."
    )
    return {
        "split": split,
        "source_clip_index": clip_index,
        "frame_count": int(video.shape[0]),
        "frame_height": int(video.shape[1]),
        "frame_width": int(video.shape[2]),
        "visible_object_count": len(object_rows),
        "caption": full_caption,
        "objects": object_rows,
    }, video, centers


def summarize(rows):
    classes = Counter()
    object_counts = []
    visibility_gaps = 0
    displacement_values = []
    for row in rows:
        object_counts.append(row["visible_object_count"])
        for obj in row["objects"]:
            classes[obj["motion_class"]] += 1
            visibility_gaps += obj["visibility_gap_count"]
            if "net_displacement_normalized" in obj:
                displacement_values.append(obj["net_displacement_normalized"])
    captions = [r["caption"] for r in rows]
    duplicate_count = len(captions) - len(set(captions))
    return {
        "clips": len(rows),
        "clips_with_visible_tracks": sum(r["visible_object_count"] > 0 for r in rows),
        "clips_with_at_least_one_classified_motion": sum(
            any(o["motion_class"] in {"left", "right", "up", "down", "down_left", "down_right", "up_left", "up_right"}
                for o in r["objects"]) for r in rows
        ),
        "objects_tracked": sum(object_counts),
        "objects_per_clip_min": min(object_counts) if object_counts else 0,
        "objects_per_clip_max": max(object_counts) if object_counts else 0,
        "motion_class_counts": dict(sorted(classes.items())),
        "visibility_gaps_between_observations": visibility_gaps,
        "duplicate_full_captions": duplicate_count,
        "mean_net_displacement_normalized": float(np.mean(displacement_values)) if displacement_values else None,
        "caption_coverage_fraction": (
            sum(r["visible_object_count"] > 0 for r in rows) / len(rows) if rows else 0.0
        ),
    }


def save_contact_sheet(rows, videos, centers, path, max_clips=12):
    """Small human-review sheet: sampled RGB frames with same-ID centroid paths."""
    selected = rows[:max_clips]
    if not selected:
        return
    thumb = 72
    frames_per_row = 8
    label_h = 30
    row_h = thumb + label_h
    canvas = Image.new("RGB", (frames_per_row * thumb, len(selected) * row_h), "white")
    draw = ImageDraw.Draw(canvas)
    palette = [(230, 50, 50), (30, 130, 230), (30, 170, 90), (180, 90, 200),
               (230, 140, 20), (20, 160, 170), (120, 80, 40), (100, 100, 100)]
    for row_index, row in enumerate(selected):
        video = videos[row_index]
        y0 = row_index * row_h
        draw.text((2, y0 + 1), f"{row['split']} clip {row['source_clip_index']}: {row['caption'][:115]}", fill="black")
        frame_indices = np.linspace(0, len(video) - 1, frames_per_row, dtype=np.int32)
        for panel, frame_index in enumerate(frame_indices):
            rgb = np.asarray(video[int(frame_index)], dtype=np.float32)
            if rgb.size and float(np.nanmax(rgb)) <= 1.5:
                rgb = rgb * 255.0
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
            frame = Image.fromarray(rgb).resize((thumb, thumb))
            canvas.paste(frame, (panel * thumb, y0 + label_h))
            overlay = ImageDraw.Draw(canvas)
            for obj_index, obj in enumerate(row["objects"]):
                oid = obj["object_id"]
                key = (int(frame_index), oid)
                if key in centers[row_index]:
                    x, y = centers[row_index][key]
                    px = panel * thumb + int(x * (thumb - 1))
                    py = y0 + label_h + int(y * (thumb - 1))
                    color = palette[(oid - 1) % len(palette)]
                    overlay.ellipse((px - 3, py - 3, px + 3, py + 3), fill=color, outline="white")
                    overlay.text((px + 3, py), str(oid), fill=color)
    canvas.save(path)


def load_split(split, count):
    ds = tfds.load(DATASET, split=f"{split}[:{count}]", data_dir=DATA_DIR,
                   shuffle_files=False, download=False)
    rows, videos, center_maps = [], [], []
    for index, sample in enumerate(tfds.as_numpy(ds)):
        if index >= count:
            break
        row, video, centers = inspect_clip(sample, split, index)
        rows.append(row)
        videos.append(video)
        center_maps.append(centers)
        print(f"AUDITED {split} clip {index + 1}/{count}", flush=True)
    if len(rows) != count:
        raise RuntimeError(f"{split}: expected {count} clips, received {len(rows)}")
    return rows, videos, center_maps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-clips", type=int, default=256)
    parser.add_argument("--validation-clips", type=int, default=64)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if min(args.train_clips, args.validation_clips) < 2:
        parser.error("train and validation clip counts must each be at least 2")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading only named MOVi-A train and official validation prefixes; no model is created.", flush=True)
    train, train_videos, train_centers = load_split("train", args.train_clips)
    validation, val_videos, val_centers = load_split("validation", args.validation_clips)
    train_keys = {("train", r["source_clip_index"]) for r in train}
    validation_keys = {("validation", r["source_clip_index"]) for r in validation}
    split_isolation = train_keys.isdisjoint(validation_keys)
    if not split_isolation:
        raise RuntimeError("Clip-level split isolation failed")

    train_summary = summarize(train)
    validation_summary = summarize(validation)
    all_rows = train + validation
    all_objects = [o for r in all_rows for o in r["objects"]]
    report = {
        "phase": "P5-B3D",
        "status": "PASS",
        "dataset": DATASET,
        "train": train_summary,
        "official_validation": validation_summary,
        "clip_level_split_isolation_passed": split_isolation,
        "all_motion_class_counts": dict(sorted(Counter(o["motion_class"] for o in all_objects).items())),
        "caption_examples": {
            "train": [r["caption"] for r in train[:8]],
            "official_validation": [r["caption"] for r in validation[:8]],
        },
        "safeguards": {
            "training_performed": False,
            "model_loaded_or_created": False,
            "optimizer_created": False,
            "checkpoint_written": False,
            "checkpoint_promoted": False,
            "tfds_test_split_accessed": False,
            "splits_read": ["train", "validation"],
        },
        "method": {
            "identity": "same MOVi segmentation object ID across frames",
            "position": "per-frame segmentation centroid normalized to image width and height",
            "direction": "image-plane displacement from first to last visible centroid, gated by net distance and path straightness",
            "stationary": "low mean adjacent centroid step and low net displacement",
            "depth_motion": "not inferred",
            "action_verbs": "walking/running/jumping/interacting are never inferred",
            "thresholds": {
                "minimum_net_displacement": MIN_NET_DISPLACEMENT,
                "maximum_stationary_mean_step": MAX_STATIONARY_STEP,
                "maximum_stationary_net_displacement": MAX_STATIONARY_NET,
                "minimum_straightness_ratio": MIN_STRAIGHTNESS,
                "axis_dominance_ratio": AXIS_DOMINANCE,
            },
        },
        "limitations": [
            "MOVi-A is synthetic; success does not establish real-world generalization.",
            "Direction is image-plane movement, not world-space or camera-compensated movement.",
            "Segmentation IDs are treated as dataset track identities; this does not prove semantic identity outside the clip.",
            "Centroid movement can be affected by object rotation, occlusion, camera motion, and segmentation shape changes.",
            "Ambiguous and insufficient tracks are retained as such; they are not forced into a direction class.",
            "Contact sheets are for human review and are not automatically judged by this script.",
            "A successful caption audit does not demonstrate that a generator understands the captions.",
        ],
    }
    (args.output_dir / "p5b3d_motion_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output_dir / "p5b3d_train_clip_captions.json").write_text(json.dumps(train, indent=2) + "\n")
    (args.output_dir / "p5b3d_validation_clip_captions.json").write_text(json.dumps(validation, indent=2) + "\n")
    save_contact_sheet(train, train_videos, train_centers, args.output_dir / "p5b3d_train_review.png")
    save_contact_sheet(validation, val_videos, val_centers, args.output_dir / "p5b3d_validation_review.png")

    lines = [
        "# P5-B3D Grounded Motion-Text Audit", "",
        "- Status: PASS (read-only data audit)",
        "- Training performed: No",
        "- Model/checkpoint loaded or changed: No",
        "- TFDS test split accessed: No",
        f"- Train clips: {train_summary['clips']}",
        f"- Official validation clips: {validation_summary['clips']}",
        f"- Train tracked objects: {train_summary['objects_tracked']}",
        f"- Validation tracked objects: {validation_summary['objects_tracked']}",
        f"- Train motion classes: {train_summary['motion_class_counts']}",
        f"- Validation motion classes: {validation_summary['motion_class_counts']}",
        f"- Clip-level split isolation: {split_isolation}", "",
        "## Review required", "",
        "Inspect p5b3d_train_review.png and p5b3d_validation_review.png. Captions are hypotheses grounded in image-plane centroid tracks, not verified semantic descriptions.", "",
        "## Limitations", "",
    ]
    lines += [f"- {item}" for item in report["limitations"]]
    (args.output_dir / "P5B3D_AUDIT_REPORT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
