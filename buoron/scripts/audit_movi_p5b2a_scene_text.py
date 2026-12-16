#!/usr/bin/env python3
"""Read-only P5-B2A audit of MOVi-A scene-text coverage and spatial labels."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow_datasets as tfds

LABELS = {
    "shape_label": ("cube", "cylinder", "sphere"),
    "size_label": ("small", "large"),
    "material_label": ("metal", "rubber"),
    "color_label": ("blue", "brown", "cyan", "gray", "green", "purple", "red", "yellow"),
}


def label_name(value, field):
    arr = np.asarray(value)
    if arr.size != 1:
        raise ValueError(f"Expected scalar {field}, got shape {arr.shape}")
    raw = arr.reshape(()).item()
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", "strict")
    names = LABELS[field]
    if isinstance(raw, str) and raw in names:
        return raw
    try:
        index = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Unknown {field} value: {raw!r}") from exc
    if not 0 <= index < len(names):
        raise ValueError(f"{field} index {index} outside 0..{len(names)-1}")
    return names[index]


def spatial_bin(value: float, axis: str) -> str:
    if not np.isfinite(value):
        raise ValueError(f"Non-finite {axis} centroid")
    if value < 1.0 / 3.0:
        return "left" if axis == "x" else "upper"
    if value < 2.0 / 3.0:
        return "centre" if axis == "x" else "middle"
    return "right" if axis == "x" else "lower"


def scene_for_sample(sample, split: str, clip_index: int):
    video = np.asarray(sample["video"])
    segs = np.asarray(sample["segmentations"])
    if segs.ndim == 4 and segs.shape[-1] == 1:
        segs = segs[..., 0]
    instances = sample.get("instances")
    if not isinstance(instances, dict):
        raise ValueError("Missing instances dictionary")
    for field in LABELS:
        if field not in instances:
            raise ValueError(f"Missing instances.{field}")
    count = len(np.asarray(instances["color"]))
    if video.ndim != 4 or video.shape[-1] != 3:
        raise ValueError(f"Unexpected video shape {video.shape}")
    if segs.ndim != 3 or segs.shape[0] != video.shape[0] or segs.shape[1:3] != video.shape[1:3]:
        raise ValueError(f"Video/segmentation mismatch: {video.shape} vs {segs.shape}")
    for field in LABELS:
        if len(np.asarray(instances[field])) != count:
            raise ValueError(f"Instance metadata length mismatch for {field}")

    # Select the earliest frame with the greatest number of visible objects.
    frame_ids = []
    for frame_index, mask in enumerate(segs):
        ids = [int(x) for x in np.unique(mask) if int(x) != 0]
        frame_ids.append((len(ids), frame_index, ids))
    _, frame_index, ids = max(frame_ids, key=lambda item: (item[0], -item[1]))
    if any(oid < 1 or oid > count for oid in ids):
        raise ValueError(f"Segmentation IDs do not map to instances[ID-1]: {ids}, count={count}")

    height, width = segs.shape[1:3]
    objects = []
    for oid in ids:
        ys, xs = np.where(segs[frame_index] == oid)
        if not len(xs):
            continue
        x = float(xs.mean()) / max(width - 1, 1)
        y = float(ys.mean()) / max(height - 1, 1)
        color = label_name(instances["color_label"][oid - 1], "color_label")
        material = label_name(instances["material_label"][oid - 1], "material_label")
        shape = label_name(instances["shape_label"][oid - 1], "shape_label")
        size = label_name(instances["size_label"][oid - 1], "size_label")
        horizontal, vertical = spatial_bin(x, "x"), spatial_bin(y, "y")
        objects.append({
            "object_id": oid, "color": color, "material": material,
            "shape": shape, "size": size, "horizontal": horizontal,
            "vertical": vertical, "centroid_normalized": [round(x, 4), round(y, 4)],
            "visible_pixels": int(len(xs)),
        })

    objects.sort(key=lambda obj: (obj["vertical"], obj["horizontal"], obj["object_id"]))
    if not objects:
        prompt = "A synthetic scene with no visible foreground objects."
    else:
        phrases = [
            f"a {obj['size']} {obj['color']} {obj['material']} {obj['shape']} "
            f"in the {obj['vertical']} area near the {obj['horizontal']}"
            for obj in objects
        ]
        prompt = "A synthetic scene containing " + "; ".join(phrases) + "."

    return {
        "split": split, "clip_index": clip_index, "selected_frame": frame_index,
        "frame_count": int(video.shape[0]), "frame_size": [int(width), int(height)],
        "visible_object_count": len(objects), "objects": objects,
        "prompt": prompt,
    }


def audit_split(name, dataset, expected):
    rows = []
    for i, sample in enumerate(tfds.as_numpy(dataset)):
        rows.append(scene_for_sample(sample, name, i))
    if len(rows) != expected:
        raise RuntimeError(f"{name}: expected {expected} clips, received {len(rows)}")
    return rows


def summarize(rows):
    objects = [obj for row in rows for obj in row["objects"]]
    prompts = [row["prompt"] for row in rows]
    attr_combos = Counter(
        f'{o["color"]}|{o["material"]}|{o["shape"]}|{o["size"]}' for o in objects
    )
    positions = Counter(f'{o["vertical"]}|{o["horizontal"]}' for o in objects)
    object_counts = Counter(str(row["visible_object_count"]) for row in rows)
    return {
        "clips": len(rows), "objects": len(objects),
        "object_count_per_scene": dict(sorted(object_counts.items(), key=lambda kv: int(kv[0]))),
        "attribute_combinations": dict(sorted(attr_combos.items())),
        "spatial_bins": dict(sorted(positions.items())),
        "unique_scene_prompts": len(set(prompts)),
        "duplicate_scene_prompts": len(prompts) - len(set(prompts)),
        "empty_scenes": sum(row["visible_object_count"] == 0 for row in rows),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-clips", type=int, default=32)
    parser.add_argument("--validation-clips", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if min(args.train_clips, args.validation_clips) < 1:
        parser.error("clip counts must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train = tfds.load(
        "movi_a/128x128", split=f"train[:{args.train_clips}]",
        data_dir="gs://kubric-public/tfds", shuffle_files=False,
    )
    validation = tfds.load(
        "movi_a/128x128", split=f"validation[:{args.validation_clips}]",
        data_dir="gs://kubric-public/tfds", shuffle_files=False,
    )
    train_rows = audit_split("train", train, args.train_clips)
    validation_rows = audit_split("official_validation", validation, args.validation_clips)

    report = {
        "phase": "P5-B2A", "status": "PASS",
        "training_performed": False, "checkpoint_modified": False,
        "test_split_accessed": False, "dataset": "MOVi-A synthetic Kubric",
        "prompt_method": "ClassLabel metadata plus 2D segmentation-centroid spatial bins",
        "frame_selection": "earliest frame with maximum visible object count per clip",
        "train": summarize(train_rows),
        "official_validation": summarize(validation_rows),
        "train_examples": train_rows[:8],
        "validation_examples": validation_rows[:4],
        "limitations": [
            "Descriptions are deterministic templates from synthetic labels, not human-authored captions.",
            "Left/centre/right and upper/middle/lower relations are estimated from 2D segmentation centroids.",
            "This audits data coverage only; it does not demonstrate text-to-image or text-to-video generation.",
            "Only the requested prefixes of MOVi-A train and official validation were read; TFDS test was not loaded.",
        ],
    }
    (args.output_dir / "p5b2a_audit.json").write_text(json.dumps(report, indent=2))
    lines = [
        "# P5-B2A Scene-Text Data Audit", "",
        f"- Status: {report['status']}",
        f"- Training performed: {report['training_performed']}",
        f"- Checkpoint modified: {report['checkpoint_modified']}",
        f"- TFDS test split accessed: {report['test_split_accessed']}", "",
        "## Coverage",
        f"- Training clips / objects: {report['train']['clips']} / {report['train']['objects']}",
        f"- Training unique prompts: {report['train']['unique_scene_prompts']}",
        f"- Training duplicate prompts: {report['train']['duplicate_scene_prompts']}",
        f"- Official validation clips / objects: {report['official_validation']['clips']} / {report['official_validation']['objects']}",
        f"- Validation unique prompts: {report['official_validation']['unique_scene_prompts']}",
        "", "## Example prompts", "",
    ]
    lines.extend(f"- [{r['split']} clip {r['clip_index']}]: {r['prompt']}" for r in train_rows[:4])
    lines += ["", "## Limitations", ""] + [f"- {item}" for item in report["limitations"]]
    (args.output_dir / "P5B2A_AUDIT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({
        "status": report["status"], "train": report["train"],
        "official_validation": report["official_validation"],
        "example_prompt": train_rows[0]["prompt"],
    }, indent=2))


if __name__ == "__main__":
    main()
