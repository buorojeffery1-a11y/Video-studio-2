#!/usr/bin/env python3
"""P5-A read-only audit of MOVi-A text templates and reference-crop readiness."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow_datasets as tfds
from PIL import Image

# MOVi-A ClassLabel index order, as defined by Google's Kubric TFDS builder.
LABELS = {
    "shape_label": ("cube", "cylinder", "sphere"),
    "size_label": ("small", "large"),
    "material_label": ("metal", "rubber"),
    "color_label": ("blue", "brown", "cyan", "gray", "green", "purple", "red", "yellow"),
}


def label_name(value, field):
    """Convert a TFDS ClassLabel index (or decoded name) to readable text."""
    names = LABELS[field]
    arr = np.asarray(value)
    if arr.size != 1:
        raise ValueError(f"Expected scalar {field}, got shape {arr.shape}")
    raw = arr.reshape(()).item()
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", "strict")
    if isinstance(raw, str) and raw in names:
        return raw
    try:
        index = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Unknown {field} value: {raw!r}") from exc
    if index < 0 or index >= len(names):
        raise ValueError(f"{field} index {index} outside 0..{len(names)-1}")
    return names[index]


def describe(instances, object_ids):
    parts = []
    for oid in object_ids[:8]:
        i = oid - 1
        color = label_name(instances["color_label"][i], "color_label")
        size = label_name(instances["size_label"][i], "size_label")
        material = label_name(instances["material_label"][i], "material_label")
        shape = label_name(instances["shape_label"][i], "shape_label")
        parts.append(f"a {size} {color} {material} {shape}")
    if not parts:
        return "A synthetic scene with no visible foreground objects."
    if len(parts) == 1:
        return f"A synthetic scene containing {parts[0]}."
    return "A synthetic scene containing " + ", ".join(parts[:-1]) + f", and {parts[-1]}."


def inspect(sample, split, index, output_dir):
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
    ids = sorted(int(x) for x in np.unique(segs) if int(x) != 0)
    if any(oid < 1 or oid > count for oid in ids):
        raise ValueError(f"Segmentation IDs do not map to instances[ID-1]: {ids}, count={count}")

    crop_dir = output_dir / "reference_crops" / split
    crop_dir.mkdir(parents=True, exist_ok=True)
    crops = []
    for oid in ids:
        visible = np.flatnonzero(np.any(segs == oid, axis=(1, 2)))
        if not len(visible):
            continue
        frame_index = int(visible[0])
        mask = segs[frame_index] == oid
        ys, xs = np.where(mask)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        crop = np.asarray(video[frame_index], dtype=np.uint8)[y0:y1, x0:x1].copy()
        crop_mask = mask[y0:y1, x0:x1]
        if crop.size == 0 or not crop_mask.any():
            raise ValueError(f"Empty reference crop for object {oid}")
        crop[~crop_mask] = 0
        filename = f"{split}_{index:03d}_object_{oid:02d}.png"
        Image.fromarray(crop).save(crop_dir / filename)
        crops.append({
            "object_id": oid,
            "frame": frame_index,
            "crop_file": str(Path("reference_crops") / split / filename),
            "crop_size": [int(crop.shape[1]), int(crop.shape[0])],
            "color": label_name(instances["color_label"][oid - 1], "color_label"),
            "material": label_name(instances["material_label"][oid - 1], "material_label"),
            "shape": label_name(instances["shape_label"][oid - 1], "shape_label"),
            "size": label_name(instances["size_label"][oid - 1], "size_label"),
        })
    return {
        "split": split,
        "clip_index": index,
        "frames": int(video.shape[0]),
        "frame_size": [int(video.shape[2]), int(video.shape[1])],
        "instance_count": count,
        "visible_object_ids": ids,
        "prompt_template": describe(instances, ids),
        "reference_crops": crops,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-clips", type=int, default=16)
    parser.add_argument("--validation-clips", type=int, default=4)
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
    rows = []
    for split, dataset, expected in (
        ("train", train, args.train_clips),
        ("validation", validation, args.validation_clips),
    ):
        seen = 0
        for i, sample in enumerate(tfds.as_numpy(dataset)):
            rows.append(inspect(sample, split, i, args.output_dir))
            seen += 1
        if seen != expected:
            raise RuntimeError(f"{split}: expected {expected} clips, saw {seen}")

    counts = {field: Counter() for field in LABELS}
    for row in rows:
        for crop in row["reference_crops"]:
            counts["color_label"][crop["color"]] += 1
            counts["material_label"][crop["material"]] += 1
            counts["shape_label"][crop["shape"]] += 1
            counts["size_label"][crop["size"]] += 1

    report = {
        "phase": "P5-A",
        "status": "PASS",
        "training_performed": False,
        "checkpoint_modified": False,
        "dataset": "MOVi-A synthetic Kubric",
        "clips_audited": len(rows),
        "train_clips": args.train_clips,
        "validation_clips": args.validation_clips,
        "clip_frame_counts": sorted({r["frames"] for r in rows}),
        "frame_sizes": sorted({tuple(r["frame_size"]) for r in rows}),
        "valid_reference_crops": sum(len(r["reference_crops"]) for r in rows),
        "attribute_counts": {k: dict(v) for k, v in counts.items()},
        "examples": rows,
        "limitations": [
            "Prompts are deterministic descriptions from synthetic MOVi-A ClassLabel metadata, not human-authored captions.",
            "Reference crops come from synthetic MOVi-A frames and do not establish real-photo identity conditioning.",
            "This is a data-readiness audit only; no text encoder, image encoder, or model training is included.",
        ],
    }
    (args.output_dir / "p5a_audit.json").write_text(json.dumps(report, indent=2))
    summary = (
        "# P5-A Conditioning Data Readiness Audit\n\n"
        f"- Status: PASS\n- Clips audited: {len(rows)}\n"
        f"- Valid reference crops: {report['valid_reference_crops']}\n"
        f"- Readable prompt examples: {len(rows)}\n\n"
        "Example prompt:\n\n"
        f"> {rows[0]['prompt_template']}\n\n"
        "Read-only synthetic-data audit; no model training or proof of free-form language/real-photo understanding.\n"
    )
    (args.output_dir / "P5A_AUDIT.md").write_text(summary)
    print(json.dumps({
        "status": report["status"],
        "clips_audited": report["clips_audited"],
        "valid_reference_crops": report["valid_reference_crops"],
        "example_prompt": rows[0]["prompt_template"],
        "attribute_counts": report["attribute_counts"],
    }, indent=2))


if __name__ == "__main__":
    main()
