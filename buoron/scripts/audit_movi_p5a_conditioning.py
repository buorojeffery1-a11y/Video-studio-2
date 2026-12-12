#!/usr/bin/env python3
"""P5-A read-only audit of MOVi-A text-template and reference-crop readiness."""
from __future__ import annotations
import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
import tensorflow_datasets as tfds
from PIL import Image

FIELDS = ("material_label", "shape_label", "size_label")

def scalar(v):
    a = np.asarray(v)
    if a.size != 1:
        raise ValueError(f"Expected scalar label, got {a.shape}")
    v = a.reshape(()).item()
    return v.decode("utf-8", "strict") if isinstance(v, bytes) else str(v)

def describe(instances, object_ids):
    parts = []
    for oid in object_ids[:8]:
        i = oid - 1
        parts.append(
            f"{scalar(instances['size_label'][i])} {scalar(instances['material_label'][i])} "
            f"{scalar(instances['shape_label'][i])} object"
        )
    if not parts:
        return "A synthetic scene with no visible foreground objects."
    return "A synthetic scene containing " + ", ".join(parts) + "."

def inspect(sample, split, index, outdir):
    video = np.asarray(sample["video"])
    segs = np.asarray(sample["segmentations"])
    if segs.ndim == 4 and segs.shape[-1] == 1:
        segs = segs[..., 0]
    inst = sample.get("instances")
    if not isinstance(inst, dict):
        raise ValueError("Missing instances dictionary")
    for f in FIELDS:
        if f not in inst:
            raise ValueError(f"Missing instances.{f}")
    n = len(np.asarray(inst["color"]))
    if video.ndim != 4 or video.shape[-1] != 3:
        raise ValueError(f"Unexpected video shape {video.shape}")
    if segs.ndim != 3 or segs.shape[0] != video.shape[0] or segs.shape[1:3] != video.shape[1:3]:
        raise ValueError(f"Video/segmentation shape mismatch: {video.shape} vs {segs.shape}")
    for f in FIELDS:
        if len(np.asarray(inst[f])) != n:
            raise ValueError(f"Instance metadata length mismatch for {f}")
    ids = sorted(int(x) for x in np.unique(segs) if int(x) != 0)
    if any(x < 1 or x > n for x in ids):
        raise ValueError(f"Segmentation IDs do not map to instances[ID-1]: {ids}, n={n}")
    frame = np.asarray(video[0], dtype=np.uint8)
    crops = []
    crop_dir = outdir / "reference_crops" / split
    crop_dir.mkdir(parents=True, exist_ok=True)
    for oid in ids:
        mask = segs[0] == oid
        if not mask.any():
            # Find the first frame in which this instance is visible.
            visible = np.flatnonzero(np.any(segs == oid, axis=(1, 2)))
            if not len(visible):
                continue
            fi = int(visible[0])
            mask = segs[fi] == oid
            source = np.asarray(video[fi], dtype=np.uint8)
        else:
            fi, source = 0, frame
        ys, xs = np.where(mask)
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        crop = source[y0:y1, x0:x1].copy()
        crop_mask = mask[y0:y1, x0:x1]
        if crop.size == 0 or not crop_mask.any():
            raise ValueError(f"Empty reference crop for object {oid}")
        crop[~crop_mask] = 0
        name = f"{split}_{index:03d}_object_{oid:02d}.png"
        Image.fromarray(crop).save(crop_dir / name)
        crops.append({"object_id": oid, "frame": fi, "crop_file": str(Path("reference_crops") / split / name),
                      "crop_size": [int(crop.shape[1]), int(crop.shape[0])],
                      "material": scalar(inst["material_label"][oid-1]),
                      "shape": scalar(inst["shape_label"][oid-1]),
                      "size": scalar(inst["size_label"][oid-1])})
    prompt = describe(inst, ids)
    return {"split": split, "clip_index": index, "frames": int(video.shape[0]),
            "frame_size": [int(video.shape[2]), int(video.shape[1])],
            "instance_count": n, "visible_object_ids": ids, "prompt_template": prompt,
            "reference_crops": crops}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-clips", type=int, default=16)
    p.add_argument("--validation-clips", type=int, default=4)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    if min(a.train_clips, a.validation_clips) < 1:
        p.error("clip counts must be positive")
    a.output_dir.mkdir(parents=True, exist_ok=True)
    train = tfds.load("movi_a/128x128", split=f"train[:{a.train_clips}]",
                      data_dir="gs://kubric-public/tfds", shuffle_files=False)
    valid = tfds.load("movi_a/128x128", split=f"validation[:{a.validation_clips}]",
                      data_dir="gs://kubric-public/tfds", shuffle_files=False)
    rows = []
    for split, ds, count in (("train", train, a.train_clips),
                             ("validation", valid, a.validation_clips)):
        seen = 0
        for i, sample in enumerate(tfds.as_numpy(ds)):
            rows.append(inspect(sample, split, i, a.output_dir))
            seen += 1
        if seen != count:
            raise RuntimeError(f"{split}: expected {count} clips, saw {seen}")
    material = Counter(); shape = Counter(); size = Counter()
    for row in rows:
        for crop in row["reference_crops"]:
            material[crop["material"]] += 1
            shape[crop["shape"]] += 1
            size[crop["size"]] += 1
    report = {
        "phase": "P5-A", "status": "PASS",
        "training_performed": False, "checkpoint_modified": False,
        "dataset": "MOVi-A synthetic Kubric",
        "clips_audited": len(rows), "train_clips": a.train_clips,
        "validation_clips": a.validation_clips,
        "clip_frame_counts": sorted(set(x["frames"] for x in rows)),
        "frame_sizes": sorted({tuple(x["frame_size"]) for x in rows}),
        "valid_reference_crops": sum(len(x["reference_crops"]) for x in rows),
        "material_counts": dict(material), "shape_counts": dict(shape),
        "size_counts": dict(size), "examples": rows,
        "limitations": [
            "Prompt strings are deterministic templates derived from synthetic object metadata, not human-authored captions.",
            "Reference crops come from synthetic MOVi-A frames and do not establish real-photo identity conditioning.",
            "This is a data-readiness audit only; no neural text encoder, image encoder, or training is included."
        ]
    }
    (a.output_dir / "p5a_audit.json").write_text(json.dumps(report, indent=2))
    (a.output_dir / "P5A_AUDIT.md").write_text(
        "# P5-A Conditioning Data Readiness Audit\n\n"
        f"- Status: {report['status']}\n- Clips audited: {len(rows)}\n"
        f"- Valid reference crops: {report['valid_reference_crops']}\n"
        f"- Prompt examples: {len(rows)}\n\n"
        "This is a read-only synthetic-data audit. It does not train a model or prove free-form language or real-photo understanding.\n"
    )
    print(json.dumps({k: report[k] for k in ("status","clips_audited","valid_reference_crops","material_counts","shape_counts","size_counts")}, indent=2))

if __name__ == "__main__":
    main()
