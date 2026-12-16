#!/usr/bin/env python3
"""Read-only P5-B3A temporal audit of MOVi-A clips; no model training."""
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

def scalar_label(value, field):
    arr = np.asarray(value)
    if arr.size != 1:
        raise ValueError(f"Expected scalar {field}, got {arr.shape}")
    raw = arr.reshape(()).item()
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", "strict")
    if isinstance(raw, str) and raw in LABELS[field]:
        return raw
    idx = int(raw)
    if not 0 <= idx < len(LABELS[field]):
        raise ValueError(f"Unknown {field} index: {idx}")
    return LABELS[field][idx]

def normalize_video(sample, clip_index, split):
    video = np.asarray(sample["video"])
    seg = np.asarray(sample["segmentations"])
    if video.ndim != 4 or video.shape[-1] != 3:
        raise ValueError(f"{split} clip {clip_index}: unexpected video shape {video.shape}")
    if seg.ndim == 4 and seg.shape[-1] == 1:
        seg = seg[..., 0]
    if seg.ndim != 3 or seg.shape[0] != video.shape[0] or seg.shape[1:3] != video.shape[1:3]:
        raise ValueError(f"{split} clip {clip_index}: video/segmentation mismatch {video.shape} vs {seg.shape}")
    inst = sample.get("instances")
    if not isinstance(inst, dict):
        raise ValueError(f"{split} clip {clip_index}: missing instances metadata")
    attrs = {}
    lengths = []
    for field in LABELS:
        if field not in inst:
            raise ValueError(f"{split} clip {clip_index}: missing instances.{field}")
        vals = np.asarray(inst[field]).reshape(-1)
        attrs[field] = vals
        lengths.append(len(vals))
    if len(set(lengths)) != 1:
        raise ValueError(f"{split} clip {clip_index}: instance metadata lengths differ {lengths}")
    object_slots = lengths[0]
    return video, seg.astype(np.int32), attrs, object_slots

def audit_clip(sample, split, clip_index):
    video, seg, attrs, object_slots = normalize_video(sample, clip_index, split)
    frames, height, width = seg.shape
    per_frame = []
    centers = {}
    visible_ids_by_frame = []
    for t in range(frames):
        ids = [int(x) for x in np.unique(seg[t]) if int(x) > 0]
        visible_ids_by_frame.append(set(ids))
        frame_centers = {}
        for oid in ids:
            if oid > object_slots:
                raise ValueError(f"{split} clip {clip_index}: segmentation ID {oid} exceeds metadata slots {object_slots}")
            ys, xs = np.where(seg[t] == oid)
            if len(xs):
                frame_centers[oid] = [float(xs.mean() / max(width - 1, 1)), float(ys.mean() / max(height - 1, 1))]
                centers[(t, oid)] = frame_centers[oid]
        per_frame.append({"frame": t, "visible_object_count": len(frame_centers), "visible_ids": sorted(frame_centers)})
    all_ids = sorted(set().union(*visible_ids_by_frame)) if visible_ids_by_frame else []
    object_rows = []
    for oid in all_ids:
        visible_frames = [t for t, ids in enumerate(visible_ids_by_frame) if oid in ids]
        displacements = []
        for a, b in zip(visible_frames, visible_frames[1:]):
            if b == a + 1:
                p, q = centers[(a, oid)], centers[(b, oid)]
                displacements.append(float(np.linalg.norm(np.subtract(q, p))))
        object_rows.append({
            "object_id": oid,
            "color": scalar_label(attrs["color_label"][oid - 1], "color_label"),
            "material": scalar_label(attrs["material_label"][oid - 1], "material_label"),
            "shape": scalar_label(attrs["shape_label"][oid - 1], "shape_label"),
            "size": scalar_label(attrs["size_label"][oid - 1], "size_label"),
            "visible_frame_count": len(visible_frames),
            "first_visible_frame": visible_frames[0],
            "last_visible_frame": visible_frames[-1],
            "adjacent_frame_center_displacements": len(displacements),
            "mean_normalized_center_displacement": float(np.mean(displacements)) if displacements else None,
        })
    # Descriptions use static instance attributes only; no motion words are fabricated.
    phrases = [
        f"a {o['size']} {o['color']} {o['material']} {o['shape']}"
        for o in object_rows
    ]
    prompt = ("A synthetic scene containing " + "; ".join(phrases) + ".") if phrases else "A synthetic scene with no visible foreground objects."
    rgb = video.astype(np.float32)
    if rgb.size and float(np.nanmax(rgb)) > 1.5:
        rgb = rgb / 255.0
    return {
        "split": split, "clip_index": clip_index,
        "frame_count": int(frames), "frame_size": [int(width), int(height)],
        "video_dtype": str(video.dtype), "video_min": float(np.nanmin(rgb)),
        "video_max": float(np.nanmax(rgb)),
        "visible_object_count_per_frame": [x["visible_object_count"] for x in per_frame],
        "unique_object_ids": all_ids, "objects": object_rows,
        "objects_visible_in_multiple_frames": sum(o["visible_frame_count"] > 1 for o in object_rows),
        "adjacent_track_transitions": sum(o["adjacent_frame_center_displacements"] for o in object_rows),
        "mean_object_center_displacement": (
            float(np.mean([o["mean_normalized_center_displacement"] for o in object_rows
                           if o["mean_normalized_center_displacement"] is not None]))
            if any(o["mean_normalized_center_displacement"] is not None for o in object_rows) else None
        ),
        "clip_level_static_attribute_prompt": prompt,
        "frame_counts": per_frame,
    }

def load_and_audit(split_name, count, label):
    ds = tfds.load("movi_a/128x128", split=split_name, data_dir="gs://kubric-public/tfds", shuffle_files=False)
    rows = [audit_clip(sample, label, i) for i, sample in enumerate(tfds.as_numpy(ds.take(count)))]
    if len(rows) < 2:
        raise RuntimeError(f"{label}: expected at least 2 clips, received {len(rows)}")
    return rows

def summarize(rows):
    frame_counts = [r["frame_count"] for r in rows]
    dimensions = Counter(f"{r['frame_size'][0]}x{r['frame_size'][1]}" for r in rows)
    visible_counts = Counter(str(n) for r in rows for n in r["visible_object_count_per_frame"])
    tracks = [o for r in rows for o in r["objects"]]
    motion = [o["mean_normalized_center_displacement"] for o in tracks if o["mean_normalized_center_displacement"] is not None]
    return {
        "clips": len(rows),
        "frame_count_min": min(frame_counts), "frame_count_max": max(frame_counts),
        "frame_count_values": dict(sorted(Counter(frame_counts).items())),
        "frame_dimensions": dict(sorted(dimensions.items())),
        "visible_object_counts_across_frames": dict(sorted(visible_counts.items(), key=lambda kv: int(kv[0]))),
        "clips_with_any_multi_frame_object": sum(r["objects_visible_in_multiple_frames"] > 0 for r in rows),
        "objects_with_multi_frame_visibility": sum(o["visible_frame_count"] > 1 for o in tracks),
        "adjacent_track_transitions": sum(o["adjacent_frame_center_displacements"] for o in tracks),
        "mean_normalized_center_displacement": float(np.mean(motion)) if motion else None,
        "unique_clip_prompts": len({r["clip_level_static_attribute_prompt"] for r in rows}),
    }

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-clips", type=int, default=32)
    p.add_argument("--validation-clips", type=int, default=8)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    if min(a.train_clips, a.validation_clips) < 2:
        p.error("clip counts must be at least 2")
    a.output_dir.mkdir(parents=True, exist_ok=True)
    train = load_and_audit("train", a.train_clips, "train")
    # Load the named official validation split unsliced; its full size is 250.
    validation = load_and_audit("validation", a.validation_clips, "official_validation")
    report = {
        "phase": "P5-B3A", "status": "PASS",
        "training_performed": False, "checkpoint_modified": False,
        "test_split_accessed": False,
        "dataset": "MOVi-A 128x128",
        "prompt_method": "clip-level static instance attributes; motion measured from segmentation tracks, not invented as text labels",
        "train": summarize(train), "official_validation": summarize(validation),
        "train_examples": train[:4], "official_validation_examples": validation[:4],
        "limitations": [
            "The audit measures visible segmentation-ID persistence and centroid displacement; it does not establish semantic object identity beyond dataset IDs.",
            "Clip prompts describe static object attributes only; the dataset audit does not provide verified natural-language action captions.",
            "Centroid displacement is a coarse motion proxy and does not measure physical plausibility or camera motion.",
            "A successful data audit does not demonstrate text-to-video generation quality.",
            "Only requested prefixes of MOVi-A train and official validation were read; the TFDS test split was not loaded."
        ]
    }
    (a.output_dir / "p5b3a_temporal_audit.json").write_text(json.dumps(report, indent=2))
    lines = [
        "# P5-B3A Temporal Data Audit", "",
        "- Status: PASS (data inspection only)",
        "- Training performed: False",
        "- Checkpoint modified: False",
        "- TFDS test split accessed: False", "",
        "## Training prefix", "",
        f"- Clips: {report['train']['clips']}",
        f"- Frame-count range: {report['train']['frame_count_min']}–{report['train']['frame_count_max']}",
        f"- Frame dimensions: {report['train']['frame_dimensions']}",
        f"- Clips with multi-frame object visibility: {report['train']['clips_with_any_multi_frame_object']}",
        f"- Adjacent object-track transitions: {report['train']['adjacent_track_transitions']}", "",
        "## Official validation prefix", "",
        f"- Clips: {report['official_validation']['clips']}",
        f"- Frame-count range: {report['official_validation']['frame_count_min']}–{report['official_validation']['frame_count_max']}",
        f"- Frame dimensions: {report['official_validation']['frame_dimensions']}",
        f"- Clips with multi-frame object visibility: {report['official_validation']['clips_with_any_multi_frame_object']}",
        f"- Adjacent object-track transitions: {report['official_validation']['adjacent_track_transitions']}", "",
        "## Limitations", ""
    ]
    lines += [f"- {x}" for x in report["limitations"]]
    (a.output_dir / "P5B3A_AUDIT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"status":"PASS","train":report["train"],"official_validation":report["official_validation"]}, indent=2))

if __name__ == "__main__":
    main()
