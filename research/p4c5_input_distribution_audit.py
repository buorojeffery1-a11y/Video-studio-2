#!/usr/bin/env python3
"""Audit the exact P4-C5 MOVi-A training-input distribution; never trains a model."""
from __future__ import annotations

import argparse
import importlib.util
import json
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow_datasets as tfds


def load_p4c4(root: Path):
    path = root / "buoron/scripts/train_movi_scene_generator_p4c4.py"
    spec = importlib.util.spec_from_file_location("p4c4_distribution_audit", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load P4-C4 preprocessing at {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scalar_token(value) -> str:
    item = np.asarray(value)
    if item.size != 1:
        raise ValueError(f"Expected scalar metadata label, got {item.shape}")
    value = item.reshape(()).item()
    if isinstance(value, bytes):
        value = value.decode("utf-8", "strict")
    return str(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", type=int, default=256)
    parser.add_argument("--output", type=Path, default=Path("p4c5-input-distribution.json"))
    args = parser.parse_args()
    if not 1 <= args.clips <= 256:
        parser.error("--clips must be between 1 and 256 (the frozen model's training pool)")

    root = Path(__file__).resolve().parents[1]
    p4c4 = load_p4c4(root)
    dataset = p4c4.load_with_vocab(
        "movi_a/128x128",
        split=f"train[:{args.clips}]",
        data_dir="gs://kubric-public/tfds",
        shuffle_files=False,
    )

    depth_hist = np.zeros(64, dtype=np.int64)
    depth_sum = depth_sq_sum = 0.0
    depth_count = 0
    depth_frame_percentiles = []
    valid_pixels = 0
    total_pixels = 0
    mask_coverage = np.zeros(10, dtype=np.float64)
    appearance_rgb_sum = np.zeros(3, dtype=np.float64)
    appearance_rgb_count = 0
    category_channel_activations = {
        "material": np.zeros(3, dtype=np.int64),
        "shape": np.zeros(4, dtype=np.int64),
        "size": np.zeros(3, dtype=np.int64),
    }
    raw_category_counts = {field: Counter() for field in p4c4.FIELDS}
    object_keys = set()
    metadata_keys = set()
    frame_count = clip_count = 0
    object_total = 0
    truncated_total = 0

    for sample in tfds.as_numpy(dataset):
        clip_count += 1
        instances = sample.get("instances", {})
        if isinstance(instances, dict):
            object_keys.update(instances.keys())
            if "color" in instances:
                object_total += len(np.asarray(instances["color"]))
            for field in p4c4.FIELDS:
                if field in instances:
                    for value in np.asarray(instances[field]):
                        raw_category_counts[field][scalar_token(value)] += 1
        metadata = sample.get("metadata", {})
        if isinstance(metadata, dict):
            metadata_keys.update(metadata.keys())

        inputs, _targets, nobj, truncated = p4c4.prepare_with_appearance(sample)
        truncated_total += int(truncated)
        for frame in inputs:
            frame = np.asarray(frame, dtype=np.float32)
            if frame.shape != (96, 96, 25):
                raise ValueError(f"Unexpected prepared input shape: {frame.shape}")
            depth = frame[..., 10]
            valid = frame[..., 11] > 0.5
            values = depth[valid]
            if values.size:
                depth_hist += np.histogram(values, bins=64, range=(0.0, 1.0))[0]
                depth_sum += float(values.sum())
                depth_sq_sum += float(np.square(values, dtype=np.float64).sum())
                depth_count += int(values.size)
                depth_frame_percentiles.append(np.percentile(values, [5, 25, 50, 75, 95]).tolist())
            valid_pixels += int(valid.sum())
            total_pixels += int(valid.size)
            mask_coverage += frame[..., :10].sum(axis=(0, 1))
            object_region = frame[..., :10].sum(axis=-1) > 0
            if object_region.any():
                rgb = frame[..., 12:15][object_region]
                appearance_rgb_sum += rgb.sum(axis=0)
                appearance_rgb_count += int(rgb.shape[0])
            category_channel_activations["material"] += (frame[..., 15:18].sum(axis=(0, 1)) > 0).astype(np.int64)
            category_channel_activations["shape"] += (frame[..., 18:22].sum(axis=(0, 1)) > 0).astype(np.int64)
            category_channel_activations["size"] += (frame[..., 22:25].sum(axis=(0, 1)) > 0).astype(np.int64)
            frame_count += 1

    if clip_count != args.clips:
        raise RuntimeError(f"Expected {args.clips} clips, processed {clip_count}")

    mean = depth_sum / max(depth_count, 1)
    variance = max(depth_sq_sum / max(depth_count, 1) - mean * mean, 0.0)
    percentiles = np.percentile(np.asarray(depth_frame_percentiles), [5, 25, 50, 75, 95], axis=0).tolist() if depth_frame_percentiles else []
    report = {
        "status": "DISTRIBUTION_AUDIT_PASS",
        "training_performed": False,
        "model_loaded": False,
        "dataset": "movi_a/128x128",
        "split": f"train[:{args.clips}]",
        "clips_processed": clip_count,
        "frames_processed": frame_count,
        "objects_seen": object_total,
        "objects_truncated_total": truncated_total,
        "category_vocabularies": p4c4.VOCABS,
        "raw_category_label_counts": {k: dict(sorted(v.items())) for k, v in raw_category_counts.items()},
        "instance_metadata_fields": sorted(object_keys),
        "clip_metadata_fields": sorted(metadata_keys),
        "normalized_depth": {
            "valid_pixel_fraction": valid_pixels / max(total_pixels, 1),
            "mean": mean,
            "std": float(np.sqrt(variance)),
            "histogram_64_bins": depth_hist.tolist(),
            "percentiles_of_per_frame_percentiles": percentiles,
        },
        "object_mask_pixel_coverage_by_slot": mask_coverage.tolist(),
        "mean_object_rgb": (appearance_rgb_sum / max(appearance_rgb_count, 1)).tolist(),
        "category_channel_nonempty_frame_counts": {
            k: v.tolist() for k, v in category_channel_activations.items()
        },
        "notes": [
            "Uses the same P4-C4/P4-C5 preprocessing and training split as the frozen checkpoint.",
            "This is a read-only data audit; no model is constructed, loaded, trained, or modified.",
            "Numeric category IDs are not assigned human meanings without authoritative metadata.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
