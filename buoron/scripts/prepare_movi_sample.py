#!/usr/bin/env python3
"""Export a small Kubric MOVi-A sample for BUORIN research experiments.

This is a research-only pilot. Dataset and asset terms must be reviewed separately
before any commercial use or redistribution. The script reads the public TFDS
dataset directly and exports a bounded number of clips; it does not export the
full dataset.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from PIL import Image


def as_list(value):
    if hasattr(value, "numpy"):
        value = value.numpy()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="replace")
    return value


def to_jsonable(value):
    """Recursively convert TensorFlow/NumPy values into JSON-safe Python values."""
    if hasattr(value, "numpy"):
        value = value.numpy()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="replace")
    return value


def resize_rgb(frame: np.ndarray, size: int) -> Image.Image:
    return Image.fromarray(frame.astype(np.uint8), mode="RGB").resize(
        (size, size), Image.Resampling.BILINEAR
    )


def export_split(dataset, output: Path, split_name: str, limit: int, size: int):
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "manifest.jsonl"
    exported = 0
    with manifest.open("w", encoding="utf-8") as handle:
        for index, sample in enumerate(tfds.as_numpy(dataset)):
            if exported >= limit:
                break
            clip_name = f"clip_{exported + 1:05d}"
            clip_dir = output / clip_name
            clip_dir.mkdir(parents=True, exist_ok=True)

            video = sample["video"]
            for frame_index, frame in enumerate(video):
                image = resize_rgb(frame, size)
                image.save(clip_dir / f"frame_{frame_index + 1:06d}.jpg", quality=92)

            instances = sample.get("instances", {})
            metadata = sample.get("metadata", {})
            record = {
                "dataset": "Kubric MOVi-A",
                "source_split": split_name,
                "source_index": index,
                "clip": clip_name,
                "fps": 12,
                "frame_count": int(len(video)),
                "source_resolution": [int(video.shape[2]), int(video.shape[1])],
                "export_resolution": [size, size],
                "annotation_fields_available": sorted(sample.keys()),
                "metadata": {str(k): as_list(v) for k, v in metadata.items()},
                "instances": {
                    str(k): as_list(v) for k, v in instances.items()
                    if k in ("shape_label", "size_label", "color_label",
                             "material_label", "positions", "velocities",
                             "angular_velocities", "image_positions",
                             "visibility", "bboxes", "bbox_frames")
                },
                "rights_status": "research_pilot_review_required",
            }
            handle.write(json.dumps(to_jsonable(record), ensure_ascii=False) + "\n")

            # Preserve dense ground-truth maps at the exported resolution.
            # Raw source values are retained; no fabricated labels are generated.
            dense = {}
            for key in ("segmentations", "depth", "forward_flow", "backward_flow"):
                if key in sample:
                    arr = np.asarray(sample[key])
                    if key == "segmentations":
                        resized = []
                        for frame in arr:
                            im = Image.fromarray(np.squeeze(frame).astype(np.uint8))
                            resized.append(np.asarray(im.resize((size, size), Image.Resampling.NEAREST)))
                        dense[key] = np.stack(resized).astype(np.uint8)
                    else:
                        dense[key] = arr.astype(np.float16)
            if dense:
                np.savez_compressed(output / f"{clip_name}_annotations.npz", **dense)
            exported += 1
            print(f"EXPORTED {split_name} {clip_name} frames={len(video)}", flush=True)
    print(f"SUMMARY {split_name}: {exported} clips -> {output}", flush=True)
    return exported


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--train-clips", type=int, default=48)
    parser.add_argument("--validation-clips", type=int, default=8)
    parser.add_argument("--test-clips", type=int, default=8)
    args = parser.parse_args()

    if args.size < 32 or args.size % 8:
        parser.error("--size must be >=32 and divisible by 8")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading bounded MOVi-A TFDS splits from the public Kubric bucket.", flush=True)
    train_ds = tfds.load(
        "movi_a/128x128",
        split=f"train[:{args.train_clips + args.validation_clips}]",
        data_dir="gs://kubric-public/tfds",
        shuffle_files=False,
    )
    test_ds = tfds.load(
        "movi_a/128x128",
        split=f"validation[:{args.test_clips}]",
        data_dir="gs://kubric-public/tfds",
        shuffle_files=False,
    )

    train_val = list(tfds.as_numpy(train_ds))
    train_count = args.train_clips
    val_count = args.validation_clips
    if len(train_val) < train_count + val_count:
        raise RuntimeError(f"Expected {train_count + val_count} train/val clips, got {len(train_val)}")

    # Rebuild datasets from the already bounded in-memory sample so the two
    # splits are clip-disjoint and deterministic.
    train_records = train_val[:train_count]
    val_records = train_val[train_count:train_count + val_count]
    train_dataset = tf.data.Dataset.from_generator(
        lambda: iter(train_records), output_signature=train_ds.element_spec
    )
    val_dataset = tf.data.Dataset.from_generator(
        lambda: iter(val_records), output_signature=train_ds.element_spec
    )

    export_split(train_dataset, args.output_dir / "train", "train", train_count, args.size)
    export_split(val_dataset, args.output_dir / "validation", "train_heldout", val_count, args.size)
    export_split(test_ds, args.output_dir / "test", "official_validation", args.test_clips, args.size)

    summary = {
        "dataset": "Kubric MOVi-A",
        "purpose": "research-only BUORIN pilot",
        "size": args.size,
        "fps": 12,
        "frames_per_clip": 24,
        "train_clips": train_count,
        "validation_clips": val_count,
        "test_clips": args.test_clips,
        "notes": [
            "Validation clips are held out from the selected training split.",
            "Test clips come from the official TFDS validation split.",
            "Dense annotations are preserved where present; current baseline trainer uses RGB frames only.",
            "Do not use this checkpoint commercially until all dataset and asset licences are reviewed."
        ],
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("DATASET_EXPORT_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
