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

            # Decode MOVi uint16 maps using each clip's documented metadata ranges.
            # Flow channels are (delta_row, delta_column) in source-image pixels.
            dense = {}
            source_h, source_w = int(video.shape[1]), int(video.shape[2])
            scale_y, scale_x = size / source_h, size / source_w

            def resize_float_map(frame, resample=Image.Resampling.BILINEAR):
                frame = np.asarray(frame, dtype=np.float32)
                if frame.ndim == 3 and frame.shape[-1] == 1:
                    frame = frame[..., 0]
                image = Image.fromarray(frame, mode="F")
                return np.asarray(image.resize((size, size), resample), dtype=np.float32)

            if "segmentations" in sample:
                resized_masks = []
                for frame in np.asarray(sample["segmentations"]):
                    mask = np.squeeze(frame).astype(np.uint8)
                    resized_masks.append(np.asarray(
                        Image.fromarray(mask).resize((size, size), Image.Resampling.NEAREST),
                        dtype=np.uint8,
                    ))
                dense["segmentations"] = np.stack(resized_masks)

            depth_range = np.asarray(metadata.get("depth_range", [0.0, 1.0]), dtype=np.float32).reshape(-1)
            if "depth" in sample and depth_range.size >= 2:
                encoded_depth = np.asarray(sample["depth"], dtype=np.float32)
                decoded_depth = encoded_depth / 65535.0 * (depth_range[1] - depth_range[0]) + depth_range[0]
                dense["depth"] = np.stack([resize_float_map(frame) for frame in decoded_depth]).astype(np.float32)

            for flow_key in ("forward_flow", "backward_flow"):
                range_key = f"{flow_key}_range"
                flow_range = np.asarray(metadata.get(range_key, []), dtype=np.float32).reshape(-1)
                if flow_key in sample and flow_range.size >= 2:
                    encoded_flow = np.asarray(sample[flow_key], dtype=np.float32)
                    decoded_flow = encoded_flow / 65535.0 * (flow_range[1] - flow_range[0]) + flow_range[0]
                    resized_flow = []
                    for frame in decoded_flow:
                        # MOVi channel order is row displacement, then column displacement.
                        row = resize_float_map(frame[..., 0]) * scale_y
                        col = resize_float_map(frame[..., 1]) * scale_x
                        resized_flow.append(np.stack([row, col], axis=-1))
                    dense[flow_key] = np.stack(resized_flow).astype(np.float32)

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
    parser.add_argument("--official-validation-clips", "--test-clips", dest="official_validation_clips", type=int, default=8)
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
    official_validation_ds = tfds.load(
        "movi_a/128x128",
        split=f"validation[:{args.official_validation_clips}]",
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
    export_split(official_validation_ds, args.output_dir / "official_validation", "official_validation", args.official_validation_clips, args.size)

    summary = {
        "dataset": "Kubric MOVi-A",
        "purpose": "research-only BUORIN pilot",
        "size": args.size,
        "fps": 12,
        "frames_per_clip": 24,
        "train_clips": train_count,
        "validation_clips": val_count,
        "official_validation_clips": args.official_validation_clips,
        "notes": [
            "Validation clips are held out from the selected training split.",
            "Official-validation clips come from TFDS validation; the TFDS test split is not loaded.",
            "MOVi uint16 depth and optical-flow maps are decoded with per-clip metadata ranges.",
            "Flow is resized with vector magnitudes scaled into exported-image pixel units.",
            "Segmentation masks use nearest-neighbor resizing; depth/flow use bilinear resizing.",
            "Do not use this checkpoint commercially until all dataset and asset licences are reviewed."
        ],
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("DATASET_EXPORT_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
