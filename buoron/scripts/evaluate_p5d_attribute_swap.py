#!/usr/bin/env python3
"""Inference-only P5-D object-attribute swap control using the frozen P4-C5 model."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds

ROOT = Path(__file__).resolve().parents[2]
EXPECTED_CHECKPOINT_SHA256 = "0daa966c3871ea14582eddab12c3442ef9519e11b8f92ea6b803692dbda8a153"
TRAIN_CLIPS_FOR_VOCAB = 256
TEST_CLIPS = 4
FRAMES_PER_CLIP = 24


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def score(model, inputs: np.ndarray, targets: np.ndarray) -> dict:
    predictions = model(tf.convert_to_tensor(inputs), training=False)
    targets_t = tf.convert_to_tensor(targets)
    return {
        "frames": int(targets.shape[0]),
        "mae": float(tf.reduce_mean(tf.abs(targets_t - predictions))),
        "psnr_db": float(tf.reduce_mean(tf.image.psnr(targets_t, predictions, max_val=1.0))),
        "ssim": float(tf.reduce_mean(tf.image.ssim(targets_t, predictions, max_val=1.0, filter_size=7))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if digest != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError(
            f"P4-C5 checkpoint SHA-256 mismatch: expected {EXPECTED_CHECKPOINT_SHA256}, got {digest}"
        )

    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)

    p4c4 = load_module("p4c4_reference", ROOT / "buoron/scripts/train_movi_scene_generator_p4c4.py")
    p5d = load_module("p5d_pipeline", ROOT / "buoron/scripts/p5d_data_pipeline.py")

    vocab_ds = tfds.load(
        "movi_a/128x128",
        split=f"train[:{TRAIN_CLIPS_FOR_VOCAB}]",
        data_dir="gs://kubric-public/tfds",
        shuffle_files=False,
    )
    vocabs = p4c4.build_vocabs(vocab_ds, TRAIN_CLIPS_FOR_VOCAB)
    p4c4.VOCABS = vocabs

    heldout_ds = tfds.load(
        "movi_a/128x128",
        split=f"validation[:{TEST_CLIPS}]",
        data_dir="gs://kubric-public/tfds",
        shuffle_files=False,
    )
    samples = list(tfds.as_numpy(heldout_ds))
    if len(samples) != TEST_CLIPS:
        raise ValueError(f"Expected {TEST_CLIPS} held-out clips, received {len(samples)}")

    model = tf.keras.models.load_model(args.checkpoint, compile=False)
    if tuple(model.input_shape[1:]) != (96, 96, 25):
        raise ValueError(f"Expected P4-C5 input shape (96, 96, 25), got {model.input_shape}")

    rows = []
    correct_scores = []
    swapped_scores = []

    for clip_index, sample in enumerate(samples):
        raw_masks = np.asarray(sample["segmentations"])
        if raw_masks.ndim == 4 and raw_masks.shape[-1] == 1:
            raw_masks = raw_masks[..., 0]
        resized_masks = [p4c4.base.resize_mask(mask) for mask in raw_masks]
        selected_ids = p5d._selected_object_ids(resized_masks, p4c4.base.MAX_OBJECTS)
        if len(selected_ids) < 2:
            raise ValueError(f"Clip {clip_index} has fewer than two selected objects; cannot form a swap control")

        donor_order = selected_ids[1:] + selected_ids[:1]
        if any(receiver == donor for receiver, donor in zip(selected_ids, donor_order)):
            raise AssertionError(f"Clip {clip_index}: donor order is not a derangement")

        correct_x, correct_y, correct_objects, correct_truncated = p5d.prepare_p5d_clip(
            sample,
            p4c4.ORIGINAL_PREPARE,
            p4c4.base.resize_mask,
            p4c4.base.MAX_OBJECTS,
            vocabs,
            attribute_mode="correct",
        )
        swapped_x, swapped_y, swapped_objects, swapped_truncated = p5d.prepare_p5d_clip(
            sample,
            p4c4.ORIGINAL_PREPARE,
            p4c4.base.resize_mask,
            p4c4.base.MAX_OBJECTS,
            vocabs,
            attribute_mode="swapped",
            donor_order=donor_order,
        )

        correct_x = np.asarray(correct_x, dtype=np.float32)
        swapped_x = np.asarray(swapped_x, dtype=np.float32)
        correct_y = np.asarray(correct_y, dtype=np.float32)
        swapped_y = np.asarray(swapped_y, dtype=np.float32)

        if len(correct_x) != FRAMES_PER_CLIP or len(swapped_x) != FRAMES_PER_CLIP:
            raise ValueError(f"Clip {clip_index}: expected {FRAMES_PER_CLIP} frames")
        if correct_objects != swapped_objects or correct_truncated != swapped_truncated:
            raise AssertionError(f"Clip {clip_index}: object counts changed under metadata swap")
        if not np.array_equal(correct_y, swapped_y):
            raise AssertionError(f"Clip {clip_index}: targets changed under metadata swap")
        if not np.array_equal(correct_x[..., :12], swapped_x[..., :12]):
            raise AssertionError(f"Clip {clip_index}: geometry/depth channels changed under metadata swap")
        if np.array_equal(correct_x[..., 12:], swapped_x[..., 12:]):
            raise ValueError(f"Clip {clip_index}: swap did not change any appearance channels")

        correct_result = score(model, correct_x, correct_y)
        swapped_result = score(model, swapped_x, swapped_y)
        correct_scores.append(correct_result)
        swapped_scores.append(swapped_result)
        rows.append({
            "clip_index": clip_index,
            "frames": FRAMES_PER_CLIP,
            "selected_object_ids": selected_ids,
            "donor_order": donor_order,
            "geometry_12_channels_identical": True,
            "targets_identical": True,
            "appearance_channels_changed": True,
            "visible_objects": int(correct_objects),
            "truncated_objects": int(correct_truncated),
            "correct_attributes": correct_result,
            "swapped_attributes": swapped_result,
        })
        print(
            f"clip {clip_index}: correct MAE={correct_result['mae']:.6f}; "
            f"swapped MAE={swapped_result['mae']:.6f}",
            flush=True,
        )

    def aggregate(records: list[dict]) -> dict:
        total_frames = sum(row["frames"] for row in records)
        return {
            "frames": total_frames,
            "mae": float(sum(row["mae"] * row["frames"] for row in records) / total_frames),
            "psnr_db": float(sum(row["psnr_db"] * row["frames"] for row in records) / total_frames),
            "ssim": float(sum(row["ssim"] * row["frames"] for row in records) / total_frames),
        }

    result = {
        "phase": "P5-D inference-only object-attribute swap control",
        "status": "COMPLETED",
        "dataset": "Kubric MOVi-A 128x128",
        "checkpoint_sha256": digest,
        "checkpoint_modified": False,
        "training_performed": False,
        "training_clips_for_vocabulary_only": TRAIN_CLIPS_FOR_VOCAB,
        "heldout_split": "validation[:4]",
        "heldout_clips": TEST_CLIPS,
        "frames_per_clip": FRAMES_PER_CLIP,
        "control": "Keep segmentation masks, geometry/depth, and targets fixed; rotate per-object metadata among selected object IDs.",
        "correct_attributes_overall": aggregate(correct_scores),
        "swapped_attributes_overall": aggregate(swapped_scores),
        "per_clip": rows,
        "interpretation": (
            "This tests whether the frozen P4-C5 renderer responds to object-aligned metadata "
            "when geometry and targets are held fixed. Better correct-condition metrics would "
            "support sensitivity to aligned attributes on this synthetic held-out set; this is "
            "not a test of free-form language understanding or general video generation."
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "p5d_attribute_swap_results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
