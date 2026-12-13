#!/usr/bin/env python3
"""Frozen P4-C5 inference ablation: real MOVi-A depth vs constant-depth probes."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds

EXPECTED_SHA256 = "0daa966c3871ea14582eddab12c3442ef9519e11b8f92ea6b803692dbda8a153"
TRAIN_CLIPS_FOR_VOCAB = 256
FRAMES_PER_CLIP = 24


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def score(model, x: np.ndarray, y: np.ndarray) -> dict:
    pred = np.asarray(model.predict(x, batch_size=8, verbose=0), dtype=np.float32)
    if pred.shape != y.shape or not np.isfinite(pred).all():
        raise ValueError(f"Invalid prediction shape/values: {pred.shape}, target {y.shape}")
    yt = tf.convert_to_tensor(y)
    pt = tf.convert_to_tensor(pred)
    return {
        "frames": int(y.shape[0]),
        "mae": float(tf.reduce_mean(tf.abs(yt - pt)).numpy()),
        "psnr_db": float(tf.reduce_mean(tf.image.psnr(yt, pt, max_val=1.0)).numpy()),
        "ssim": float(tf.reduce_mean(tf.image.ssim(yt, pt, max_val=1.0, filter_size=7)).numpy()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--test-clips", type=int, default=32)
    args = parser.parse_args()
    if args.test_clips < 1:
        parser.error("--test-clips must be positive")
    digest = sha256(args.checkpoint)
    if digest != EXPECTED_SHA256:
        raise RuntimeError(f"Frozen checkpoint SHA256 mismatch: {digest}")

    root = Path(__file__).resolve().parents[2]
    p4c4 = load_module("p4c4_depth_ablation", root / "buoron/scripts/train_movi_scene_generator_p4c4.py")
    p5d = load_module("p5d_depth_ablation", root / "buoron/scripts/p5d_data_pipeline.py")
    p4c4.base.tf.config.threading.set_intra_op_parallelism_threads(2)
    p4c4.base.tf.config.threading.set_inter_op_parallelism_threads(2)

    vocab_ds = tfds.load(
        "movi_a/128x128", split=f"train[:{TRAIN_CLIPS_FOR_VOCAB}]",
        data_dir="gs://kubric-public/tfds", shuffle_files=False,
    )
    vocabs = p4c4.build_vocabs(vocab_ds, TRAIN_CLIPS_FOR_VOCAB)
    p4c4.VOCABS = vocabs

    heldout = tfds.load(
        "movi_a/128x128", split=f"validation[:{args.test_clips}]",
        data_dir="gs://kubric-public/tfds", shuffle_files=False,
    )
    samples = list(tfds.as_numpy(heldout))
    if len(samples) != args.test_clips:
        raise RuntimeError(f"Expected {args.test_clips} held-out clips, got {len(samples)}")

    model = tf.keras.models.load_model(args.checkpoint, compile=False, safe_mode=True)
    if tuple(model.input_shape[1:]) != (96, 96, 25):
        raise ValueError(f"Unexpected model input shape: {model.input_shape}")

    records = []
    sums = {k: 0.0 for k in ("real_depth", "flat_050", "flat_018")}
    total_frames = 0
    wins = {"real_depth_vs_flat_050": 0, "real_depth_vs_flat_018": 0}
    depth_means = []

    for clip_i, sample in enumerate(samples):
        x, y, object_count, truncated = p5d.prepare_p5d_clip(
            sample, p4c4.ORIGINAL_PREPARE, p4c4.base.resize_mask,
            p4c4.base.MAX_OBJECTS, vocabs, attribute_mode="correct",
        )
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        if x.shape != (FRAMES_PER_CLIP, 96, 96, 25) or y.shape != (FRAMES_PER_CLIP, 96, 96, 3):
            raise ValueError(f"Clip {clip_i} has unexpected shapes {x.shape}, {y.shape}")
        valid = x[..., 11] > 0.5
        if not np.any(valid):
            raise ValueError(f"Clip {clip_i} contains no valid depth pixels")
        depth_means.append(float(x[..., 10][valid].mean()))

        variants = {"real_depth": x.copy(), "flat_050": x.copy(), "flat_018": x.copy()}
        for name, value in (("flat_050", 0.5), ("flat_018", 0.18)):
            variants[name][..., 10] = np.where(valid, np.float32(value), 0.0)

        clip_scores = {name: score(model, inp, y) for name, inp in variants.items()}
        for name, result in clip_scores.items():
            sums[name] += result["mae"] * result["frames"]
        total_frames += FRAMES_PER_CLIP
        wins["real_depth_vs_flat_050"] += int(clip_scores["real_depth"]["mae"] < clip_scores["flat_050"]["mae"])
        wins["real_depth_vs_flat_018"] += int(clip_scores["real_depth"]["mae"] < clip_scores["flat_018"]["mae"])
        records.append({
            "validation_clip_index": clip_i,
            "visible_objects": int(object_count),
            "truncated_objects": int(truncated),
            "valid_depth_fraction": float(valid.mean()),
            "real_depth_mean_on_valid_pixels": depth_means[-1],
            "scores": clip_scores,
        })
        print(f"clip {clip_i+1}/{args.test_clips}: real={clip_scores['real_depth']['mae']:.6f}, flat.50={clip_scores['flat_050']['mae']:.6f}, flat.18={clip_scores['flat_018']['mae']:.6f}", flush=True)

    overall = {name: {"frames": total_frames, "mae": value / total_frames} for name, value in sums.items()}
    result = {
        "status": "P4C5_DEPTH_ABLATION_INFERENCE_ONLY_PASS",
        "dataset": "Kubric MOVi-A 128x128",
        "vocabulary_source": f"train[:{TRAIN_CLIPS_FOR_VOCAB}] only",
        "heldout_split": f"validation[:{args.test_clips}]",
        "heldout_clips": len(samples),
        "frames_per_clip": FRAMES_PER_CLIP,
        "frames_evaluated": total_frames,
        "checkpoint_sha256": digest,
        "checkpoint_modified": False,
        "training_performed": False,
        "fine_tuning_performed": False,
        "input_controls": "All channels identical except depth channel 10 at valid pixels; invalid depth remains zero; depth-valid channel 11 unchanged.",
        "conditions": {
            "real_depth": "Original MOVi-A decoded and per-clip normalized depth.",
            "flat_050": "Depth channel set to 0.50 at valid pixels.",
            "flat_018": "Depth channel set to 0.18 at valid pixels.",
        },
        "overall": overall,
        "real_depth_clip_wins_by_mae": wins,
        "mean_real_depth_over_valid_pixels": float(np.mean(depth_means)),
        "per_clip": records,
        "interpretation": "A held-out reconstruction ablation of depth-channel information in this frozen synthetic MOVi-A renderer. It does not establish text-to-video quality or real-world generalization.",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "depth_ablation_results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_clip"}, indent=2))


if __name__ == "__main__":
    main()
