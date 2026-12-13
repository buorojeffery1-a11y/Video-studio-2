#!/usr/bin/env python3
"""Verify P5-D reproduces the original P4-C4 tensors on real MOVi-A clips.

Vocabularies are built only from the first --train-clips records of the TFDS
training split. Parity samples come from the following disjoint training-split
records. This script performs no model loading, training, or checkpoint writes.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import tensorflow_datasets as tfds

ROOT = Path(__file__).resolve().parents[2]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-clips", type=int, default=256)
    parser.add_argument("--sample-clips", type=int, default=2)
    args = parser.parse_args()
    if args.train_clips < 1 or args.sample_clips < 1:
        parser.error("train-clips and sample-clips must be positive")

    p4c4 = load_module(
        "p4c4_reference",
        ROOT / "buoron/scripts/train_movi_scene_generator_p4c4.py",
    )
    p5d = load_module(
        "p5d_data_pipeline",
        ROOT / "buoron/scripts/p5d_data_pipeline.py",
    )

    total = args.train_clips + args.sample_clips
    print(
        f"Loading MOVi-A train[:{total}]; vocab uses only first "
        f"{args.train_clips} clips.",
        flush=True,
    )
    dataset = tfds.load(
        "movi_a/128x128",
        split=f"train[:{total}]",
        data_dir="gs://kubric-public/tfds",
        shuffle_files=False,
    )
    vocabs = p4c4.build_vocabs(dataset, args.train_clips)
    p4c4.VOCABS = vocabs

    report = {
        "status": "RUNNING",
        "dataset": "Kubric MOVi-A 128x128",
        "training_clips_for_vocab_only": args.train_clips,
        "heldout_parity_clips": args.sample_clips,
        "vocabularies": vocabs,
        "checks": [],
    }

    samples = tfds.as_numpy(dataset.skip(args.train_clips).take(args.sample_clips))
    for clip_index, sample in enumerate(samples):
        reference_x, reference_y, reference_objects, reference_truncated = (
            p4c4.prepare_with_appearance(sample)
        )
        adapted_x, adapted_y, adapted_objects, adapted_truncated = (
            p5d.prepare_p5d_clip(
                sample,
                p4c4.ORIGINAL_PREPARE,
                p4c4.base.resize_mask,
                p4c4.base.MAX_OBJECTS,
                vocabs,
                attribute_mode="correct",
            )
        )
        if len(reference_x) != len(adapted_x):
            raise AssertionError(f"clip {clip_index}: frame counts differ")
        if reference_objects != adapted_objects:
            raise AssertionError(f"clip {clip_index}: visible object counts differ")
        if reference_truncated != adapted_truncated:
            raise AssertionError(f"clip {clip_index}: truncation counts differ")
        np.testing.assert_array_equal(reference_y, adapted_y)

        max_abs = 0.0
        geometry_exact = True
        appearance_exact = True
        frame_count = 0
        for frame_index, (reference, adapted) in enumerate(
            zip(reference_x, adapted_x)
        ):
            if reference.shape != adapted.shape:
                raise AssertionError(
                    f"clip {clip_index} frame {frame_index}: "
                    f"shape {reference.shape} != {adapted.shape}"
                )
            if reference.shape[-1] <= 12:
                raise AssertionError("Expected geometry plus appearance channels")
            geometry_exact &= np.array_equal(reference[..., :12], adapted[..., :12])
            appearance_exact &= np.array_equal(reference[..., 12:], adapted[..., 12:])
            max_abs = max(
                max_abs,
                float(np.max(np.abs(reference.astype(np.float64) -
                                    adapted.astype(np.float64)))),
            )
            frame_count += 1

        if not geometry_exact:
            raise AssertionError(f"clip {clip_index}: geometry/depth channels differ")
        if not appearance_exact:
            raise AssertionError(f"clip {clip_index}: appearance channels differ")
        if max_abs != 0.0:
            raise AssertionError(f"clip {clip_index}: nonzero tensor difference {max_abs}")

        report["checks"].append({
            "clip_index_in_heldout_tail": clip_index,
            "frames_compared": frame_count,
            "input_shape_per_frame": list(reference_x[0].shape),
            "geometry_12_channels_exact": geometry_exact,
            "appearance_channels_exact": appearance_exact,
            "targets_exact": True,
            "max_absolute_difference": max_abs,
            "visible_objects": int(reference_objects),
            "truncated_objects": int(reference_truncated),
            "result": "PASS",
        })
        print(f"PASS clip {clip_index}: {frame_count} frames, max_abs={max_abs}", flush=True)

    report["status"] = "PASS"
    report["interpretation"] = (
        "P5-D correct mode reproduces the P4-C4 reference tensors exactly on "
        "these held-out MOVi-A clips. This is pipeline parity, not evidence of "
        "improved prompting or generation."
    )
    Path("p5d_movi_parity.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
