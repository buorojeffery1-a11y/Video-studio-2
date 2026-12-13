#!/usr/bin/env python3
"""Inference-only smoke test for a frozen P4-C5 Keras checkpoint.

This script never compiles, fits, or updates the model. It verifies the
checkpoint hash and input contract before running a small predict() call.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--conditioning", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("p4c5-inference-output"))
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not args.checkpoint.is_file() or not args.conditioning.is_file():
        raise FileNotFoundError("Checkpoint or conditioning NPZ file is missing")

    actual_hash = sha256_file(args.checkpoint)
    if actual_hash.lower() != args.expected_sha256.lower():
        raise RuntimeError(
            f"Checkpoint SHA256 mismatch: expected {args.expected_sha256}, got {actual_hash}"
        )

    with np.load(args.conditioning, allow_pickle=False) as archive:
        if "conditioning" not in archive.files:
            raise KeyError(f"NPZ must contain 'conditioning'; found {archive.files}")
        inputs = np.asarray(archive["conditioning"], dtype=np.float32)

    if inputs.ndim != 4 or tuple(inputs.shape[1:]) != (96, 96, 25):
        raise ValueError(f"Expected [T,96,96,25] conditioning, got {inputs.shape}")
    if not np.isfinite(inputs).all() or inputs.min() < 0.0 or inputs.max() > 1.0:
        raise ValueError("Conditioning must be finite and within [0,1]")
    if inputs.shape[0] < 1:
        raise ValueError("Conditioning must contain at least one frame")

    # compile=False avoids loading the training objective/optimizer state.
    # No model.fit(), optimizer, gradient tape, or weight-saving call is used.
    model = tf.keras.models.load_model(args.checkpoint, compile=False, safe_mode=True)
    input_shape = tuple(model.input_shape)
    if input_shape[1:] != (96, 96, 25):
        raise ValueError(f"Checkpoint input contract is {input_shape}, not [None,96,96,25]")

    predictions = np.asarray(
        model.predict(inputs, batch_size=args.batch_size, verbose=0), dtype=np.float32
    )
    if predictions.shape != (inputs.shape[0], 96, 96, 3):
        raise ValueError(f"Expected RGB output [T,96,96,3], got {predictions.shape}")
    if not np.isfinite(predictions).all():
        raise ValueError("Model output contains NaN or infinity")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "prediction.npz", prediction=predictions)
    frames = [
        Image.fromarray(np.rint(np.clip(frame, 0.0, 1.0) * 255).astype(np.uint8), mode="RGB")
        for frame in predictions
    ]
    frames[0].save(
        args.output_dir / "preview.gif",
        save_all=True,
        append_images=frames[1:],
        duration=160,
        loop=0,
    )

    report = {
        "status": "INFERENCE_ONLY_PASS",
        "training_performed": False,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": actual_hash,
        "input_shape": list(inputs.shape),
        "output_shape": list(predictions.shape),
        "output_min": float(predictions.min()),
        "output_max": float(predictions.max()),
        "output_mean": float(predictions.mean()),
        "output_std": float(predictions.std()),
        "warning": (
            "The prompt adapter supplies synthetic flat depth and explicit unknown "
            "category channels. This is likely out-of-distribution for the MOVi-A-trained "
            "checkpoint; this smoke test proves load/inference compatibility, not prompt "
            "understanding or generation quality."
        ),
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
