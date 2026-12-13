#!/usr/bin/env python3
"""Inference-only sensitivity check for two constant depth inputs.

The model/checkpoint is frozen. This script calls predict() only; it never
compiles, fits, updates, or saves model weights. The empirical-mean input is
a diagnostic probe, not a claim that constant depth represents real geometry.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow as tf


EXPECTED_CHECKPOINT_SHA256 = "0daa966c3871ea14582eddab12c3442ef9519e11b8f92ea6b803692dbda8a153"
EMPIRICAL_DEPTH_MEAN = 0.17983788072726586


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
    parser.add_argument("--output-dir", type=Path, default=Path("p4c5-depth-sensitivity"))
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not args.checkpoint.is_file() or not args.conditioning.is_file():
        raise FileNotFoundError("Checkpoint or conditioning NPZ is missing")

    actual_hash = sha256_file(args.checkpoint)
    if actual_hash != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError(
            f"Checkpoint SHA256 mismatch: expected {EXPECTED_CHECKPOINT_SHA256}, got {actual_hash}"
        )

    with np.load(args.conditioning, allow_pickle=False) as archive:
        if "conditioning" not in archive.files:
            raise KeyError("Conditioning NPZ must contain 'conditioning'")
        original = np.asarray(archive["conditioning"], dtype=np.float32)

    if original.ndim != 4 or tuple(original.shape[1:]) != (96, 96, 25):
        raise ValueError(f"Expected [T,96,96,25] conditioning, got {original.shape}")
    if not np.isfinite(original).all() or original.min() < 0 or original.max() > 1:
        raise ValueError("Conditioning must be finite and within [0,1]")
    if original.shape[0] < 1:
        raise ValueError("Conditioning must contain at least one frame")

    # Load without training configuration and use prediction only.
    model = tf.keras.models.load_model(
        args.checkpoint, compile=False, safe_mode=True
    )
    if tuple(model.input_shape[1:]) != (96, 96, 25):
        raise ValueError(f"Unexpected checkpoint input shape: {model.input_shape}")

    variants = {
        "flat_050_baseline": 0.5,
        "flat_018_empirical_mean_probe": EMPIRICAL_DEPTH_MEAN,
    }
    predictions: dict[str, np.ndarray] = {}
    input_depth_summary: dict[str, dict[str, float]] = {}

    for name, depth_value in variants.items():
        inputs = original.copy()
        inputs[..., 10] = np.float32(depth_value)
        input_depth_summary[name] = {
            "value": float(depth_value),
            "mean": float(inputs[..., 10].mean()),
            "std": float(inputs[..., 10].std()),
            "valid_flag_mean": float(inputs[..., 11].mean()),
        }
        output = np.asarray(
            model.predict(inputs, batch_size=args.batch_size, verbose=0),
            dtype=np.float32,
        )
        if output.shape != (original.shape[0], 96, 96, 3):
            raise ValueError(f"{name}: unexpected output shape {output.shape}")
        if not np.isfinite(output).all():
            raise ValueError(f"{name}: model output contains NaN or infinity")
        predictions[name] = output

    baseline = predictions["flat_050_baseline"]
    probe = predictions["flat_018_empirical_mean_probe"]
    delta = probe - baseline

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_dir / "depth_sensitivity_predictions.npz",
        flat_050_baseline=baseline,
        flat_018_empirical_mean_probe=probe,
    )
    report = {
        "status": "DEPTH_SENSITIVITY_INFERENCE_ONLY_PASS",
        "training_performed": False,
        "fine_tuning_performed": False,
        "checkpoint_sha256": actual_hash,
        "frames": int(original.shape[0]),
        "input_shape": list(original.shape),
        "output_shape": list(baseline.shape),
        "input_depth_variants": input_depth_summary,
        "outputs": {
            name: {
                "min": float(value.min()),
                "max": float(value.max()),
                "mean": float(value.mean()),
                "std": float(value.std()),
            }
            for name, value in predictions.items()
        },
        "probe_minus_baseline": {
            "mae": float(np.abs(delta).mean()),
            "rmse": float(np.sqrt(np.square(delta).mean())),
            "max_abs": float(np.abs(delta).max()),
        },
        "interpretation": (
            "This measures sensitivity to replacing the synthetic constant depth "
            "0.5 with the MOVi-A audit's global mean depth (~0.18). It does not "
            "measure scene accuracy, prompt understanding, or generation quality. "
            "The empirical-mean constant is a diagnostic probe, not reconstructed depth."
        ),
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
