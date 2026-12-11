#!/usr/bin/env python3
"""P4-C5: P4-C4 appearance conditioning with a modest SSIM-aware detail loss."""
from __future__ import annotations
import importlib.util
import json
import sys
from pathlib import Path
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "p4c4_base", ROOT / "buoron/scripts/train_movi_scene_generator_p4c4.py"
)
p4c4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p4c4)
base = p4c4.base
ORIGINAL_LOSS = base.reconstruction_loss

@tf.keras.utils.register_keras_serializable(package="P4C5")
def ssim_detail_loss(y_true, y_pred):
    l1 = tf.reduce_mean(tf.abs(y_true - y_pred))
    dx_t = y_true[:, :, 1:, :] - y_true[:, :, :-1, :]
    dx_p = y_pred[:, :, 1:, :] - y_pred[:, :, :-1, :]
    dy_t = y_true[:, 1:, :, :] - y_true[:, :-1, :, :]
    dy_p = y_pred[:, 1:, :, :] - y_pred[:, :-1, :, :]
    grad = tf.reduce_mean(tf.abs(dx_t - dx_p)) + tf.reduce_mean(tf.abs(dy_t - dy_p))
    ssim = tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=1.0, filter_size=7))
    return l1 + 0.1 * grad + 0.15 * (1.0 - ssim)

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-clips", type=int, default=256)
    parser.add_argument("--validation-clips", type=int, default=32)
    parser.add_argument("--test-clips", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261230)
    args = parser.parse_args()
    if min(args.train_clips, args.validation_clips, args.test_clips, args.epochs, args.batch_size) < 1:
        parser.error("counts must be positive")
    base.reconstruction_loss = ssim_detail_loss
    sys.argv = [
        sys.argv[0], "--output-dir", str(args.output_dir),
        "--train-clips", str(args.train_clips),
        "--validation-clips", str(args.validation_clips),
        "--test-clips", str(args.test_clips),
        "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
        "--seed", str(args.seed),
    ]
    p4c4.main()
    result_path = args.output_dir / "p4b_results.json"
    result = json.loads(result_path.read_text())
    result["phase"] = "P4-C5"
    result["experiment"] = "P4-C4 appearance conditioning plus SSIM-aware detail loss"
    result["training"]["loss"] = "L1 + 0.1 image-gradient L1 + 0.15 (1 - mean SSIM)"
    result["training"]["ssim_loss_weight"] = 0.15
    result["training"]["ssim_filter_size"] = 7
    result["data_notes"].append("Only the reconstruction objective changed from P4-C4; architecture, inputs, split, optimizer, learning rate, batch size and epoch budget are held fixed.")
    result_path.write_text(json.dumps(result, indent=2))
    (args.output_dir / "P4C5_RESULTS.md").write_text(
        "# P4-C5 SSIM-Aware Detail Results\n\n"
        f"- Seed: {args.seed}\n- Epochs completed: {result['training']['epochs_completed']}\n"
        f"- Test MAE: {result['test']['mae']:.6f}\n"
        f"- PSNR: {result['test']['psnr_db']:.3f} dB\n"
        f"- SSIM: {result['test']['ssim']:.4f}\n"
        "- Objective: L1 + 0.1 gradient L1 + 0.15 (1 - mean SSIM)\n"
        "- Synthetic MOVi-A only; not text-to-image or real-world generation.\n"
    )

if __name__ == "__main__":
    main()
