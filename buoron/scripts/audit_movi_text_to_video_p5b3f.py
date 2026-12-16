#!/usr/bin/env python3
"""Read-only P5-B3F counterfactual direction-control audit for frozen P5-B3E models."""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw
from train_movi_text_to_video_p5b3e import load_split, make_vocab, encode, mae, temporal_mae

DIRECTION_SWAPS = (
    ("diagonally down and right", "diagonally up and left"),
    ("diagonally up and left", "diagonally down and right"),
    ("diagonally down and left", "diagonally up and right"),
    ("diagonally up and right", "diagonally down and left"),
    ("downward", "upward"),
    ("upward", "downward"),
    ("right", "left"),
    ("left", "right"),
)

def flip_directions(caption: str) -> str:
    placeholders = {}
    text = caption
    for i, (src, dst) in enumerate(DIRECTION_SWAPS):
        token = f"__DIRECTION_SWAP_{i}__"
        pattern = re.compile(r"\\b" + re.escape(src) + r"\\b")
        if pattern.search(text):
            text = pattern.sub(token, text)
            placeholders[token] = dst
    for token, dst in placeholders.items():
        text = text.replace(token, dst)
    return text

def paired_summary(correct_errors, counter_errors):
    a = np.asarray(correct_errors, dtype=np.float64)
    b = np.asarray(counter_errors, dtype=np.float64)
    delta = b - a
    rng = np.random.default_rng(20261216)
    boot = np.empty(2000, dtype=np.float64)
    for i in range(len(boot)):
        ix = rng.integers(0, len(delta), size=len(delta))
        boot[i] = float(np.mean(delta[ix]))
    return {
        "clips_evaluated": int(len(delta)),
        "correct_prompt_mae_mean": float(a.mean()),
        "direction_flipped_prompt_mae_mean": float(b.mean()),
        "mean_counterfactual_minus_correct_mae": float(delta.mean()),
        "median_counterfactual_minus_correct_mae": float(np.median(delta)),
        "fraction_correct_prompt_lower_mae": float(np.mean(delta > 0)),
        "paired_bootstrap_95pct_ci_for_mae_delta": [
            float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
        ],
    }

def save_sheet(path, targets, correct, flipped, count=4):
    count = min(count, len(targets))
    w, h, frames = 32, 32, targets.shape[1]
    labels = (("target", targets), ("correct caption", correct), ("direction flipped", flipped))
    canvas = Image.new("RGB", (len(labels) * frames * w, count * (h + 18)), "white")
    draw = ImageDraw.Draw(canvas)
    for row in range(count):
        for col, (label, values) in enumerate(labels):
            x0 = col * frames * w
            y0 = row * (h + 18)
            draw.text((x0 + 2, y0), label, fill="black")
            for t in range(frames):
                frame = np.uint8(np.clip(values[row, t], 0, 1) * 255)
                canvas.paste(Image.fromarray(frame), (x0 + t * w, y0 + 18))
    canvas.save(path)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--train-clips", type=int, default=256)
    p.add_argument("--validation-clips", type=int, default=64)
    p.add_argument("--artifact-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    if min(a.train_clips, a.validation_clips) < 2:
        p.error("clip counts must be at least 2")
    tf.keras.utils.set_random_seed(a.seed)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    a.output_dir.mkdir(parents=True, exist_ok=True)

    train = load_split("train", a.train_clips)
    val = load_split("validation", a.validation_clips)
    vocab = make_vocab([caption for caption, _ in train])
    targets = np.stack([video for _, video in val]).astype(np.float32)
    captions = [caption for caption, _ in val]
    flipped_captions = [flip_directions(c) for c in captions]
    eligible = np.asarray([x != y for x, y in zip(captions, flipped_captions)])
    if not bool(eligible.any()):
        raise RuntimeError("No validation captions contained a swappable direction label")
    target = targets[eligible]
    correct_ids = np.stack([encode(c, vocab) for c, ok in zip(captions, eligible) if ok])
    flipped_ids = np.stack([encode(c, vocab) for c, ok in zip(flipped_captions, eligible) if ok])

    reports = {}
    sheets = None
    for condition in ("matched", "shuffled", "ablated"):
        path = a.artifact_dir / f"p5b3e_{condition}_seed_{a.seed}.keras"
        if not path.is_file():
            raise FileNotFoundError(f"Missing frozen checkpoint: {path}")
        model = tf.keras.models.load_model(path, compile=False)
        correct = model.predict(correct_ids, batch_size=4, verbose=0)
        flipped = model.predict(flipped_ids, batch_size=4, verbose=0)
        correct_errors = [mae(t, pred) for t, pred in zip(target, correct)]
        flipped_errors = [mae(t, pred) for t, pred in zip(target, flipped)]
        reports[condition] = {
            "checkpoint": path.name,
            "correct_vs_direction_flipped": paired_summary(correct_errors, flipped_errors),
            "temporal_difference_mae_correct_prompt": temporal_mae(target, correct),
            "temporal_difference_mae_direction_flipped_prompt": temporal_mae(target, flipped),
            "generated_video_difference_mae": mae(correct, flipped),
        }
        if condition == "matched":
            sheets = (target, correct, flipped)
        del model
        tf.keras.backend.clear_session()

    save_sheet(a.output_dir / f"p5b3f_counterfactual_seed_{a.seed}.png", *sheets)
    report = {
        "phase": "P5-B3F",
        "status": "READ_ONLY_EVALUATION_COMPLETE",
        "seed": a.seed,
        "dataset": "MOVi-A synthetic Kubric",
        "train_clips_for_vocab_only": a.train_clips,
        "official_validation_clips_loaded": a.validation_clips,
        "directional_validation_clips_evaluated": int(eligible.sum()),
        "frames_per_clip": 8,
        "resolution": [32, 32],
        "checkpoints_loaded": list(reports),
        "results": reports,
        "safeguards": {
            "training_performed": False,
            "optimizer_created": False,
            "checkpoint_modified": False,
            "checkpoint_promoted": False,
            "tfds_test_split_accessed": False,
            "splits_read": ["train", "validation"],
        },
        "interpretation_limits": [
            "Direction-swapped prompts are counterfactual interventions, not new ground-truth annotations.",
            "Lower pixel MAE for the correct caption is evidence of alignment only, not proof of semantic understanding.",
            "The small 32x32 synthetic MOVi-A benchmark does not establish real-world generalization.",
            "Generated contact sheets require human visual review.",
            "No model is promoted by this audit.",
        ],
    }
    (a.output_dir / "p5b3f_report.json").write_text(json.dumps(report, indent=2) + "\\n")
    print(json.dumps(report, indent=2), flush=True)

if __name__ == "__main__":
    main()
