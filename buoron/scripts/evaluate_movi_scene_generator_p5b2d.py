#!/usr/bin/env python3
"""P5-B2D: expanded, no-training evaluation of P5-B2C checkpoints."""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from PIL import Image, ImageDraw
from audit_movi_p5b2a_scene_text import scene_for_sample


def load_split(name, count, size):
    # Load the named official split first, then take up to count examples.
    # MOVi-A official validation contains 250 clips, not 256.
    ds = tfds.load("movi_a/128x128", split=name,
                   data_dir="gs://kubric-public/tfds", shuffle_files=False)
    rows = []
    for i, sample in enumerate(tfds.as_numpy(ds.take(count))):
        ann = scene_for_sample(sample, name, i)
        frame = np.asarray(sample["video"])[ann["selected_frame"]]
        image = Image.fromarray(frame.astype(np.uint8)).resize(
            (size, size), Image.Resampling.BILINEAR)
        rows.append({
            "prompt": ann["prompt"],
            "image": np.asarray(image, dtype=np.float32) / 255.0,
            "visible_objects": int(ann["visible_object_count"]),
            "clip_index": i,
        })
    if len(rows) < 2:
        raise RuntimeError(f"{name}: expected at least 2 clips, received {len(rows)}")
    if len(rows) < count:
        print(f"{name}: requested {count} clips; using all {len(rows)} available clips")
    return rows


def make_vocab(rows):
    # Match P5-B2C training: rows are (prompt, image) tuples.
    words = sorted({w for prompt, _ in rows
                    for w in re.findall(r"[a-z]+", prompt.lower())})
    return {"<pad>": 0, "<unk>": 1,
            **{w: i + 2 for i, w in enumerate(words)}}


def encode(prompt, vocab, max_len=128):
    ids = [vocab.get(w, 1)
           for w in re.findall(r"[a-z]+", prompt.lower())][:max_len]
    return np.asarray(ids + [0] * (max_len - len(ids)), dtype=np.int32)


def mae(a, b):
    return float(np.mean(np.abs(a - b)))


def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    return float(10 * np.log10(1.0 / max(mse, 1e-12)))


def contact_sheet(rows, outputs, path):
    count = min(12, len(rows))
    tile, gap, label_h = 64, 7, 15
    canvas = Image.new("RGB", (4 * tile + 5 * gap,
                               count * (tile + label_h) + (count + 1) * gap),
                       "white")
    draw = ImageDraw.Draw(canvas)
    for i in range(count):
        images = [rows[i]["image"], outputs["matched"][i],
                  outputs["shuffled"][i], outputs["ablated"][i]]
        for j, (arr, label) in enumerate(zip(
                images, ("target", "matched", "shuffled", "ablated"))):
            x, y = gap + j * (tile + gap), gap + i * (tile + label_h + gap)
            canvas.paste(Image.fromarray(
                np.uint8(np.clip(arr, 0, 1) * 255)), (x, y))
            draw.text((x, y + tile), label, fill="black")
    canvas.save(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-clips", type=int, default=256,
                   help="Must match the P5-B2C checkpoint vocabulary sample.")
    p.add_argument("--validation-clips", type=int, default=256)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    if min(a.train_clips, a.validation_clips) < 2:
        p.error("clip counts must be at least 2")
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    a.output_dir.mkdir(parents=True, exist_ok=True)

    # Rebuild exactly the training-sample vocabulary used by P5-B2C.
    train = load_split("train", a.train_clips, 64)
    validation = load_split("validation", a.validation_clips, 64)
    vocab = make_vocab([(row["prompt"], row["image"]) for row in train])
    val_ids = np.stack([encode(row["prompt"], vocab) for row in validation])
    val_rgb = np.stack([row["image"] for row in validation]).astype(np.float32)

    model = tf.keras.models.load_model(a.checkpoint, compile=False, safe_mode=True)
    if model.input_shape != (None, 128) or model.output_shape[1:] != (64, 64, 3):
        raise RuntimeError(f"Unexpected checkpoint shapes: {model.input_shape}, {model.output_shape}")
    embedding = model.get_layer("word_embedding")
    if int(embedding.input_dim) != len(vocab):
        raise RuntimeError(
            f"Vocabulary mismatch: checkpoint={embedding.input_dim}, rebuilt={len(vocab)}")

    # One-position cyclic derangement ensures no validation item keeps its own prompt.
    permutation = np.roll(np.arange(len(validation)), 1)
    shuffled_ids = val_ids[permutation]
    ablated_ids = np.ones_like(val_ids)  # <unk>, not padding.
    matched = model.predict(val_ids, batch_size=8, verbose=0)
    shuffled = model.predict(shuffled_ids, batch_size=8, verbose=0)
    ablated = model.predict(ablated_ids, batch_size=8, verbose=0)
    outputs = {"matched": matched, "shuffled": shuffled, "ablated": ablated}

    if not all(np.isfinite(x).all() for x in outputs.values()):
        raise RuntimeError("Non-finite generated image values detected")
    if min(float(x.min()) for x in outputs.values()) < -1e-6 or max(
            float(x.max()) for x in outputs.values()) > 1.000001:
        raise RuntimeError("Generated RGB values outside [0,1]")

    strata = {}
    for label, predicate in (
        ("zero_objects", lambda n: n == 0),
        ("one_object", lambda n: n == 1),
        ("two_objects", lambda n: n == 2),
        ("three_or_more_objects", lambda n: n >= 3),
    ):
        indices = [i for i, row in enumerate(validation)
                   if predicate(row["visible_objects"])]
        if indices:
            target = val_rgb[indices]
            strata[label] = {
                "clips": len(indices),
                "matched_mae": mae(target, matched[indices]),
                "shuffled_mae": mae(target, shuffled[indices]),
                "ablated_mae": mae(target, ablated[indices]),
                "matched_minus_shuffled_target_mae":
                    mae(target, shuffled[indices]) - mae(target, matched[indices]),
            }

    report = {
        "phase": "P5-B2D",
        "status": "EXPANDED_EVALUATION_COMPLETE",
        "training_performed": False,
        "checkpoint_modified": False,
        "checkpoint_promoted": False,
        "tfds_test_split_accessed": False,
        "seed": a.seed,
        "dataset": "MOVi-A synthetic Kubric",
        "train_clips_for_vocab_reconstruction_only": len(train),
        "official_validation_clips": len(validation),
        "model_parameters": int(model.count_params()),
        "model_inputs": ["prompt_token_ids"],
        "target_derived_inputs_at_inference": [],
        "random_noise_input": False,
        "validation_unknown_token_count": int(np.sum(val_ids == 1)),
        "matched_prompt": {"mae": mae(val_rgb, matched),
                           "psnr_db": psnr(val_rgb, matched)},
        "shuffled_prompt": {"mae": mae(val_rgb, shuffled),
                            "psnr_db": psnr(val_rgb, shuffled)},
        "ablated_prompt": {"mae": mae(val_rgb, ablated),
                           "psnr_db": psnr(val_rgb, ablated)},
        "prompt_sensitivity_mean_abs_matched_vs_ablated": mae(matched, ablated),
        "matched_vs_shuffled_generated_image_mae": mae(matched, shuffled),
        "matched_minus_shuffled_target_mae":
            mae(val_rgb, shuffled) - mae(val_rgb, matched),
        "object_count_strata": strata,
        "finite_outputs": True,
        "rgb_range_valid": True,
        "limitations": [
            "Synthetic template prompts, not free-form human language.",
            "Single-frame image generation only; not video generation.",
            "Pixel metrics are not proof of semantic prompt adherence.",
            "Contact sheet still requires human visual review.",
            "Evaluation uses MOVi-A official validation only; test split not accessed.",
        ],
    }
    model_summary = {
        "seed": a.seed, "checkpoint": a.checkpoint.name,
        "vocabulary_size": len(vocab), "validation_clips": len(validation),
    }
    (a.output_dir / "p5b2d_report.json").write_text(
        json.dumps(report, indent=2) + "\n")
    (a.output_dir / "p5b2d_model_info.json").write_text(
        json.dumps(model_summary, indent=2) + "\n")
    contact_sheet(validation, outputs, a.output_dir / "p5b2d_contact_sheet.png")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
