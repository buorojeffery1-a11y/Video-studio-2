#!/usr/bin/env python3
"""P5-B2C: order-aware text-conditioned synthetic scene-to-image pilot.

Inference inputs are prompt token IDs only. The model uses a bidirectional GRU
and multi-scale FiLM conditioning in the image decoder. No random-noise input,
segmentation, depth, appearance maps, or target-derived features are supplied.
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from PIL import Image, ImageDraw
from audit_movi_p5b2a_scene_text import scene_for_sample


def load_split(name, count, size):
    ds = tfds.load("movi_a/128x128", split=f"{name}[:{count}]",
                   data_dir="gs://kubric-public/tfds", shuffle_files=False)
    rows = []
    for i, sample in enumerate(tfds.as_numpy(ds)):
        ann = scene_for_sample(sample, name, i)
        frame = np.asarray(sample["video"])[ann["selected_frame"]]
        image = Image.fromarray(frame.astype(np.uint8)).resize((size, size), Image.Resampling.BILINEAR)
        rows.append((ann["prompt"], np.asarray(image, dtype=np.float32) / 255.0))
    if len(rows) != count:
        raise RuntimeError(f"{name}: expected {count} clips, received {len(rows)}")
    return rows


def make_vocab(rows):
    words = sorted({w for prompt, _ in rows for w in re.findall(r"[a-z]+", prompt.lower())})
    return {"<pad>": 0, "<unk>": 1, **{w: i + 2 for i, w in enumerate(words)}}


def encode(prompt, vocab, max_len=128):
    ids = [vocab.get(w, 1) for w in re.findall(r"[a-z]+", prompt.lower())][:max_len]
    return np.asarray(ids + [0] * (max_len - len(ids)), dtype=np.int32)


def build_model(vocab_size, size=64):
    tokens = tf.keras.Input((128,), dtype=tf.int32, name="prompt_token_ids")
    x = tf.keras.layers.Embedding(vocab_size, 64, mask_zero=True, name="word_embedding")(tokens)
    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.GRU(96, return_sequences=False), name="order_aware_text_encoder")(x)
    text = tf.keras.layers.Dense(256, activation="swish", name="text_conditioning")(x)
    x = tf.keras.layers.Dense(4 * 4 * 192, activation="swish")(text)
    x = tf.keras.layers.Reshape((4, 4, 192))(x)
    for index, channels in enumerate((128, 96, 64, 32)):
        x = tf.keras.layers.Conv2DTranspose(channels, 4, strides=2, padding="same",
                                           name=f"upsample_{index}")(x)
        x = tf.keras.layers.LayerNormalization()(x)
        gamma = tf.keras.layers.Dense(channels, activation="tanh", name=f"film_gamma_{index}")(text)
        beta = tf.keras.layers.Dense(channels, name=f"film_beta_{index}")(text)
        gamma = tf.keras.layers.Reshape((1, 1, channels))(gamma)
        beta = tf.keras.layers.Reshape((1, 1, channels))(beta)
        scale = tf.keras.layers.Rescaling(scale=0.1, offset=1.0)(gamma)
        x = tf.keras.layers.Multiply()([x, scale])
        x = tf.keras.layers.Add()([x, beta])
        x = tf.keras.layers.Activation("swish")(x)
    rgb = tf.keras.layers.Conv2D(3, 3, padding="same", activation="sigmoid", name="rgb_output")(x)
    model = tf.keras.Model(tokens, rgb, name="p5b2c_order_aware_text_generator")
    if size != 64:
        raise ValueError("Pilot currently fixes image size at 64")
    return model


def mae(a, b):
    return float(np.mean(np.abs(a - b)))


def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    return float(10 * np.log10(1.0 / max(mse, 1e-12)))


def contact_sheet(rows, outputs, path):
    n = min(8, len(rows)); tile, gap, label_h = 64, 6, 15
    canvas = Image.new("RGB", (4 * tile + 5 * gap, n * (tile + label_h) + (n + 1) * gap), "white")
    draw = ImageDraw.Draw(canvas)
    for i in range(n):
        images = [rows[i][1], outputs["matched"][i], outputs["shuffled"][i], outputs["ablated"][i]]
        for j, (arr, label) in enumerate(zip(images, ("target", "matched", "shuffled", "ablated"))):
            x, y = gap + j * (tile + gap), gap + i * (tile + label_h + gap)
            canvas.paste(Image.fromarray(np.uint8(np.clip(arr, 0, 1) * 255)), (x, y))
            draw.text((x, y + tile), label, fill="black")
    canvas.save(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-clips", type=int, default=256)
    p.add_argument("--validation-clips", type=int, default=64)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    if min(a.train_clips, a.validation_clips, a.steps) < 1: p.error("counts and steps must be positive")
    tf.keras.utils.set_random_seed(a.seed)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    train = load_split("train", a.train_clips, 64)
    validation = load_split("validation", a.validation_clips, 64)
    vocab = make_vocab(train)
    train_ids = np.stack([encode(t, vocab) for t, _ in train])
    train_rgb = np.stack([im for _, im in train]).astype(np.float32)
    val_ids = np.stack([encode(t, vocab) for t, _ in validation])
    val_rgb = np.stack([im for _, im in validation]).astype(np.float32)
    model = build_model(len(vocab))
    opt = tf.keras.optimizers.Adam(learning_rate=2e-4)
    rng = np.random.default_rng(a.seed); batch = min(8, len(train)); losses = []
    for step in range(a.steps):
        ix = rng.integers(0, len(train), size=batch)
        with tf.GradientTape() as tape:
            pred = model(train_ids[ix], training=True)
            l1 = tf.reduce_mean(tf.abs(pred - train_rgb[ix]))
            dx = tf.reduce_mean(tf.abs((pred[:, :, 1:] - pred[:, :, :-1]) - (train_rgb[ix, :, 1:] - train_rgb[ix, :, :-1])))
            dy = tf.reduce_mean(tf.abs((pred[:, 1:] - pred[:, :-1]) - (train_rgb[ix, 1:] - train_rgb[ix, :-1])))
            loss = l1 + 0.05 * (dx + dy)
        grads = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables))
        losses.append(float(loss.numpy()))
        if step == 0 or (step + 1) % 100 == 0:
            print(f"seed={a.seed} step={step+1}/{a.steps} loss={losses[-1]:.5f}", flush=True)
    perm = np.roll(np.arange(len(validation)), 1) if len(validation) > 1 else np.arange(len(validation))
    shuffled_ids = val_ids[perm]
    # Unknown token is a non-padding ablation; model has no stochastic input.
    ablated_ids = np.ones_like(val_ids)
    matched = model.predict(val_ids, verbose=0)
    shuffled = model.predict(shuffled_ids, verbose=0)
    ablated = model.predict(ablated_ids, verbose=0)
    outputs = {"matched": matched, "shuffled": shuffled, "ablated": ablated}
    report = {
        "phase": "P5-B2C", "status": "PILOT_COMPLETE", "training_performed": True,
        "checkpoint_promoted": False, "tfds_test_split_accessed": False, "seed": a.seed,
        "dataset": "MOVi-A synthetic Kubric", "train_clips": len(train),
        "official_validation_clips": len(validation), "training_steps": a.steps, "batch_size": batch,
        "model_parameters": int(model.count_params()), "model_inputs": ["prompt_token_ids"],
        "target_derived_inputs_at_inference": [], "random_noise_input": False,
        "text_encoder": "bidirectional GRU preserving token order",
        "decoder_conditioning": "multi-scale FiLM at each upsampling stage",
        "train_final_loss": losses[-1],
        "matched_prompt": {"mae": mae(val_rgb, matched), "psnr_db": psnr(val_rgb, matched)},
        "shuffled_prompt": {"mae": mae(val_rgb, shuffled), "psnr_db": psnr(val_rgb, shuffled)},
        "ablated_prompt": {"mae": mae(val_rgb, ablated), "psnr_db": psnr(val_rgb, ablated)},
        "prompt_sensitivity_mean_abs_matched_vs_ablated": mae(matched, ablated),
        "matched_vs_shuffled_generated_image_mae": mae(matched, shuffled),
        "matched_minus_shuffled_target_mae": mae(val_rgb, shuffled) - mae(val_rgb, matched),
        "validation_unknown_token_count": int(np.sum(val_ids == 1)),
        "limitations": ["Structured synthetic template prompts, not free-form language.",
                        "Single-frame image generation only; not video generation.",
                        "Pixel metrics do not prove semantic adherence; contact sheets require visual review.",
                        "Small pilot; no checkpoint promotion."]}
    model.save(a.output_dir / "p5b2c_text_only.keras")
    (a.output_dir / "p5b2c_report.json").write_text(json.dumps(report, indent=2) + "\n")
    contact_sheet(validation, outputs, a.output_dir / "p5b2c_contact_sheet.png")
    print(json.dumps(report, indent=2), flush=True)

if __name__ == "__main__": main()
