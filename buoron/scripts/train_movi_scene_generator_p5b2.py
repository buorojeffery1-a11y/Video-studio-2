#!/usr/bin/env python3
"""P5-B2B: minimal text-only synthetic scene-to-image research pilot.

The generator input is token IDs plus random noise only. Target RGB images are
used exclusively as training/evaluation targets; masks, depth and appearance
maps never enter the model.
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from PIL import Image, ImageDraw
from audit_movi_p5b2a_scene_text import scene_for_sample

LABELS = {
    "shape_label": ("cube", "cylinder", "sphere"),
    "size_label": ("small", "large"),
    "material_label": ("metal", "rubber"),
    "color_label": ("blue", "brown", "cyan", "gray", "green", "purple", "red", "yellow"),
}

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

def build_model(vocab_size, size, noise_dim=32):
    tokens = tf.keras.Input((128,), dtype=tf.int32, name="prompt_tokens")
    noise = tf.keras.Input((noise_dim,), dtype=tf.float32, name="random_noise")
    emb = tf.keras.layers.Embedding(vocab_size, 48, mask_zero=True)(tokens)
    text = tf.keras.layers.GlobalAveragePooling1D()(emb)
    x = tf.keras.layers.Concatenate()([text, noise])
    x = tf.keras.layers.Dense(4 * 4 * 128, activation="swish")(x)
    x = tf.keras.layers.Reshape((4, 4, 128))(x)
    for channels in (96, 64, 32, 16):
        x = tf.keras.layers.Conv2DTranspose(channels, 4, strides=2, padding="same")(x)
        x = tf.keras.layers.LayerNormalization()(x)
        x = tf.keras.layers.Activation("swish")(x)
    rgb = tf.keras.layers.Conv2D(3, 3, padding="same", activation="sigmoid")(x)
    model = tf.keras.Model([tokens, noise], rgb, name="p5b2_text_only_generator")
    if size != 64:
        raise ValueError("Pilot currently fixes image size at 64")
    return model

def mae(a, b):
    return float(np.mean(np.abs(a - b)))

def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    return float(10 * np.log10(1.0 / max(mse, 1e-12)))

def contact_sheet(rows, outputs, path):
    n = min(8, len(rows))
    tile, gap, label_h = 64, 6, 15
    canvas = Image.new("RGB", (4 * tile + 5 * gap, n * (tile + label_h) + (n + 1) * gap), "white")
    draw = ImageDraw.Draw(canvas)
    for i in range(n):
        prompt, target = rows[i]
        images = [target, outputs["matched"][i], outputs["shuffled"][i], outputs["ablated"][i]]
        labels = ["target", "matched", "shuffled", "ablated"]
        y = gap + i * (tile + label_h + gap)
        for j, (arr, label) in enumerate(zip(images, labels)):
            x = gap + j * (tile + gap)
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
    if min(a.train_clips, a.validation_clips, a.steps) < 1:
        p.error("clip counts and steps must be positive")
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
    model = build_model(len(vocab), 64)
    opt = tf.keras.optimizers.Adam(learning_rate=2e-4)
    rng = np.random.default_rng(a.seed)
    batch = min(8, len(train))
    losses = []
    for step in range(a.steps):
        ix = rng.integers(0, len(train), size=batch)
        z = rng.normal(size=(batch, 32)).astype(np.float32)
        with tf.GradientTape() as tape:
            pred = model([train_ids[ix], z], training=True)
            l1 = tf.reduce_mean(tf.abs(pred - train_rgb[ix]))
            dx = tf.reduce_mean(tf.abs((pred[:, :, 1:] - pred[:, :, :-1]) -
                                       (train_rgb[ix, :, 1:] - train_rgb[ix, :, :-1])))
            dy = tf.reduce_mean(tf.abs((pred[:, 1:] - pred[:, :-1]) -
                                       (train_rgb[ix, 1:] - train_rgb[ix, :-1])))
            loss = l1 + 0.05 * (dx + dy)
        grads = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables))
        losses.append(float(loss.numpy()))
        if step == 0 or (step + 1) % 100 == 0:
            print(f"seed={a.seed} step={step+1}/{a.steps} loss={losses[-1]:.5f}", flush=True)

    perm = rng.permutation(len(validation))
    if len(validation) > 1:
        # A guaranteed derangement: every validation prompt is replaced by another.
        perm = np.roll(np.arange(len(validation)), 1)
    shuffled_ids = val_ids[perm]
    # Constant unknown-token baseline avoids an all-padding sequence, which
    # would be entirely masked by Embedding(mask_zero=True).
    zero_ids = np.ones_like(val_ids)
    noise = np.zeros((len(validation), 32), dtype=np.float32)
    matched = model.predict([val_ids, noise], verbose=0)
    shuffled = model.predict([shuffled_ids, noise], verbose=0)
    ablated = model.predict([zero_ids, noise], verbose=0)
    outputs = {"matched": matched, "shuffled": shuffled, "ablated": ablated}
    report = {
        "phase": "P5-B2B", "status": "PILOT_COMPLETE",
        "training_performed": True, "checkpoint_promoted": False,
        "tfds_test_split_accessed": False, "seed": a.seed,
        "dataset": "MOVi-A synthetic Kubric",
        "train_clips": len(train), "official_validation_clips": len(validation),
        "training_steps": a.steps, "batch_size": batch,
        "model_parameters": int(model.count_params()),
        "model_inputs": ["prompt_token_ids", "random_noise"],
        "target_derived_inputs_at_inference": [],
        "train_final_loss": losses[-1],
        "matched_prompt": {"mae": mae(val_rgb, matched), "psnr_db": psnr(val_rgb, matched)},
        "shuffled_prompt": {"mae": mae(val_rgb, shuffled), "psnr_db": psnr(val_rgb, shuffled)},
        "ablated_prompt": {"mae": mae(val_rgb, ablated), "psnr_db": psnr(val_rgb, ablated)},
        "prompt_sensitivity_mean_abs_matched_vs_ablated": mae(matched, ablated),
        "matched_vs_shuffled_generated_image_mae": mae(matched, shuffled),
        "matched_minus_shuffled_target_mae": mae(val_rgb, shuffled) - mae(val_rgb, matched),
        "validation_unknown_token_count": int(np.sum(val_ids == 1)),
        "limitations": [
            "Synthetic MOVi-A only; structured template prompts, not free-form language.",
            "Single-frame image generation only; no temporal video generation.",
            "Pixel metrics do not prove semantic prompt adherence; contact sheet requires visual review.",
            "One pilot seed is not sufficient for checkpoint promotion."
        ]
    }
    model.save(a.output_dir / "p5b2_text_only.keras")
    (a.output_dir / "p5b2b_report.json").write_text(json.dumps(report, indent=2) + "\n")
    contact_sheet(validation, outputs, a.output_dir / "p5b2b_contact_sheet.png")
    print(json.dumps(report, indent=2), flush=True)

if __name__ == "__main__":
    main()
