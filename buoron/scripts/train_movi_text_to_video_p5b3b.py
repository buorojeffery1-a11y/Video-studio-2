#!/usr/bin/env python3
"""P5-B3B: small text-conditioned 8-frame video-generation baseline.

The model maps clip-level text tokens directly to an 8-frame RGB clip.
It does not receive target frames, masks, depth, or appearance maps as inputs.
This is a research baseline, not an autoregressive or production video model.
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from PIL import Image, ImageDraw
from audit_movi_p5b2a_scene_text import scene_for_sample

FRAMES = 8
SIZE = 32
MAX_LEN = 128

def load_split(name, count):
    ds = tfds.load("movi_a/128x128", split=name,
                   data_dir="gs://kubric-public/tfds", shuffle_files=False)
    rows = []
    for i, sample in enumerate(tfds.as_numpy(ds.take(count))):
        ann = scene_for_sample(sample, name, i)
        video = np.asarray(sample["video"])
        indices = np.linspace(0, len(video) - 1, FRAMES, dtype=np.int32)
        clip = []
        for frame_index in indices:
            image = Image.fromarray(video[int(frame_index)].astype(np.uint8))
            image = image.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
            clip.append(np.asarray(image, dtype=np.float32) / 255.0)
        rows.append((ann["prompt"], np.stack(clip).astype(np.float32)))
    if len(rows) < count:
        raise RuntimeError(f"{name}: requested {count} clips, received {len(rows)}")
    return rows

def make_vocab(rows):
    words = sorted({w for prompt, _ in rows for w in re.findall(r"[a-z]+", prompt.lower())})
    return {"<pad>": 0, "<unk>": 1, **{w: i + 2 for i, w in enumerate(words)}}

def encode(prompt, vocab):
    ids = [vocab.get(w, 1) for w in re.findall(r"[a-z]+", prompt.lower())][:MAX_LEN]
    return np.asarray(ids + [0] * (MAX_LEN - len(ids)), dtype=np.int32)

def build_model(vocab_size):
    tokens = tf.keras.Input((MAX_LEN,), dtype=tf.int32, name="prompt_token_ids")
    x = tf.keras.layers.Embedding(vocab_size, 64, mask_zero=True)(tokens)
    x = tf.keras.layers.Bidirectional(tf.keras.layers.GRU(96))(x)
    text = tf.keras.layers.Dense(256, activation="swish", name="text_conditioning")(x)
    x = tf.keras.layers.Dense(1 * 4 * 4 * 128, activation="swish")(text)
    x = tf.keras.layers.Reshape((1, 4, 4, 128))(x)
    for index, channels in enumerate((96, 64, 32)):
        x = tf.keras.layers.Conv3DTranspose(
            channels, 4, strides=(2, 2, 2), padding="same",
            name=f"video_upsample_{index}")(x)
        x = tf.keras.layers.LayerNormalization(axis=-1)(x)
        gamma = tf.keras.layers.Dense(channels, activation="tanh")(text)
        beta = tf.keras.layers.Dense(channels)(text)
        gamma = tf.keras.layers.Reshape((1, 1, 1, channels))(gamma)
        beta = tf.keras.layers.Reshape((1, 1, 1, channels))(beta)
        x = tf.keras.layers.Add()([
            tf.keras.layers.Multiply()([x, 1.0 + 0.1 * gamma]), beta])
        x = tf.keras.layers.Activation("swish")(x)
    video = tf.keras.layers.Conv3D(
        3, 3, padding="same", activation="sigmoid", name="rgb_video_output")(x)
    model = tf.keras.Model(tokens, video, name="p5b3b_text_to_video_baseline")
    if tuple(model.output_shape[1:]) != (FRAMES, SIZE, SIZE, 3):
        raise RuntimeError(f"Unexpected model output shape: {model.output_shape}")
    return model

def video_mae(a, b):
    return float(np.mean(np.abs(a - b)))

def temporal_mae(a, b):
    return float(np.mean(np.abs(np.diff(a, axis=1) - np.diff(b, axis=1))))

def contact_sheet(rows, outputs, path):
    n = min(6, len(rows))
    tile, gap, label_h = SIZE, 5, 13
    columns = 4
    canvas = Image.new("RGB", (columns * (FRAMES * tile + gap) + gap,
                               n * (tile + label_h + gap) + gap), "white")
    draw = ImageDraw.Draw(canvas)
    labels = ("target", "matched", "shuffled", "ablated")
    for i in range(n):
        clips = (rows[i][1], outputs["matched"][i],
                 outputs["shuffled"][i], outputs["ablated"][i])
        y = gap + i * (tile + label_h + gap)
        for j, (clip, label) in enumerate(zip(clips, labels)):
            x0 = gap + j * (FRAMES * tile + gap)
            draw.text((x0, y), label, fill="black")
            for t in range(FRAMES):
                image = Image.fromarray(np.uint8(np.clip(clip[t], 0, 1) * 255))
                canvas.paste(image, (x0 + t * tile, y + label_h))
    canvas.save(path)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-clips", type=int, default=256)
    p.add_argument("--validation-clips", type=int, default=64)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    if min(a.train_clips, a.validation_clips, a.steps) < 1:
        p.error("clip counts and steps must be positive")
    tf.keras.utils.set_random_seed(a.seed)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    a.output_dir.mkdir(parents=True, exist_ok=True)

    train = load_split("train", a.train_clips)
    validation = load_split("validation", a.validation_clips)
    vocab = make_vocab(train)
    train_ids = np.stack([encode(prompt, vocab) for prompt, _ in train])
    train_video = np.stack([clip for _, clip in train]).astype(np.float32)
    val_ids = np.stack([encode(prompt, vocab) for prompt, _ in validation])
    val_video = np.stack([clip for _, clip in validation]).astype(np.float32)

    model = build_model(len(vocab))
    optimizer = tf.keras.optimizers.Adam(learning_rate=2e-4)
    rng = np.random.default_rng(a.seed)
    batch = min(4, len(train))
    losses = []
    for step in range(a.steps):
        indices = rng.integers(0, len(train), size=batch)
        with tf.GradientTape() as tape:
            pred = model(train_ids[indices], training=True)
            target = train_video[indices]
            pixel = tf.reduce_mean(tf.abs(pred - target))
            pred_dt = pred[:, 1:] - pred[:, :-1]
            target_dt = target[:, 1:] - target[:, :-1]
            temporal = tf.reduce_mean(tf.abs(pred_dt - target_dt))
            loss = pixel + 0.15 * temporal
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        losses.append(float(loss.numpy()))
        if step == 0 or (step + 1) % 100 == 0:
            print(f"seed={a.seed} step={step+1}/{a.steps} loss={losses[-1]:.5f}", flush=True)

    permutation = np.roll(np.arange(len(validation)), 1)
    matched = model.predict(val_ids, verbose=0)
    shuffled = model.predict(val_ids[permutation], verbose=0)
    ablated = model.predict(np.ones_like(val_ids), verbose=0)
    outputs = {"matched": matched, "shuffled": shuffled, "ablated": ablated}
    report = {
        "phase": "P5-B3B", "status": "PILOT_COMPLETE",
        "training_performed": True, "checkpoint_promoted": False,
        "tfds_test_split_accessed": False, "seed": a.seed,
        "dataset": "MOVi-A 128x128; named train and official validation splits only",
        "train_clips": len(train), "official_validation_clips": len(validation),
        "frames_per_clip": FRAMES, "resolution": [SIZE, SIZE],
        "sampled_frame_positions": "8 evenly spaced frames across each source clip",
        "training_steps": a.steps, "batch_size": batch,
        "model_parameters": int(model.count_params()),
        "inference_inputs": ["clip-level prompt token IDs only"],
        "target_derived_inference_inputs": [],
        "architecture": "bidirectional GRU text encoder plus FiLM-conditioned Conv3D video decoder",
        "generation_mode": "direct 8-frame clip generation; not autoregressive",
        "prompt_method": "synthetic object attributes and coarse 2D spatial bins from P5-B2A annotations",
        "train_final_loss": losses[-1],
        "matched_prompt": {"video_mae": video_mae(val_video, matched),
                           "temporal_difference_mae": temporal_mae(val_video, matched)},
        "shuffled_prompt": {"video_mae": video_mae(val_video, shuffled),
                            "temporal_difference_mae": temporal_mae(val_video, shuffled)},
        "ablated_prompt": {"video_mae": video_mae(val_video, ablated),
                           "temporal_difference_mae": temporal_mae(val_video, ablated)},
        "matched_minus_shuffled_video_mae": video_mae(val_video, shuffled) - video_mae(val_video, matched),
        "matched_minus_ablated_video_mae": video_mae(val_video, ablated) - video_mae(val_video, matched),
        "limitations": [
            "This is a small synthetic-data baseline, not a production video model.",
            "Prompts describe static objects and coarse positions; MOVi-A does not supply verified natural-language action captions.",
            "Direct clip decoding does not yet provide autoregressive long-video generation or explicit motion control.",
            "Pixel and temporal-difference metrics do not prove semantic prompt adherence or perceptual quality.",
            "Generated preview sheets require human visual inspection.",
            "Only requested prefixes of MOVi-A train and official validation are loaded; TFDS test is never loaded."
        ]
    }
    model.save(a.output_dir / "p5b3b_text_to_video.keras")
    (a.output_dir / "p5b3b_report.json").write_text(json.dumps(report, indent=2) + "\n")
    contact_sheet(validation, outputs, a.output_dir / "p5b3b_video_contact_sheet.png")
    print(json.dumps(report, indent=2), flush=True)

if __name__ == "__main__":
    main()
