#!/usr/bin/env python3
"""P4-B: CPU-only MOVi-A instance-layout/depth to RGB baseline."""
from __future__ import annotations
import argparse, json, math, os, random, time
from pathlib import Path
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from PIL import Image

SIZE = 96
MAX_OBJECTS = 10
INPUT_CHANNELS = MAX_OBJECTS + 2  # ten instance masks, normalized depth, depth-valid mask

def resize_rgb(frame):
    return np.asarray(Image.fromarray(np.asarray(frame, dtype=np.uint8)).resize(
        (SIZE, SIZE), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0

def resize_mask(frame):
    a = np.squeeze(np.asarray(frame))
    return np.asarray(Image.fromarray(a.astype(np.uint16), mode="I;16").resize(
        (SIZE, SIZE), Image.Resampling.NEAREST), dtype=np.int32)

def resize_float(frame):
    a = np.squeeze(np.asarray(frame, dtype=np.float32))
    return np.asarray(Image.fromarray(a, mode="F").resize(
        (SIZE, SIZE), Image.Resampling.BILINEAR), dtype=np.float32)

def prepare_clip(sample):
    video = np.asarray(sample["video"])
    raw_masks = np.asarray(sample["segmentations"])
    if raw_masks.ndim == 4 and raw_masks.shape[-1] == 1:
        raw_masks = raw_masks[..., 0]
    masks = [resize_mask(m) for m in raw_masks]
    ids, counts = np.unique(np.concatenate([m.reshape(-1) for m in masks]), return_counts=True)
    visible = [(int(i), int(c)) for i, c in zip(ids, counts) if int(i) != 0]
    # Stable per-clip slots: retain the ten most visible instance IDs.
    selected = [i for i, _ in sorted(visible, key=lambda z: (-z[1], z[0]))[:MAX_OBJECTS]]
    metadata = sample.get("metadata", {})
    depth_range = np.asarray(metadata.get("depth_range", [0.0, 1.0]), dtype=np.float32).reshape(-1)
    if depth_range.size < 2 or not np.isfinite(depth_range[:2]).all() or depth_range[1] <= depth_range[0]:
        raise ValueError("Invalid MOVi-A depth_range metadata")
    dmin, dmax = float(depth_range[0]), float(depth_range[1])
    encoded_depth = np.asarray(sample["depth"], dtype=np.float32)
    if encoded_depth.ndim == 4 and encoded_depth.shape[-1] == 1:
        encoded_depth = encoded_depth[..., 0]
    decoded = encoded_depth / 65535.0 * (dmax - dmin) + dmin
    xs, ys = [], []
    for t in range(len(video)):
        seg = masks[t]
        inst = np.zeros((SIZE, SIZE, MAX_OBJECTS), dtype=np.float32)
        for slot, object_id in enumerate(selected):
            inst[..., slot] = (seg == object_id).astype(np.float32)
        dep = resize_float(decoded[t])
        valid = np.isfinite(dep)
        dep_norm = np.zeros_like(dep, dtype=np.float32)
        dep_norm[valid] = np.clip((dep[valid] - dmin) / (dmax - dmin), 0.0, 1.0)
        x = np.concatenate([inst, dep_norm[..., None], valid.astype(np.float32)[..., None]], axis=-1)
        y = resize_rgb(video[t])
        xs.append(x.astype(np.float32)); ys.append(y.astype(np.float32))
    return xs, ys, len(visible), max(0, len(visible) - MAX_OBJECTS)

def frame_generator(dataset, split_name, counters=None):
    clips = 0
    for sample in tfds.as_numpy(dataset):
        xs, ys, nobj, truncated = prepare_clip(sample)
        clips += 1
        if counters is not None:
            counters["clips"] += 1
            counters["objects_max"] = max(counters["objects_max"], nobj)
            counters["clips_truncated"] += int(truncated > 0)
            counters["objects_truncated_total"] += truncated
        for x, y in zip(xs, ys):
            yield x, y
    if counters is not None:
        counters[split_name + "_clips_seen"] = clips

def make_model():
    inp = tf.keras.Input((SIZE, SIZE, INPUT_CHANNELS), name="instance_layout_depth")
    def block(x, filters):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        return tf.keras.layers.Activation("relu")(x)
    c1 = block(inp, 16); p1 = tf.keras.layers.MaxPool2D()(c1)
    c2 = block(p1, 32); p2 = tf.keras.layers.MaxPool2D()(c2)
    c3 = block(p2, 64); p3 = tf.keras.layers.MaxPool2D()(c3)
    b = block(p3, 96)
    u3 = tf.keras.layers.Conv2DTranspose(64, 2, strides=2, padding="same")(b)
    u3 = block(tf.keras.layers.Concatenate()([u3, c3]), 64)
    u2 = tf.keras.layers.Conv2DTranspose(32, 2, strides=2, padding="same")(u3)
    u2 = block(tf.keras.layers.Concatenate()([u2, c2]), 32)
    u1 = tf.keras.layers.Conv2DTranspose(16, 2, strides=2, padding="same")(u2)
    u1 = block(tf.keras.layers.Concatenate()([u1, c1]), 16)
    out = tf.keras.layers.Conv2D(3, 1, activation="sigmoid", name="generated_rgb")(u1)
    return tf.keras.Model(inp, out, name="p4b_layout_to_rgb_unet")

def reconstruction_loss(y_true, y_pred):
    l1 = tf.reduce_mean(tf.abs(y_true - y_pred))
    dx_t, dx_p = y_true[:, :, 1:, :] - y_true[:, :, :-1, :], y_pred[:, :, 1:, :] - y_pred[:, :, :-1, :]
    dy_t, dy_p = y_true[:, 1:, :, :] - y_true[:, :-1, :, :], y_pred[:, 1:, :, :] - y_pred[:, :-1, :, :]
    grad = tf.reduce_mean(tf.abs(dx_t - dx_p)) + tf.reduce_mean(tf.abs(dy_t - dy_p))
    return l1 + 0.1 * grad

def dataset_for(ds, split, batch, repeat=False, shuffle=False, counters=None):
    sig = (tf.TensorSpec((SIZE, SIZE, INPUT_CHANNELS), tf.float32),
           tf.TensorSpec((SIZE, SIZE, 3), tf.float32))
    out = tf.data.Dataset.from_generator(
        lambda: frame_generator(ds, split, counters), output_signature=sig)
    if shuffle:
        out = out.shuffle(128, seed=20261224, reshuffle_each_iteration=True)
    out = out.batch(batch, drop_remainder=False)
    if repeat:
        out = out.repeat()
    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    options.threading.max_intra_op_parallelism = 1
    return out.with_options(options).prefetch(1)

def channel_mean(ds):
    total = np.zeros(3, dtype=np.float64); count = 0
    for sample in tfds.as_numpy(ds):
        v = np.asarray(sample["video"], dtype=np.float64)
        total += v.sum(axis=(0, 1, 2)); count += int(np.prod(v.shape[:3]))
    return (total / max(count, 1) / 255.0).astype(np.float32)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--train-clips", type=int, default=256)
    p.add_argument("--validation-clips", type=int, default=32)
    p.add_argument("--test-clips", type=int, default=32)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=20261224)
    a = p.parse_args()
    if min(a.train_clips, a.validation_clips, a.test_clips, a.epochs, a.batch_size) < 1:
        p.error("all counts, epochs, and batch size must be positive")
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    random.seed(a.seed); np.random.seed(a.seed); tf.keras.utils.set_random_seed(a.seed)
    try:
        tf.config.threading.set_intra_op_parallelism_threads(2)
        tf.config.threading.set_inter_op_parallelism_threads(2)
    except RuntimeError:
        pass
    a.output_dir.mkdir(parents=True, exist_ok=True)
    (a.output_dir / "previews").mkdir(exist_ok=True)
    print("Loading fixed, clip-disjoint MOVi-A splits.", flush=True)
    train_val_count = a.train_clips + a.validation_clips
    train_val = tfds.load("movi_a/128x128", split=f"train[:{train_val_count}]",
                          data_dir="gs://kubric-public/tfds", shuffle_files=False)
    train_ds = train_val.take(a.train_clips)
    val_ds = train_val.skip(a.train_clips).take(a.validation_clips)
    test_ds = tfds.load("movi_a/128x128", split=f"validation[:{a.test_clips}]",
                        data_dir="gs://kubric-public/tfds", shuffle_files=False)
    print("Computing train-only constant-color baseline.", flush=True)
    mean_rgb = channel_mean(train_ds)
    train_frames = a.train_clips * 24
    val_frames = a.validation_clips * 24
    test_frames = a.test_clips * 24
    model = make_model()
    model.compile(optimizer=tf.keras.optimizers.AdamW(learning_rate=1e-4, weight_decay=1e-5),
                  loss=reconstruction_loss, metrics=[tf.keras.metrics.MeanAbsoluteError(name="mae")])
    print(json.dumps({"model": model.name, "parameters": int(model.count_params()),
                      "train_clips": a.train_clips, "validation_clips": a.validation_clips,
                      "test_clips": a.test_clips, "epochs": a.epochs,
                      "batch_size": a.batch_size, "seed": a.seed,
                      "input_channels": INPUT_CHANNELS, "max_instance_masks": MAX_OBJECTS}), flush=True)
    train_data = dataset_for(train_ds, "train", a.batch_size, repeat=True, shuffle=True)
    val_data = dataset_for(val_ds, "validation", a.batch_size)
    callbacks = [
        tf.keras.callbacks.CSVLogger(str(a.output_dir / "training_history.csv")),
        tf.keras.callbacks.ModelCheckpoint(str(a.output_dir / "best_model.keras"),
            monitor="val_mae", mode="min", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_mae", mode="min", patience=2,
            restore_best_weights=True),
        tf.keras.callbacks.TerminateOnNaN()
    ]
    steps = math.ceil(train_frames / a.batch_size)
    val_steps = math.ceil(val_frames / a.batch_size)
    started = time.time()
    history = model.fit(train_data, epochs=a.epochs, steps_per_epoch=steps,
                        validation_data=val_data, validation_steps=val_steps,
                        callbacks=callbacks, verbose=2)
    elapsed = time.time() - started
    best_path = a.output_dir / "best_model.keras"
    if best_path.exists():
        model = tf.keras.models.load_model(best_path, custom_objects={"reconstruction_loss": reconstruction_loss})
    test_data = dataset_for(test_ds, "test", a.batch_size)
    mae_sum = psnr_sum = ssim_sum = n = 0
    baseline_sum = 0
    sample_index = 0
    palette = np.asarray([[220,70,70],[70,180,90],[70,110,220],[220,180,60],
                          [180,80,200],[60,190,190],[230,120,50],[130,130,130],
                          [120,80,50],[210,140,170]], dtype=np.uint8)
    for xb, yb in test_data:
        pred = model(xb, training=False)
        err = tf.reduce_mean(tf.abs(yb - pred), axis=[1,2,3]).numpy()
        ps = tf.image.psnr(yb, pred, max_val=1.0).numpy()
        ss = tf.image.ssim(yb, pred, max_val=1.0).numpy()
        be = tf.reduce_mean(tf.abs(yb - tf.constant(mean_rgb)[None,None,None,:]), axis=[1,2,3]).numpy()
        mae_sum += float(err.sum()); psnr_sum += float(ps.sum()); ssim_sum += float(ss.sum())
        baseline_sum += float(be.sum()); n += int(yb.shape[0])
        for j in range(int(yb.shape[0])):
            if sample_index >= 12: break
            x = xb[j].numpy(); target = yb[j].numpy(); generated = pred[j].numpy()
            layout = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
            for slot in range(MAX_OBJECTS):
                layout[x[...,slot] > 0.5] = palette[slot]
            depth = np.clip(x[...,MAX_OBJECTS] * 255, 0, 255).astype(np.uint8)
            layout[x[...,MAX_OBJECTS+1] < 0.5] = 0
            panels = [Image.fromarray(layout), Image.fromarray(depth).convert("RGB"),
                      Image.fromarray(np.clip(generated*255,0,255).astype(np.uint8)),
                      Image.fromarray(np.clip(target*255,0,255).astype(np.uint8))]
            canvas = Image.new("RGB", (SIZE*4, SIZE), "white")
            for k, im in enumerate(panels): canvas.paste(im, (k*SIZE, 0))
            canvas.save(a.output_dir / "previews" / f"test_{sample_index:02d}.png")
            sample_index += 1
    result = {
        "status": "COMPLETED", "phase": "P4-B",
        "task": "MOVi-A instance-mask-and-depth to RGB single-frame synthesis",
        "dataset": "Kubric MOVi-A synthetic",
        "split": {"train_clips":a.train_clips,"validation_clips":a.validation_clips,
                  "test_clips":a.test_clips,"frames_per_clip":24,
                  "train_frames":train_frames,"validation_frames":val_frames,"test_frames":test_frames},
        "model": {"architecture":model.name,"parameters":int(model.count_params()),
                  "input_channels":INPUT_CHANNELS,"instance_mask_slots":MAX_OBJECTS,
                  "depth_channels":2,"resolution":[SIZE,SIZE]},
        "training": {"seed":a.seed,"epochs_requested":a.epochs,
                     "epochs_completed":len(history.history.get("loss",[])),
                     "batch_size":a.batch_size,"learning_rate":1e-4,
                     "optimizer":"AdamW","loss":"L1 + 0.1 image-gradient L1",
                     "elapsed_seconds":round(elapsed,2)},
        "test": {"frames_evaluated":n,"mae":mae_sum/max(n,1),
                 "psnr_db":psnr_sum/max(n,1),"ssim":ssim_sum/max(n,1),
                 "constant_train_mean_rgb_baseline_mae":baseline_sum/max(n,1),
                 "improvement_vs_constant_baseline_pct":
                    (1-(mae_sum/max(n,1))/(baseline_sum/max(n,1)))*100 if baseline_sum else None},
        "data_notes": ["Clip-level splits: selected TFDS train clips, held-out tail of that train selection, and official TFDS validation clips.",
                       "Segmentation uses ten per-clip instance-mask slots, ordered by total visible area; excess instances are omitted and counted.",
                       "Depth is decoded using per-clip metadata depth_range and normalized consistently.",
                       "Target RGB is used only as the supervised target, never as model input.",
                       "No text prompt or reference-image identity conditioning.",
                       "One seed only; repeatability and recombined-layout generalization are not established.",
                       "Synthetic MOVi-A success does not establish real-world video generation.",
                       "Dataset and asset licensing must be reviewed before redistribution or commercial use."]
    }
    (a.output_dir / "p4b_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = ["# Phase 4 P4-B — Layout-to-RGB Baseline", "",
             f"Status: {result['status']}", "",
             "This is a constrained single-frame synthesis experiment on synthetic Kubric MOVi-A.",
             "It is not text-to-video and does not establish real-world generalization.", "",
             "## Test metrics", "",
             f"- Frames: {n}", f"- MAE: {result['test']['mae']:.6f}",
             f"- PSNR: {result['test']['psnr_db']:.3f} dB",
             f"- SSIM: {result['test']['ssim']:.4f}",
             f"- Constant train-mean RGB baseline MAE: {result['test']['constant_train_mean_rgb_baseline_mae']:.6f}",
             f"- Improvement vs constant baseline: {result['test']['improvement_vs_constant_baseline_pct']:.2f}%", "",
             "## Training", "", f"- Parameters: {model.count_params():,}",
             f"- Epochs completed: {result['training']['epochs_completed']}",
             f"- Runtime: {elapsed:.1f} seconds", "",
             "## Limitations", ""] + ["- "+s for s in result["data_notes"]]
    (a.output_dir / "P4B_RESULTS.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)

if __name__ == "__main__":
    main()
