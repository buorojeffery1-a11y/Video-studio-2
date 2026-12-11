#!/usr/bin/env python3
"""P4-C: test P4-B checkpoint on held-out and controlled recombined layouts."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "buoron" / "scripts"))
import train_movi_scene_generator_p4b as p4b

SIZE = p4b.SIZE
CHANNELS = p4b.INPUT_CHANNELS

def descriptor(x):
    small = tf.image.resize(x[None, ...], (12, 12), method="area")[0]
    return small.numpy().astype(np.float32)

def make_novel_layout(x, rng):
    """Move instance masks independently; retain depth as a fixed scene cue.
    This is an intentionally artificial stress test, not a physically valid scene.
    """
    out = x.copy()
    for c in range(p4b.MAX_OBJECTS):
        if np.any(x[..., c] > 0.5):
            dy = int(rng.integers(-12, 13))
            dx = int(rng.integers(-16, 17))
            out[..., c] = np.roll(np.roll(x[..., c], dy, axis=0), dx, axis=1)
    return out

def save_preview(path, x, generated, target=None, retrieved=None):
    palette = np.asarray([[220,70,70],[70,180,90],[70,110,220],[220,180,60],
        [180,80,200],[60,190,190],[230,120,50],[130,130,130],
        [120,80,50],[210,140,170]], dtype=np.uint8)
    layout = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
    for slot in range(p4b.MAX_OBJECTS):
        layout[x[..., slot] > 0.5] = palette[slot]
    depth = np.clip(x[..., p4b.MAX_OBJECTS] * 255, 0, 255).astype(np.uint8)
    panels = [Image.fromarray(layout), Image.fromarray(depth).convert("RGB"),
              Image.fromarray(np.clip(generated*255,0,255).astype(np.uint8))]
    if target is not None:
        panels.append(Image.fromarray(np.clip(target*255,0,255).astype(np.uint8)))
    if retrieved is not None:
        panels.append(Image.fromarray(np.clip(retrieved*255,0,255).astype(np.uint8)))
    canvas = Image.new("RGB", (SIZE*len(panels), SIZE), "white")
    for i, panel in enumerate(panels):
        canvas.paste(panel, (i*SIZE, 0))
    canvas.save(path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--train-clips", type=int, default=256)
    ap.add_argument("--validation-clips", type=int, default=32)
    ap.add_argument("--test-clips", type=int, default=32)
    ap.add_argument("--retrieval-clips", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261225)
    a = ap.parse_args()
    if not a.checkpoint.exists():
        ap.error(f"checkpoint not found: {a.checkpoint}")
    a.output_dir.mkdir(parents=True, exist_ok=True)
    (a.output_dir / "heldout_previews").mkdir(exist_ok=True)
    (a.output_dir / "recombined_previews").mkdir(exist_ok=True)
    rng = np.random.default_rng(a.seed)
    tf.keras.utils.set_random_seed(a.seed)
    print("Loading the fixed clip-disjoint MOVi-A splits.", flush=True)
    train_val = tfds.load("movi_a/128x128",
        split=f"train[:{a.train_clips + a.validation_clips}]",
        data_dir="gs://kubric-public/tfds", shuffle_files=False)
    train_ds = train_val.take(a.train_clips)
    test_ds = tfds.load("movi_a/128x128", split=f"validation[:{a.test_clips}]",
        data_dir="gs://kubric-public/tfds", shuffle_files=False)
    print("Loading trained P4-B checkpoint.", flush=True)
    model = tf.keras.models.load_model(
        a.checkpoint, custom_objects={"reconstruction_loss": p4b.reconstruction_loss},
        compile=False)
    print(f"Loaded {model.name} with {model.count_params()} parameters.", flush=True)

    # Build a bounded nearest-layout retrieval bank from 16 training clips.
    bank_desc, bank_rgb = [], []
    for clip_i, (x, y) in enumerate(p4b.frame_generator(
            train_ds.take(a.retrieval_clips), "retrieval")):
        if clip_i % 2 == 0:
            bank_desc.append(descriptor(x))
            bank_rgb.append(y)
    bank_desc = np.stack(bank_desc)
    bank_rgb = np.stack(bank_rgb)
    print(f"Retrieval bank: {len(bank_desc)} sampled training frames.", flush=True)

    mae_total = psnr_total = ssim_total = retrieval_mae_total = 0.0
    n = 0
    novelty_outputs = []
    start = time.time()
    test_counter = 0
    for x, y in p4b.frame_generator(test_ds, "test"):
        pred = model(x[None, ...], training=False)[0].numpy()
        err = float(np.mean(np.abs(y - pred)))
        psnr = float(tf.image.psnr(y[None,...], pred[None,...], max_val=1.0)[0].numpy())
        ssim = float(tf.image.ssim(y[None,...], pred[None,...], max_val=1.0)[0].numpy())
        d = descriptor(x)
        distances = np.mean(np.abs(bank_desc - d[None,...]), axis=(1,2,3))
        nearest = int(np.argmin(distances))
        retrieved = bank_rgb[nearest]
        ret_err = float(np.mean(np.abs(y - retrieved)))
        mae_total += err; psnr_total += psnr; ssim_total += ssim
        retrieval_mae_total += ret_err; n += 1
        if test_counter < 12:
            save_preview(a.output_dir / "heldout_previews" / f"heldout_{test_counter:02d}.png",
                         x, pred, target=y, retrieved=retrieved)
        if test_counter < 12:
            novel_x = make_novel_layout(x, rng)
            novel_pred = model(novel_x[None,...], training=False)[0].numpy()
            novelty_outputs.append(novel_pred)
            save_preview(a.output_dir / "recombined_previews" / f"recombined_{test_counter:02d}.png",
                         novel_x, novel_pred)
        test_counter += 1
        if test_counter % 96 == 0:
            print(f"Evaluated {test_counter} held-out frames.", flush=True)

    # Output diversity is descriptive only; it is not a perceptual-quality score.
    pair_diffs = []
    for i in range(len(novelty_outputs)):
        for j in range(i+1, len(novelty_outputs)):
            pair_diffs.append(float(np.mean(np.abs(novelty_outputs[i] - novelty_outputs[j]))))
    results = {
        "status": "COMPLETED", "phase": "P4-C",
        "checkpoint": "P4-B best_model.keras",
        "dataset": "Kubric MOVi-A synthetic",
        "test": {
            "frames_evaluated": n, "mae": mae_total/max(n,1),
            "psnr_db": psnr_total/max(n,1), "ssim": ssim_total/max(n,1),
            "nearest_training_layout_retrieval_mae": retrieval_mae_total/max(n,1),
            "retrieval_bank_frames": int(len(bank_desc)),
            "retrieval_bank_clips": a.retrieval_clips
        },
        "controlled_recombination": {
            "layouts_generated": len(novelty_outputs),
            "mean_pairwise_generated_rgb_l1": float(np.mean(pair_diffs)) if pair_diffs else None,
            "method": "independent cyclic translations of per-instance mask channels; depth channels retained",
            "warning": "Artificial stress test; mask/depth alignment is intentionally not physically guaranteed. No ground-truth RGB exists for these perturbed layouts."
        },
        "limits": [
            "One P4-B checkpoint and one seed; no repeatability established.",
            "Retrieval baseline uses a bounded 16-clip training subset, not the full training set.",
            "Novel recombined layouts have no ground-truth RGB; visual inspection is required.",
            "This test does not directly measure semantic object-mask adherence or depth-order correctness in generated RGB.",
            "Kubric MOVi-A is synthetic; results do not establish real-world or text-to-video capability."
        ],
        "runtime_seconds": round(time.time()-start, 2)
    }
    (a.output_dir / "p4c_results.json").write_text(json.dumps(results, indent=2))
    lines = ["# Phase 4 P4-C — Generalization and Controlled Novelty",
        "", f"Status: {results['status']}", "",
        "## Held-out test", "",
        f"- Frames: {n}", f"- Generator MAE: {results['test']['mae']:.6f}",
        f"- Generator PSNR: {results['test']['psnr_db']:.3f} dB",
        f"- Generator SSIM: {results['test']['ssim']:.4f}",
        f"- Nearest-layout retrieval MAE: {results['test']['nearest_training_layout_retrieval_mae']:.6f}",
        f"- Retrieval bank: {len(bank_desc)} frames from {a.retrieval_clips} training clips", "",
        "## Controlled recombination", "",
        f"- Generated layouts: {len(novelty_outputs)}",
        f"- Mean pairwise generated RGB L1: {results['controlled_recombination']['mean_pairwise_generated_rgb_l1']}",
        "- Recombination is an artificial mask-translation stress test; depth is retained and may not physically align.",
        "- No target RGB exists for perturbed layouts; visual review is necessary.", "",
        "## Limitations", ""] + ["- "+s for s in results["limits"]]
    (a.output_dir / "P4C_RESULTS.md").write_text("\n".join(lines)+"\n")
    print(json.dumps(results, indent=2), flush=True)

if __name__ == "__main__":
    main()
