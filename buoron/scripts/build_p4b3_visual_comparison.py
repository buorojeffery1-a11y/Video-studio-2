#!/usr/bin/env python3
"""Build clearly labelled, matched P4-B/P4-B3 visual comparisons. No training."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from PIL import Image, ImageDraw, ImageFont
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "buoron" / "scripts"))
import train_movi_scene_generator_p4b as base

PALETTE = np.asarray([
    [220,70,70],[70,180,90],[70,110,220],[220,180,60],
    [180,80,200],[60,190,190],[230,120,50],[130,130,130],
    [120,80,50],[210,140,170]
], dtype=np.uint8)

def find_model(root: Path) -> Path:
    found = list(root.rglob("best_model.keras"))
    if len(found) != 1:
        raise RuntimeError(f"Expected exactly one best_model.keras under {root}, found {len(found)}")
    return found[0]

def load_model(path: Path):
    model = tf.keras.models.load_model(path, compile=False)
    if tuple(model.input_shape[1:]) != (base.SIZE, base.SIZE, base.INPUT_CHANNELS):
        raise ValueError(f"Unexpected input shape for {path}: {model.input_shape}")
    return model

def make_mask(x):
    canvas = np.zeros((base.SIZE, base.SIZE, 3), dtype=np.uint8)
    for slot in range(base.MAX_OBJECTS):
        canvas[x[..., slot] > .5] = PALETTE[slot]
    return canvas

def make_depth(x):
    d = np.clip(x[..., base.MAX_OBJECTS] * 255, 0, 255).astype(np.uint8)
    valid = x[..., base.MAX_OBJECTS + 1] > .5
    rgb = np.repeat(d[..., None], 3, axis=-1)
    rgb[~valid] = 0
    return rgb

def labelled_panel(arr, label, scale=3):
    im = Image.fromarray(arr.astype(np.uint8)).resize((base.SIZE*scale, base.SIZE*scale), Image.Resampling.NEAREST)
    out = Image.new("RGB", (base.SIZE*scale, base.SIZE*scale+34), "white")
    out.paste(im, (0,34))
    draw = ImageDraw.Draw(out)
    draw.text((5,8), label, fill="black")
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p4b", type=Path, required=True)
    ap.add_argument("--p4b3", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=12)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    p4b_model = load_model(find_model(args.p4b))
    models = {"P4-B3 baseline seed 20261230": load_model(find_model(args.p4b3 / "p4b3-baseline-20261230")),
              "P4-B3 improved seed 20261230": load_model(find_model(args.p4b3 / "p4b3-region_boundary-20261230")),
              "P4-B3 baseline seed 20261231": load_model(find_model(args.p4b3 / "p4b3-baseline-20261231")),
              "P4-B3 improved seed 20261231": load_model(find_model(args.p4b3 / "p4b3-region_boundary-20261231"))}

    ds = tfds.load("movi_a/128x128", split="validation[:32]",
                   data_dir="gs://kubric-public/tfds", shuffle_files=False)
    panels_by_seed = {"20261230": [], "20261231": []}
    meta = []
    for idx, (x, target) in enumerate(base.frame_generator(ds, "test")):
        if idx >= args.samples:
            break
        inp = np.expand_dims(np.asarray(x, np.float32), 0)
        target_rgb = np.clip(np.asarray(target)*255, 0, 255).astype(np.uint8)
        p4b_rgb = np.clip(p4b_model(inp, training=False).numpy()[0]*255,0,255).astype(np.uint8)
        pred = {name: np.clip(model(inp, training=False).numpy()[0]*255,0,255).astype(np.uint8)
                for name, model in models.items()}
        common = [labelled_panel(make_mask(x), "INPUT: instance mask"),
                  labelled_panel(target_rgb, "TARGET: real MOVi frame"),
                  labelled_panel(p4b_rgb, "P4-B: original model")]
        for seed in ("20261230", "20261231"):
            panels = common + [
                labelled_panel(pred[f"P4-B3 baseline seed {seed}"], f"P4-B3 baseline {seed}"),
                labelled_panel(pred[f"P4-B3 improved seed {seed}"], f"P4-B3 improved {seed}")]
            canvas = Image.new("RGB", (sum(p.width for p in panels), max(p.height for p in panels)), "white")
            xx = 0
            for panel in panels:
                canvas.paste(panel, (xx,0)); xx += panel.width
            path = args.out / f"sample_{idx:02d}_seed_{seed}.png"
            canvas.save(path)
            panels_by_seed[seed].append(path)
        meta.append({"sample_index": idx, "panels": ["input instance mask","target RGB","original P4-B","P4-B3 baseline","P4-B3 improved"]})
    for seed, paths in panels_by_seed.items():
        if not paths:
            raise RuntimeError(f"No preview samples produced for seed {seed}")
        imgs = [Image.open(p).convert("RGB") for p in paths]
        sheet = Image.new("RGB", (imgs[0].width, sum(i.height for i in imgs)), "white")
        yy = 0
        for im in imgs:
            sheet.paste(im, (0,yy)); yy += im.height
        sheet.save(args.out / f"CONTACT_SHEET_seed_{seed}.jpg", quality=92)
    (args.out / "preview_manifest.json").write_text(json.dumps({
        "status":"COMPLETED","purpose":"visualization only; no training",
        "dataset":"MOVi-A synthetic","split":"validation[:32] held-out test partition",
        "samples":len(meta),"panel_order":meta[0]["panels"] if meta else [],
        "matched_seed_pairs":["20261230","20261231"],
        "models":["original P4-B","P4-B3 baseline","P4-B3 region_boundary improved"],
        "notes":["Target RGB is shown only for offline visual comparison, never fed to the models.",
                 "The P4-B checkpoint is loaded unchanged.",
                 "The two P4-B3 seeds are compared as matched baseline/improved pairs."]
    }, indent=2))
    print(json.dumps({"status":"COMPLETED","samples":len(meta),"output":str(args.out),
                      "contact_sheets":[str(args.out/f"CONTACT_SHEET_seed_{s}.jpg") for s in panels_by_seed]}, indent=2))

if __name__ == "__main__":
    main()
