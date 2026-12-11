#!/usr/bin/env python3
"""P4-C4 appearance-conditioned MOVi-A scene-to-RGB experiment."""
from __future__ import annotations
import importlib.util, json, sys
from pathlib import Path
import numpy as np
import tensorflow_datasets as tfds

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("p4b_base", ROOT / "buoron/scripts/train_movi_scene_generator_p4b.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
FIELDS = ("material_label", "shape_label", "size_label")
UNKNOWN = "__UNKNOWN__"
VOCABS = {}
TRAIN_CLIPS = 256
ORIGINAL_LOAD = base.tfds.load
ORIGINAL_PREPARE = base.prepare_clip
BASE_CHANNELS = base.INPUT_CHANNELS

def token(value):
    a = np.asarray(value)
    if a.size != 1: raise ValueError(f"Expected scalar category label, got {a.shape}")
    v = a.reshape(()).item()
    if isinstance(v, bytes): v = v.decode("utf-8", "strict")
    return str(v)

def build_vocabs(ds, count):
    found = {f:set() for f in FIELDS}
    seen = 0
    for sample in tfds.as_numpy(ds.take(count)):
        inst = sample.get("instances", {})
        if not isinstance(inst, dict): raise ValueError("instances metadata is not a dictionary")
        n = len(np.asarray(inst["color"]))
        for field in FIELDS:
            arr = np.asarray(inst[field])
            if arr.shape[0] != n: raise ValueError(f"{field} length mismatch")
            for value in arr: found[field].add(token(value))
        seen += 1
    if seen != count: raise ValueError(f"Expected {count} training clips, saw {seen}")
    return {f:sorted(v) for f,v in found.items()}

def load_with_vocab(*args, **kwargs):
    ds = ORIGINAL_LOAD(*args, **kwargs)
    split = kwargs.get("split", "")
    if isinstance(split, str) and split.startswith("train[:"):
        split_count = int(split.split("[:",1)[1].split("]",1)[0])
        if TRAIN_CLIPS > split_count:
            raise ValueError("Training clip count exceeds loaded train/validation pool")
        global VOCABS
        VOCABS = build_vocabs(ds, TRAIN_CLIPS)
        print(json.dumps({"training_only_category_vocabularies":VOCABS}), flush=True)
    return ds

def prepare_with_appearance(sample):
    xs, ys, nobj, truncated = ORIGINAL_PREPARE(sample)
    raw = np.asarray(sample["segmentations"])
    if raw.ndim == 4 and raw.shape[-1] == 1: raw = raw[...,0]
    masks = [base.resize_mask(m) for m in raw]
    ids, counts = np.unique(np.concatenate([m.reshape(-1) for m in masks]), return_counts=True)
    visible = [(int(i),int(c)) for i,c in zip(ids,counts) if int(i)!=0]
    selected = [i for i,_ in sorted(visible,key=lambda z:(-z[1],z[0]))[:base.MAX_OBJECTS]]
    inst = sample.get("instances", {})
    colors = np.asarray(inst["color"],dtype=np.float32)
    if colors.ndim != 2 or colors.shape[1] != 3 or not np.isfinite(colors).all() or colors.min() < -1e-4 or colors.max() > 1.0001:
        raise ValueError(f"Invalid instance RGB colours: {colors.shape}")
    labels = {f:np.asarray(inst[f]) for f in FIELDS}
    n = colors.shape[0]
    if any(a.shape[0] != n for a in labels.values()): raise ValueError("Appearance metadata lengths differ")
    offsets = {}; cursor = 3
    for f in FIELDS: offsets[f]=cursor; cursor += len(VOCABS[f])+1
    app_list=[]
    for seg in masks:
        app=np.zeros((base.SIZE,base.SIZE,cursor),dtype=np.float32)
        for slot,oid in enumerate(selected):
            idx=oid-1
            if idx<0 or idx>=n: raise ValueError(f"Segmentation ID {oid} has no instance metadata")
            region=seg==oid
            if not region.any(): continue
            app[...,:3][region]=colors[idx]
            for f in FIELDS:
                label=token(labels[f][idx]); vocab=VOCABS[f]
                channel=vocab.index(label) if label in vocab else len(vocab)
                app[...,offsets[f]+channel][region]=1.0
        app_list.append(app)
    return [np.concatenate([x,a],axis=-1).astype(np.float32) for x,a in zip(xs,app_list)],ys,nobj,truncated

def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--train-clips",type=int,default=256)
    p.add_argument("--validation-clips",type=int,default=32)
    p.add_argument("--test-clips",type=int,default=32)
    p.add_argument("--epochs",type=int,default=12)
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--seed",type=int,default=20261230)
    a=p.parse_args()
    global TRAIN_CLIPS
    TRAIN_CLIPS = a.train_clips
    if min(a.train_clips,a.validation_clips,a.test_clips,a.epochs,a.batch_size)<1: p.error("counts must be positive")
    base.tfds.load=load_with_vocab
    base.prepare_clip=prepare_with_appearance
    def channels(): return BASE_CHANNELS+3+sum(len(VOCABS[f])+1 for f in FIELDS)
    old_make=base.make_model
    def make_model():
        base.INPUT_CHANNELS=channels()
        return old_make()
    base.make_model=make_model
    old_dataset=base.dataset_for
    def dataset_for(ds,split,batch,repeat=False,shuffle=False,counters=None):
        base.INPUT_CHANNELS=channels()
        return old_dataset(ds,split,batch,repeat,shuffle,counters)
    base.dataset_for=dataset_for
    sys.argv=[sys.argv[0],"--output-dir",str(a.output_dir),"--train-clips",str(a.train_clips),
              "--validation-clips",str(a.validation_clips),"--test-clips",str(a.test_clips),
              "--epochs",str(a.epochs),"--batch-size",str(a.batch_size),"--seed",str(a.seed)]
    base.main()
    path=a.output_dir/"p4b_results.json"
    result=json.loads(path.read_text())
    result["phase"]="P4-C4"
    result["task"]="MOVi-A instance-mask/depth/object-appearance to RGB synthesis"
    result["model"]["input_channels"]=channels()
    result["appearance_conditioning"]={"colour_channels":3,"category_fields":list(FIELDS),
        "training_only_vocabularies":VOCABS,"unknown_category_channel_per_field":True,
        "segmentation_id_mapping":"ID n maps to instances[n-1]"}
    result["data_notes"] += ["Appearance vocabularies derived from training clips only; unseen labels use explicit unknown channels.",
        "Per-object colour, material, shape and size maps are broadcast within matching instance masks.",
        "No text prompts or reference images; MOVi-A is synthetic."]
    path.write_text(json.dumps(result,indent=2))
    (a.output_dir/"P4C4_RESULTS.md").write_text(
        "# P4-C4 Appearance-Conditioned Results\n\n"
        f"- Input channels: {channels()}\n- Epochs completed: {result['training']['epochs_completed']}\n"
        f"- Test MAE: {result['test']['mae']:.6f}\n- PSNR: {result['test']['psnr_db']:.3f} dB\n"
        f"- SSIM: {result['test']['ssim']:.4f}\n\n"
        "Structured metadata-conditioned synthesis on synthetic MOVi-A; not text-to-image or real-world video generation.\n")
if __name__=="__main__": main()
