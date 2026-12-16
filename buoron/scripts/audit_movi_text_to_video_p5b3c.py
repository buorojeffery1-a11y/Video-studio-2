#!/usr/bin/env python3
"""P5-B3C read-only diagnostics for frozen P5-B3B text-to-video checkpoints."""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from PIL import Image
from audit_movi_p5b2a_scene_text import scene_for_sample

FRAMES, SIZE, MAX_LEN = 8, 32, 128
SWAPS = {
    "color": {"blue":"red","red":"blue","brown":"cyan","cyan":"brown","green":"purple","purple":"green","gray":"yellow","yellow":"gray"},
    "material": {"metal":"rubber","rubber":"metal"},
    "shape": {"cube":"sphere","sphere":"cylinder","cylinder":"cube"},
    "size": {"small":"large","large":"small"},
    "horizontal": {"left":"right","right":"left","centre":"left"},
    "vertical": {"upper":"lower","lower":"upper","middle":"upper"},
}

def load_rows(split, count):
    ds = tfds.load("movi_a/128x128", split=f"{split}[:{count}]",
                   data_dir="gs://kubric-public/tfds", shuffle_files=False)
    rows = []
    for i, sample in enumerate(tfds.as_numpy(ds)):
        ann = scene_for_sample(sample, split, i)
        video = np.asarray(sample["video"])
        indices = np.linspace(0, len(video)-1, FRAMES, dtype=np.int32)
        frames = []
        for index in indices:
            im = Image.fromarray(video[int(index)].astype(np.uint8))
            im = im.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
            frames.append(np.asarray(im, dtype=np.float32) / 255.0)
        rows.append({"prompt": ann["prompt"], "video": np.stack(frames).astype(np.float32)})
    if len(rows) != count:
        raise RuntimeError(f"{split}: expected {count} clips, got {len(rows)}")
    return rows

def make_vocab(rows):
    words = sorted({w for row in rows for w in re.findall(r"[a-z]+", row["prompt"].lower())})
    return {"<pad>":0, "<unk>":1, **{w:i+2 for i,w in enumerate(words)}}

def encode(prompt, vocab):
    ids = [vocab.get(w,1) for w in re.findall(r"[a-z]+",prompt.lower())][:MAX_LEN]
    return np.asarray(ids+[0]*(MAX_LEN-len(ids)), dtype=np.int32)

def perturb(prompt, category):
    swaps = SWAPS[category]
    words = re.findall(r"[a-z]+", prompt.lower())
    for word in words:
        if word in swaps:
            return re.sub(r"\b"+re.escape(word)+r"\b", swaps[word], prompt, count=1), word, swaps[word]
    return None, None, None

def mae(a,b):
    return float(np.mean(np.abs(a-b)))

def temporal_mae(a,b):
    return mae(np.diff(a,axis=1),np.diff(b,axis=1))

def motion_stats(video):
    delta = np.abs(np.diff(video,axis=1))
    per_clip = delta.mean(axis=(2,3,4))
    return {
        "mean_adjacent_frame_change": float(per_clip.mean()),
        "frozen_adjacent_pair_fraction": float(np.mean(per_clip < 1e-4)),
        "mean_frame_to_first_change": float(np.mean(np.abs(video[:,1:]-video[:,:1,None]).mean(axis=(2,3,4)))),
    }

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--artifacts-dir",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--validation-clips",type=int,default=250)
    p.add_argument("--train-clips-for-vocab",type=int,default=256)
    a=p.parse_args()
    if min(a.validation_clips,a.train_clips_for_vocab)<1:
        p.error("clip counts must be positive")
    train=load_rows("train",a.train_clips_for_vocab)
    val=load_rows("validation",a.validation_clips)
    vocab=make_vocab(train)
    prompts=[r["prompt"] for r in val]
    ids=np.stack([encode(x,vocab) for x in prompts])
    targets=np.stack([r["video"] for r in val])
    checkpoint_paths=sorted(a.artifacts_dir.rglob("p5b3b_text_to_video.keras"))
    if len(checkpoint_paths)!=2:
        raise RuntimeError(f"Expected exactly 2 frozen P5-B3B checkpoints, found {len(checkpoint_paths)}: {checkpoint_paths}")
    reports=[]
    for checkpoint in checkpoint_paths:
        seed_match=re.search(r"seed[_-](17|29)",str(checkpoint))
        seed=int(seed_match.group(1)) if seed_match else None
        model=tf.keras.models.load_model(checkpoint,compile=False)
        if tuple(model.input_shape[1:])!=(MAX_LEN,) or tuple(model.output_shape[1:])!=(FRAMES,SIZE,SIZE,3):
            raise RuntimeError(f"Unexpected model signature in {checkpoint}: {model.input_shape} -> {model.output_shape}")
        matched=model.predict(ids,batch_size=8,verbose=0)
        shuffled=model.predict(np.roll(ids,1,axis=0),batch_size=8,verbose=0)
        ablated=model.predict(np.ones_like(ids),batch_size=8,verbose=0)
        categories={}
        for category in SWAPS:
            changed=[]; indices=[]
            for i,prompt in enumerate(prompts):
                new_prompt,old,new=perturb(prompt,category)
                if new_prompt is not None and old in vocab and new in vocab:
                    changed.append(encode(new_prompt,vocab)); indices.append(i)
            if changed:
                changed_pred=model.predict(np.stack(changed),batch_size=8,verbose=0)
                base=matched[indices]
                categories[category]={
                    "eligible_clips":len(indices),
                    "mean_generated_video_change":mae(base,changed_pred),
                    "mean_generated_temporal_change":temporal_mae(base,changed_pred),
                    "mean_original_target_mae":mae(targets[indices],base),
                    "mean_perturbed_prompt_target_mae_not_interpretable":None,
                    "note":"Sensitivity only: original target depicts the unmodified prompt, so it is not a correctness target for the edited prompt."
                }
            else:
                categories[category]={"eligible_clips":0,"note":"No in-vocabulary substitutions available."}
        reports.append({
            "seed":seed,"checkpoint":checkpoint.name,"checkpoint_modified":False,
            "official_validation_clips":len(val),"frames_per_clip":FRAMES,"resolution":[SIZE,SIZE],
            "matched_video_mae":mae(targets,matched),
            "shuffled_video_mae":mae(targets,shuffled),
            "ablated_video_mae":mae(targets,ablated),
            "matched_temporal_difference_mae":temporal_mae(targets,matched),
            "shuffled_temporal_difference_mae":temporal_mae(targets,shuffled),
            "ablated_temporal_difference_mae":temporal_mae(targets,ablated),
            "matched_generated_motion":motion_stats(matched),
            "target_motion":motion_stats(targets),
            "prompt_attribute_sensitivity":categories,
            "model_parameters":int(model.count_params())
        })
    report={
        "phase":"P5-B3C","status":"READ_ONLY_DIAGNOSTIC_COMPLETE",
        "training_performed":False,"checkpoint_modified":False,"checkpoint_promoted":False,
        "tfds_test_split_accessed":False,
        "dataset":"MOVi-A 128x128; train prefix used only to reconstruct the exact P5-B3B vocabulary; official validation prefix used for evaluation",
        "train_clips_for_vocabulary":len(train),"official_validation_clips":len(val),
        "inference_inputs":["prompt token IDs only"],
        "diagnostics":"Matched/shuffled/ablated prompts, controlled attribute-word substitutions, frame-change and frozen-pair statistics.",
        "limitations":[
            "Attribute substitutions measure output sensitivity, not semantic correctness; edited prompts have no matching edited ground-truth video.",
            "The synthetic prompts describe static object attributes and coarse positions, not action captions.",
            "Pixel and frame-difference statistics cannot establish perceptual quality, object identity, or coherent motion.",
            "Human inspection of the generated contact sheets is still required.",
            "Only named train and official validation splits were loaded; TFDS test was not accessed."
        ],
        "seeds":reports
    }
    a.output_dir.mkdir(parents=True,exist_ok=True)
    (a.output_dir/"p5b3c_diagnostic_report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)

if __name__=="__main__":
    main()
