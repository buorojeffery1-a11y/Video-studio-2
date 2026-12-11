#!/usr/bin/env python3
"""P4-C3: mask-conditioned boundary and region adherence proxies; no training."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from PIL import Image
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "buoron" / "scripts"))
import train_movi_scene_generator_p4b as p4b

PALETTE = np.asarray([[220,70,70],[70,180,90],[70,110,220],[220,180,60],
 [180,80,200],[60,190,190],[230,120,50],[130,130,130],
 [120,80,50],[210,140,170]], dtype=np.uint8)

def neighbour_masks(mask):
    up=np.zeros_like(mask); up[1:]=mask[:-1]
    down=np.zeros_like(mask); down[:-1]=mask[1:]
    left=np.zeros_like(mask); left[:,1:]=mask[:,:-1]
    right=np.zeros_like(mask); right[:,:-1]=mask[:,1:]
    return up,down,left,right

def edge_map(rgb):
    dx=np.abs(rgb[:,1:]-rgb[:,:-1]).mean(axis=-1)
    dy=np.abs(rgb[1:]-rgb[:-1]).mean(axis=-1)
    gx=np.pad(dx,((0,0),(0,1)))
    gy=np.pad(dy,((0,1),(0,0)))
    return np.sqrt(gx*gx+gy*gy)

def frame_metrics(image, target, x):
    valid=x[...,p4b.MAX_OBJECTS+1]>.5
    pred_edge=edge_map(image); target_edge=edge_map(target)
    region_errors=[]; boundary_edge_errors=[]; boundary_contrast_errors=[]
    pred_boundary_edges=[]; target_boundary_edges=[]
    pred_contrasts=[]; target_contrasts=[]
    evaluated=0
    for slot in range(p4b.MAX_OBJECTS):
        mask=(x[...,slot]>.5)&valid
        if int(mask.sum())<8: continue
        up,down,left,right=neighbour_masks(mask)
        boundary=mask & ~(up&down&left&right)
        outer=(~mask)&(up|down|left|right)&valid
        interior=mask&~boundary
        if boundary.sum()<2 or outer.sum()<2 or interior.sum()<2: continue
        region_errors.append(float(np.abs(image[mask].mean(0)-target[mask].mean(0)).mean()))
        pe=float(pred_edge[boundary].mean()); te=float(target_edge[boundary].mean())
        pred_boundary_edges.append(pe); target_boundary_edges.append(te)
        boundary_edge_errors.append(abs(pe-te))
        pc=image[boundary].mean(0)-image[outer].mean(0)
        tc=target[boundary].mean(0)-target[outer].mean(0)
        pred_contrasts.append(float(np.abs(pc).mean()))
        target_contrasts.append(float(np.abs(tc).mean()))
        boundary_contrast_errors.append(float(np.abs(pc-tc).mean()))
        evaluated+=1
    return {
      "object_region_mean_rgb_mae":float(np.mean(region_errors)) if region_errors else None,
      "mask_boundary_edge_abs_error":float(np.mean(boundary_edge_errors)) if boundary_edge_errors else None,
      "mask_boundary_contrast_abs_error":float(np.mean(boundary_contrast_errors)) if boundary_contrast_errors else None,
      "generated_boundary_edge_strength":float(np.mean(pred_boundary_edges)) if pred_boundary_edges else None,
      "target_boundary_edge_strength":float(np.mean(target_boundary_edges)) if target_boundary_edges else None,
      "generated_boundary_contrast":float(np.mean(pred_contrasts)) if pred_contrasts else None,
      "target_boundary_contrast":float(np.mean(target_contrasts)) if target_contrasts else None,
      "instance_regions_evaluated":evaluated
    }

def save_preview(path,x,pred,target):
    layout=np.zeros((p4b.SIZE,p4b.SIZE,3),np.uint8)
    for i in range(p4b.MAX_OBJECTS): layout[x[...,i]>.5]=PALETTE[i]
    pred_edge=np.uint8(np.clip(edge_map(pred)*255*3,0,255))
    target_edge=np.uint8(np.clip(edge_map(target)*255*3,0,255))
    panels=[Image.fromarray(layout),
      Image.fromarray(np.uint8(np.clip(pred*255,0,255))),
      Image.fromarray(np.uint8(np.clip(target*255,0,255))),
      Image.fromarray(pred_edge).convert("RGB"),
      Image.fromarray(target_edge).convert("RGB")]
    canvas=Image.new("RGB",(p4b.SIZE*len(panels),p4b.SIZE),"white")
    for i,im in enumerate(panels): canvas.paste(im,(i*p4b.SIZE,0))
    canvas.save(path)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--checkpoint",type=Path,required=True)
    ap.add_argument("--output-dir",type=Path,required=True)
    ap.add_argument("--test-clips",type=int,default=32)
    ap.add_argument("--checkpoint-label",type=str,default="original P4-B best_model.keras")
    a=ap.parse_args()
    if a.test_clips<1: ap.error("--test-clips must be positive")
    a.output_dir.mkdir(parents=True,exist_ok=True)
    (a.output_dir/"previews").mkdir(exist_ok=True)
    tf.keras.utils.set_random_seed(20261229)
    ds=tfds.load("movi_a/128x128",split=f"validation[:{a.test_clips}]",
      data_dir="gs://kubric-public/tfds",shuffle_files=False)
    model=tf.keras.models.load_model(a.checkpoint,
      custom_objects={"reconstruction_loss":p4b.reconstruction_loss},compile=False)
    input_channels=int(model.input_shape[-1])
    appearance_applied=False
    if input_channels != p4b.INPUT_CHANNELS:
        if input_channels < p4b.INPUT_CHANNELS:
            raise ValueError(f"Unsupported checkpoint input channels: {input_channels}")
        import train_movi_scene_generator_p4c4 as p4c4
        train_ds=tfds.load("movi_a/128x128",split="train[:256]",
          data_dir="gs://kubric-public/tfds",shuffle_files=False)
        p4c4.VOCABS=p4c4.build_vocabs(train_ds,256)
        expected=p4b.INPUT_CHANNELS+3+sum(len(p4c4.VOCABS[f])+1 for f in p4c4.FIELDS)
        if expected != input_channels:
            raise ValueError(f"P4-C4 conditioning mismatch: checkpoint expects {input_channels} channels, reconstructed {expected}")
        p4b.prepare_clip=p4c4.prepare_with_appearance
        appearance_applied=True
        print(json.dumps({"appearance_conditioning_rebuilt":True,"input_channels":expected,"training_only_vocabularies":p4c4.VOCABS}),flush=True)
    elif input_channels != p4b.INPUT_CHANNELS:
        raise ValueError(f"Unsupported checkpoint input channels: {input_channels}")
    keys=["object_region_mean_rgb_mae","mask_boundary_edge_abs_error",
      "mask_boundary_contrast_abs_error","generated_boundary_edge_strength",
      "target_boundary_edge_strength","generated_boundary_contrast",
      "target_boundary_contrast","instance_regions_evaluated"]
    vals={k:[] for k in keys}; n=0; start=time.time()
    for x,y in p4b.frame_generator(ds,"test"):
        pred=model(x[None,...],training=False)[0].numpy()
        m=frame_metrics(pred,y,x)
        for k in keys:
            if m[k] is not None: vals[k].append(m[k])
        if n<24: save_preview(a.output_dir/"previews"/f"frame_{n:02d}.png",x,pred,y)
        n+=1
        if n%96==0: print(f"Evaluated {n} frames",flush=True)
    summary={k:(float(np.mean(v)) if v else None) for k,v in vals.items()}
    result={
      "status":"COMPLETED","phase":"P4-C3","task":"mask-conditioned boundary and per-instance region adherence proxies",
      "checkpoint":a.checkpoint_label,
      "input_channels":input_channels,"appearance_conditioning_applied":appearance_applied,
      "dataset":"synthetic Kubric MOVi-A","test_clips":a.test_clips,
      "frames_evaluated":n,"metrics":summary,
      "metric_definitions":{
        "object_region_mean_rgb_mae":"Mean absolute RGB difference between generated and target average colour inside each supplied instance mask.",
        "mask_boundary_edge_abs_error":"Absolute difference in mean RGB edge magnitude along supplied mask boundaries.",
        "mask_boundary_contrast_abs_error":"Absolute difference between generated and target RGB contrast across each mask's inner boundary and one-pixel outer ring."
      },
      "limitations":[
        "These are mask-conditioned visual alignment proxies, not semantic object recognition or proof that the generated object is correct.",
        "The target RGB is used only for offline evaluation, never as model input.",
        "Only the supplied checkpoint and synthetic MOVi-A are tested.",
        "Small, overlapping, truncated or absent masks may be excluded from per-instance metrics.",
        "No training or checkpoint modification occurs."
      ],
      "runtime_seconds":round(time.time()-start,2)
    }
    (a.output_dir/"p4c3_results.json").write_text(json.dumps(result,indent=2))
    (a.output_dir/"P4C3_RESULTS.md").write_text("# P4-C3 Mask-conditioned Adherence Evaluation\n\n"+json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2),flush=True)

if __name__=="__main__": main()
