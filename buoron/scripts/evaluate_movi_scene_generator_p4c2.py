#!/usr/bin/env python3
"""P4-C2: structural diagnostics for the fixed P4-B layout-to-RGB checkpoint."""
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

def rgb_edge(a):
    dx = np.abs(a[:, 1:, :] - a[:, :-1, :]).mean(axis=-1)
    dy = np.abs(a[1:, :, :] - a[:-1, :, :]).mean(axis=-1)
    gx = np.pad(dx, ((0,0),(0,1)))
    gy = np.pad(dy, ((0,1),(0,0)))
    return np.sqrt(gx*gx + gy*gy)

def stats_for(image, x):
    masks = [x[...,i] > .5 for i in range(p4b.MAX_OBJECTS)]
    valid = x[...,p4b.MAX_OBJECTS+1] > .5
    depth = x[...,p4b.MAX_OBJECTS]
    fg = np.logical_or.reduce(masks) if masks else np.zeros(valid.shape,bool)
    regions = []
    for m in masks:
        if int(m.sum()) >= 4:
            regions.append(m)
    regions += [valid & ~fg]
    means, stds, counts = [], [], []
    for m in regions:
        if m.sum() >= 4:
            vals = image[m]
            means.append(vals.mean(axis=0))
            stds.append(vals.std(axis=0))
            counts.append(int(m.sum()))
    edge = rgb_edge(image)
    boundary = np.zeros(valid.shape,bool)
    for m in masks:
        if m.sum() < 4: continue
        # 4-neighbour mask boundary, evaluated on the RGB edge map.
        inner = m.copy()
        inner[1:] &= m[:-1]; inner[:-1] &= m[1:]
        inner[:,1:] &= m[:,:-1]; inner[:,:-1] &= m[:,1:]
        boundary |= (m & ~inner)
    interior = fg & ~boundary
    edge_boundary = float(edge[boundary].mean()) if boundary.any() else 0.0
    edge_interior = float(edge[interior].mean()) if interior.any() else 0.0
    depth_means=[]
    for lo,hi in [(0,.33),(.33,.67),(.67,1.01)]:
        m=valid & (depth>=lo) & (depth<hi)
        if m.sum()>=4: depth_means.append(image[m].mean(axis=0))
    return {"region_means":np.asarray(means), "region_stds":np.asarray(stds),
            "region_counts":counts, "boundary_edge":edge_boundary,
            "interior_edge":edge_interior, "depth_means":np.asarray(depth_means),
            "foreground_mean":image[fg].mean(axis=0) if fg.any() else np.zeros(3),
            "background_mean":image[valid & ~fg].mean(axis=0) if (valid & ~fg).any() else np.zeros(3)}

def preview(path,x,pred,target):
    palette=np.asarray([[220,70,70],[70,180,90],[70,110,220],[220,180,60],
      [180,80,200],[60,190,190],[230,120,50],[130,130,130],[120,80,50],[210,140,170]],np.uint8)
    layout=np.zeros((p4b.SIZE,p4b.SIZE,3),np.uint8)
    for i in range(p4b.MAX_OBJECTS): layout[x[...,i]>.5]=palette[i]
    depth=np.clip(x[...,p4b.MAX_OBJECTS]*255,0,255).astype(np.uint8)
    err=np.clip(np.abs(pred-target).mean(axis=-1)*255*4,0,255).astype(np.uint8)
    panels=[Image.fromarray(layout),Image.fromarray(depth).convert("RGB"),
      Image.fromarray(np.uint8(np.clip(pred*255,0,255))),
      Image.fromarray(np.uint8(np.clip(target*255,0,255))),
      Image.fromarray(err).convert("RGB")]
    canvas=Image.new("RGB",(p4b.SIZE*len(panels),p4b.SIZE),"white")
    for i,im in enumerate(panels): canvas.paste(im,(i*p4b.SIZE,0))
    canvas.save(path)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--checkpoint",type=Path,required=True)
    ap.add_argument("--output-dir",type=Path,required=True)
    ap.add_argument("--train-clips",type=int,default=256)
    ap.add_argument("--validation-clips",type=int,default=32)
    ap.add_argument("--test-clips",type=int,default=32)
    a=ap.parse_args()
    a.output_dir.mkdir(parents=True,exist_ok=True)
    (a.output_dir/"previews").mkdir(exist_ok=True)
    tf.keras.utils.set_random_seed(20261226)
    ds=tfds.load("movi_a/128x128",split=f"validation[:{a.test_clips}]",
       data_dir="gs://kubric-public/tfds",shuffle_files=False)
    model=tf.keras.models.load_model(a.checkpoint,
       custom_objects={"reconstruction_loss":p4b.reconstruction_loss},compile=False)
    totals={"region_mean_rgb_mae":[],"region_std_rgb_mae":[],
       "foreground_background_contrast_mae":[],"boundary_edge_abs_error":[],
       "depth_bin_mean_rgb_mae":[],"boundary_edge_generated":[],"boundary_edge_target":[],
       "interior_edge_generated":[],"interior_edge_target":[]}
    n=0; started=time.time()
    for x,y in p4b.frame_generator(ds,"test"):
        pred=model(x[None,...],training=False)[0].numpy()
        g=stats_for(pred,x); t=stats_for(y,x)
        k=min(len(g["region_means"]),len(t["region_means"]))
        if k:
            totals["region_mean_rgb_mae"].append(float(np.abs(g["region_means"][:k]-t["region_means"][:k]).mean()))
            totals["region_std_rgb_mae"].append(float(np.abs(g["region_stds"][:k]-t["region_stds"][:k]).mean()))
        gc=g["foreground_mean"]-g["background_mean"]; tc=t["foreground_mean"]-t["background_mean"]
        totals["foreground_background_contrast_mae"].append(float(np.abs(gc-tc).mean()))
        totals["boundary_edge_abs_error"].append(abs(g["boundary_edge"]-t["boundary_edge"]))
        totals["boundary_edge_generated"].append(g["boundary_edge"]); totals["boundary_edge_target"].append(t["boundary_edge"])
        totals["interior_edge_generated"].append(g["interior_edge"]); totals["interior_edge_target"].append(t["interior_edge"])
        kd=min(len(g["depth_means"]),len(t["depth_means"]))
        if kd: totals["depth_bin_mean_rgb_mae"].append(float(np.abs(g["depth_means"][:kd]-t["depth_means"][:kd]).mean()))
        if n<16: preview(a.output_dir/"previews"/f"frame_{n:02d}.png",x,pred,y)
        n+=1
        if n%96==0: print(f"Evaluated {n} held-out frames",flush=True)
    summary={k:float(np.mean(v)) if v else None for k,v in totals.items()}
    result={"status":"COMPLETED","phase":"P4-C2","checkpoint":"unchanged P4-B best_model.keras",
      "dataset":"synthetic Kubric MOVi-A","frames_evaluated":n,"metrics":summary,
      "interpretation_limits":[
       "Region statistics compare generated RGB with target RGB inside supplied instance masks; they do not identify object semantics.",
       "Boundary edge strength is a low-level image statistic, not a segmentation-based mask-adherence score.",
       "Depth-bin RGB statistics do not prove correct 3D depth ordering or geometry.",
       "Only one P4-B checkpoint/seed and one synthetic dataset family were evaluated.",
       "No training occurred; target RGB is used only for offline evaluation, never model input."
      ],"runtime_seconds":round(time.time()-started,2)}
    (a.output_dir/"p4c2_results.json").write_text(json.dumps(result,indent=2))
    (a.output_dir/"P4C2_RESULTS.md").write_text("# P4-C2 Structural Validation\n\n"+json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2),flush=True)
if __name__=="__main__": main()
