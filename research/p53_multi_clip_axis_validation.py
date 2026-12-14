"""Multi-clip coordinate-order validation on MOVi-C/E validation splits.

Uses fixed clip indices 0..7 in each dataset. Compares candidate projection
centers (corrected from [y,x] to [x,y]) with native bbox centers and
image_positions. Validation-only; no training or shared-code changes.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import tensorflow_datasets as tfds
from research.p53_camera_projection_candidate import project_world_points_candidate

DATA_DIR = "gs://kubric-public/tfds"
DATASETS = ("movi_c/128x128", "movi_e/128x128")
CLIP_INDICES = tuple(range(8))

def center_xy(box):
    b=np.asarray(box,dtype=np.float64)
    return np.asarray([(b[1]+b[3])/2,(b[0]+b[2])/2])

def distance(a,b):
    x,y=np.asarray(a,dtype=np.float64),np.asarray(b,dtype=np.float64)
    if x.shape!=(2,) or y.shape!=(2,) or not np.isfinite(x).all() or not np.isfinite(y).all(): return None
    return float(np.linalg.norm(x-y))

def mean_stats(values):
    a=np.asarray([v for v in values if v is not None and np.isfinite(v)],dtype=np.float64)
    if not len(a): return {"count":0,"mean":None,"median":None,"p95":None}
    return {"count":int(len(a)),"mean":float(a.mean()),"median":float(np.median(a)),"p95":float(np.percentile(a,95))}

def audit_dataset(name):
    builder=tfds.builder(name,data_dir=DATA_DIR)
    if "validation" not in builder.info.splits: raise ValueError(f"{name}: validation split missing")
    ds=builder.as_dataset(split="validation",shuffle_files=False,read_config=tfds.ReadConfig(shuffle_seed=0))
    rows=[]
    for clip_index,sample in enumerate(tfds.as_numpy(ds.take(max(CLIP_INDICES)+1))):
      if clip_index not in CLIP_INDICES: continue
      video=np.asarray(sample["video"]); cam=sample["camera"]; ins=sample["instances"]
      pos=np.asarray(cam["positions"],dtype=np.float64); quat=np.asarray(cam["quaternions"],dtype=np.float64)
      corners=np.asarray(ins["bboxes_3d"],dtype=np.float64)
      focal=float(np.asarray(cam["focal_length"])); sensor=float(np.asarray(cam["sensor_width"]))
      boxes=ins["bboxes"].to_list() if hasattr(ins["bboxes"],"to_list") else list(ins["bboxes"])
      frames=ins["bbox_frames"].to_list() if hasattr(ins["bbox_frames"],"to_list") else list(ins["bbox_frames"])
      ip=np.asarray(ins.get("image_positions",[]),dtype=np.float64)
      h,w=video.shape[1:3]
      clip_values={"corrected":[],"uncorrected":[],"image_direct":[],"image_swapped":[]}
      for row in range(min(len(boxes),corners.shape[0])):
       fmap={int(f):np.asarray(b,dtype=np.float64) for b,f in zip(boxes[row],frames[row])}
       for frame,native_box in fmap.items():
        if frame<0 or frame>=len(video) or row>=corners.shape[0]: continue
        projected_yx,valid=project_world_points_candidate(corners[row,frame],pos[frame],quat[frame],focal,sensor,h,w)
        if not np.all(valid): continue
        center_yx=np.mean(projected_yx,axis=0); center_native=center_xy(native_box)
        clip_values["corrected"].append(distance(center_yx[::-1],center_native))
        clip_values["uncorrected"].append(distance(center_yx,center_native))
        if ip.ndim==3 and row<ip.shape[0] and frame<ip.shape[1]:
         clip_values["image_direct"].append(distance(ip[row,frame],center_native))
         clip_values["image_swapped"].append(distance(ip[row,frame][::-1],center_native))
      rows.append({"clip_index":clip_index,"frame_count":int(len(video)),
        "native_track_count":int(len(boxes)),"geometry_track_count":int(corners.shape[0]),
        "image_positions_shape":list(ip.shape),
        "corrected_projection_center_error":mean_stats(clip_values["corrected"]),
        "uncorrected_projection_center_error":mean_stats(clip_values["uncorrected"]),
        "image_positions_direct_error":mean_stats(clip_values["image_direct"]),
        "image_positions_swapped_error":mean_stats(clip_values["image_swapped"])})
    aggregate={}
    for key in ("corrected","uncorrected","image_direct","image_swapped"):
      vals=[]
      field={"corrected":"corrected_projection_center_error","uncorrected":"uncorrected_projection_center_error","image_direct":"image_positions_direct_error","image_swapped":"image_positions_swapped_error"}[key]
      for r in rows:
       # aggregate from per-clip means is intentionally labelled clip-weighted
       s=r[field]
       if s["mean"] is not None: vals.append(s["mean"])
      aggregate[key+"_clip_weighted_mean"]=float(np.mean(vals)) if vals else None
    return {"dataset":name,"split":"validation","requested_clip_indices":list(CLIP_INDICES),
      "clips_audited":len(rows),"per_clip":rows,"aggregate_clip_weighted":aggregate}

def main():
 p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);a=p.parse_args()
 reports=[audit_dataset(d) for d in DATASETS]
 out={"phase":"5.3.23","purpose":"multi-clip coordinate-order validation",
  "datasets":reports,"projector_output_order":"[y,x]","native_center_order":"[x,y]",
  "training_performed":False,"test_split_accessed":False,"shared_projection_modified":False}
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2))
 print(json.dumps(out,indent=2))
if __name__=="__main__":main()
