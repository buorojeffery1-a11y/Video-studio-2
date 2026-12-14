"""Corrected axis-order audit for MOVi-E validation clip 18."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import tensorflow_datasets as tfds
from research.p53_camera_projection_candidate import project_world_points_candidate
from research.p53_clip18_geometry_forensics import DATASET, DATA_DIR

def center_xy(box):
    b=np.asarray(box,dtype=np.float64)
    return np.asarray([(b[1]+b[3])/2,(b[0]+b[2])/2])

def l2(a,b):
    x,y=np.asarray(a,dtype=np.float64),np.asarray(b,dtype=np.float64)
    if x.shape!=(2,) or y.shape!=(2,) or not np.isfinite(x).all() or not np.isfinite(y).all(): return None
    return float(np.linalg.norm(x-y))

def inspect():
    builder=tfds.builder(DATASET,data_dir=DATA_DIR)
    ds=builder.as_dataset(split="validation",shuffle_files=False,read_config=tfds.ReadConfig(shuffle_seed=0))
    selected=list(tfds.as_numpy(ds.skip(18).take(1)))
    if not selected: raise ValueError("validation clip 18 not found")
    s=selected[0]; video=np.asarray(s["video"]); c=s["camera"]; ins=s["instances"]
    pos=np.asarray(c["positions"],dtype=np.float64); quat=np.asarray(c["quaternions"],dtype=np.float64)
    corners=np.asarray(ins["bboxes_3d"],dtype=np.float64)
    focal=float(np.asarray(c["focal_length"])); sensor=float(np.asarray(c["sensor_width"]))
    boxes=ins["bboxes"].to_list(); frames=ins["bbox_frames"].to_list()
    ip=np.asarray(ins.get("image_positions",[]),dtype=np.float64); h,w=video.shape[1:3]
    records=[]
    for f in range(len(video)):
      for row in range(corners.shape[0]):
        native=None
        if row<len(boxes):
          m=[np.asarray(b,dtype=np.float64) for b,ff in zip(boxes[row],frames[row]) if int(ff)==f]
          if m: native=m[0]
        image_pos=None
        if ip.ndim==3 and row<ip.shape[0] and f<ip.shape[1]: image_pos=ip[row,f]
        elif ip.ndim==2 and row<ip.shape[0]: image_pos=ip[row]
        pyx,valid=project_world_points_candidate(corners[row,f],pos[f],quat[f],focal,sensor,h,w)
        if not np.all(valid): continue
        cyx=np.mean(pyx,axis=0); cxy=cyx[::-1]; nxy=center_xy(native) if native is not None else None
        records.append({"frame":f,"geometry_row":row,"native_annotation_present":native is not None,
          "projected_center_yx":cyx.tolist(),"projected_center_xy":cxy.tolist(),
          "native_center_xy":nxy.tolist() if nxy is not None else None,
          "projected_yx_as_xy_l2":l2(cyx,nxy) if nxy is not None else None,
          "projected_xy_corrected_l2":l2(cxy,nxy) if nxy is not None else None,
          "image_position_direct_l2":l2(image_pos,nxy) if image_pos is not None and nxy is not None else None,
          "image_position_swapped_l2":l2(np.asarray(image_pos)[::-1],nxy) if image_pos is not None and nxy is not None else None})
    summary=[]
    for row in range(corners.shape[0]):
      subset=[r for r in records if r["geometry_row"]==row and r["native_annotation_present"]]
      item={"geometry_row":row,"matched_frames":len(subset)}
      for k in ("projected_yx_as_xy_l2","projected_xy_corrected_l2","image_position_direct_l2","image_position_swapped_l2"):
        v=[r[k] for r in subset if r[k] is not None]; item[k+"_mean"]=float(np.mean(v)) if v else None
      summary.append(item)
    summary.sort(key=lambda x: float("inf") if x["projected_xy_corrected_l2_mean"] is None else x["projected_xy_corrected_l2_mean"])
    return {"phase":"5.3.22","dataset":DATASET,"split":"validation","clip_index":18,
      "frame_count":int(len(video)),"image_positions_shape":list(ip.shape),
      "projector_contract":"returns normalized [y,x]; native box centers converted to [x,y]",
      "phase_5_3_21_caveat":"Its corner-mean comparison mixed [y,x] with [x,y]; do not interpret those center rankings.",
      "summary_ranked_by_corrected_projected_center":summary,"records":records,
      "training_performed":False,"test_split_accessed":False,"shared_projection_modified":False}

def main():
  p=argparse.ArgumentParser(); p.add_argument("--output",type=Path,required=True); a=p.parse_args()
  r=inspect(); a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(r,indent=2))
  print(json.dumps({"image_positions_shape":r["image_positions_shape"],"summary":r["summary_ranked_by_corrected_projected_center"]},indent=2))
if __name__=="__main__": main()
