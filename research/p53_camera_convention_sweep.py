"""Diagnostic sweep of camera quaternion/order and projection conventions; never changes shared projection code."""
import argparse, itertools, json
from pathlib import Path
import numpy as np
import tensorflow_datasets as tfds

DATASETS=("movi_c/128x128","movi_e/128x128")
DATA_DIR="gs://kubric-public/tfds"
EPS=1e-6

def quat_matrix(q, order):
    q=np.asarray(q,dtype=np.float64)
    if order=="xyzw": x,y,z,w=q
    else: w,x,y,z=q
    n=np.linalg.norm([w,x,y,z])
    if n<EPS: raise ValueError("zero quaternion")
    w,x,y,z=np.array([w,x,y,z])/n
    return np.array([
      [1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
      [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
      [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]
    ])

def project_box(corners, pos, quat, focal, sensor, h, w, order, transpose, forward, sx, sy):
    R=quat_matrix(quat,order)
    cam=(np.asarray(corners,dtype=np.float64)-np.asarray(pos,dtype=np.float64)) @ (R.T if transpose else R)
    depth=forward*cam[:,2]
    if not np.isfinite(cam).all() or np.any(depth<=EPS): return None
    sh=sensor*h/w
    x=.5+sx*(cam[:,0]/depth)*(focal/sensor)
    y=.5+sy*(cam[:,1]/depth)*(focal/sh)
    return np.array([y.min(),x.min(),y.max(),x.max()])

def dataset_sweep(name):
    b=tfds.builder(name,data_dir=DATA_DIR)
    if "validation" not in b.info.splits: raise ValueError("validation split missing")
    ds=tfds.load(name,split="validation",data_dir=DATA_DIR,download=False,shuffle_files=False)
    sample=next(iter(tfds.as_numpy(ds.take(1))))
    video=np.asarray(sample["video"]); frames,h,w=video.shape[:3]
    cam=sample["camera"]; ins=sample["instances"]
    positions=np.asarray(cam["positions"],dtype=np.float64)
    quats=np.asarray(cam["quaternions"],dtype=np.float64)
    focal=float(np.asarray(cam["focal_length"])); sensor=float(np.asarray(cam["sensor_width"]))
    boxes3=np.asarray(ins["bboxes_3d"],dtype=np.float64)
    native=list(ins["bboxes"]); native_frames=list(ins["bbox_frames"])
    candidates=[]
    for order,transpose,forward,sx,sy in itertools.product(("wxyz","xyzw"),(False,True),(-1,1),(-1,1),(-1,1)):
        errors=[]; matched=0; rejected=0
        for oi,(obj_boxes,obj_frames) in enumerate(zip(native,native_frames)):
            obj_boxes=np.asarray(obj_boxes,dtype=np.float64); obj_frames=np.asarray(obj_frames,dtype=np.int64)
            for box,frame in zip(obj_boxes,obj_frames):
                pred=project_box(boxes3[oi,frame],positions[frame],quats[frame],focal,sensor,h,w,order,transpose,forward,sx,sy)
                if pred is None: rejected+=1; continue
                errors.extend(np.abs(pred-box).tolist()); matched+=1
        if errors:
            a=np.asarray(errors)
            candidates.append({"quaternion_order":order,"rotation_transposed":transpose,"forward_axis_sign":forward,
              "screen_x_sign":sx,"screen_y_sign":sy,"matched_boxes":matched,"rejected_boxes":rejected,
              "coordinate_count":int(a.size),"mae":float(a.mean()),"p95":float(np.percentile(a,95)),"max":float(a.max())})
    candidates.sort(key=lambda x:(x["mae"],-x["matched_boxes"]))
    return {"dataset":name,"split":"validation","video_shape":list(video.shape),"objects":int(boxes3.shape[0]),
      "native_box_frame_pairs":int(sum(len(x) for x in native_frames)),"candidate_count":len(candidates),
      "best_candidates":candidates[:8],"baseline_wxyz_R_minusZ_minusXY":next(
       (x for x in candidates if x["quaternion_order"]=="wxyz" and not x["rotation_transposed"] and x["forward_axis_sign"]==-1 and x["screen_x_sign"]==-1 and x["screen_y_sign"]==-1),None),
      "training_performed":False,"model_loaded_or_created":False,"optimizer_created":False,"checkpoint_written":False,"test_split_accessed":False}

def main():
    p=argparse.ArgumentParser(); p.add_argument("--output",type=Path,required=True); a=p.parse_args()
    rows=[dataset_sweep(n) for n in DATASETS]
    out={"status":"PASS","datasets":rows,"split":"validation","diagnostic_only":True,
      "interpretation":"Ranks camera convention candidates against native 2D boxes. Best score is a hypothesis, not proof; no convention is adopted and shared projection code is unchanged.",
      "training_performed":False,"model_loaded_or_created":False,"optimizer_created":False,"checkpoint_written":False,"test_split_accessed":False}
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(out,indent=2)); print(json.dumps(out,indent=2))
if __name__=="__main__": main()
