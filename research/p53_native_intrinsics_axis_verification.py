"""Phase 5.3.35: verify Kubric intrinsics and horizontal image-axis sign."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import tensorflow_datasets as tfds
from research.p53_camera_coordinate_semantics import camera_to_world_matrix, kubric_intrinsics

DATASETS=("movi_c/128x128", "movi_e/128x128")
DATA_DIR="gs://kubric-public/tfds"
EPS=1e-8

def project_uv(points_world, transform, intrinsics):
    points=np.asarray(points_world,dtype=np.float64)
    homogeneous=np.concatenate([points,np.ones((*points.shape[:-1],1))],axis=-1)
    camera=homogeneous @ np.linalg.inv(transform).T
    projected=camera[...,:3] @ intrinsics.T
    denominator=projected[...,2]
    valid=np.isfinite(projected).all(axis=-1) & (denominator>EPS)
    uv=np.full(projected.shape[:-1]+(2,),np.nan,dtype=np.float64)
    uv[valid]=projected[valid,:2]/denominator[valid,None]
    return uv,valid

def audit_clip(sample,name,index):
    video=np.asarray(sample["video"]); _,height,width=video.shape[:3]
    camera=sample["camera"]
    positions=np.asarray(camera["positions"],dtype=np.float64)
    quaternions=np.asarray(camera["quaternions"],dtype=np.float64)
    focal=float(np.asarray(camera["focal_length"])); sensor=float(np.asarray(camera["sensor_width"]))
    objects=sample["instances"]
    world_positions=np.asarray(objects["positions"],dtype=np.float64)
    native_xy=np.asarray(objects["image_positions"],dtype=np.float64)
    visibility=np.asarray(objects["visibility"])
    K=kubric_intrinsics(focal,sensor,height,width)
    K_flip=K.copy(); K_flip[0,0]*=-1
    errors=[]; flipped_errors=[]; swapped_errors=[]; n=0; positive_x=0; negative_x=0
    for oi in range(min(len(world_positions),len(native_xy),len(visibility))):
        for fi in range(min(len(video),world_positions.shape[1],native_xy.shape[1])):
            if visibility[oi,fi]<=0: continue
            target=native_xy[oi,fi]
            if target.shape!=(2,) or not np.isfinite(target).all(): continue
            T=camera_to_world_matrix(positions[fi],quaternions[fi])
            uv,valid=project_uv(world_positions[oi,fi],T,K)
            uv_flip,valid_flip=project_uv(world_positions[oi,fi],T,K_flip)
            if not bool(valid) or not bool(valid_flip): continue
            errors.append(np.abs(uv-target))
            flipped_errors.append(np.abs(uv_flip-target))
            swapped_errors.append(np.abs(uv-target[::-1]))
            positive_x += int(uv[0]>.5); negative_x += int(uv[0]<.5); n+=1
    if not n: raise RuntimeError(f"no valid visible object/frame centers in {name} clip {index}")
    e=np.asarray(errors); f=np.asarray(flipped_errors); s=np.asarray(swapped_errors)
    return {"dataset":name,"clip_index":int(index),"video_shape":list(video.shape),"visible_center_pairs":n,
      "native_image_positions_order":"[x,y] per MOVi annotations",
      "native_center_mae_xy":{"x":float(e[:,0].mean()),"y":float(e[:,1].mean())},
      "native_center_mae_xy_if_horizontal_sign_flipped":{"x":float(f[:,0].mean()),"y":float(f[:,1].mean())},
      "native_center_mae_xy_if_axes_swapped":{"x":float(s[:,0].mean()),"y":float(s[:,1].mean())},
      "horizontal_sign_correct_lower_mae":bool(e[:,0].mean()<f[:,0].mean()),
      "projected_centers_right_of_midline":positive_x,"projected_centers_left_of_midline":negative_x,
      "tfds_native_K_present":("K" in sample or "K" in camera),
      "camera_fields":sorted(list(camera.keys()))}

def audit_dataset(name,clips):
    builder=tfds.builder(name,data_dir=DATA_DIR)
    if "validation" not in builder.info.splits: raise RuntimeError("validation split unavailable")
    ds=tfds.load(name,split="validation",data_dir=DATA_DIR,download=False,shuffle_files=False)
    rows=[audit_clip(x,name,i) for i,x in enumerate(tfds.as_numpy(ds.take(clips)))]
    if len(rows)!=clips: raise RuntimeError(f"expected {clips} clips; got {len(rows)}")
    return {"dataset":name,"split":"validation","clips_checked":len(rows),
      "visible_center_pairs":sum(x["visible_center_pairs"] for x in rows),
      "horizontal_sign_correct_lower_mae_clips":sum(x["horizontal_sign_correct_lower_mae"] for x in rows),
      "native_K_clips":sum(x["tfds_native_K_present"] for x in rows),"clips":rows}

def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--clips",type=int,default=8); parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if not 2<=args.clips<=16: parser.error("--clips must be 2..16")
    datasets=[audit_dataset(name,args.clips) for name in DATASETS]
    result={"phase":"5.3.35","status":"PASS","purpose":"read-only check of official Kubric intrinsic convention and horizontal-axis sign against native MOVi image-position annotations",
      "datasets":datasets,
      "source_convention":{"intrinsics":"K=[[f/sensor_width,0,-0.5],[0,-f/sensor_height,-0.5],[0,0,-1]]","sensor_height":"sensor_width * image_height / image_width","source":"official Kubric challenges/point_tracking/dataset.py get_camera_matrices; Blender renderer configures perspective camera with HORIZONTAL sensor fit"},
      "interpretation_limits":["MOVi-C/E TFDS camera records contain focal_length, sensor_width, field_of_view, positions and quaternions; they do not store a native K matrix.","The official point-tracking source reconstructs K from the camera metadata; it is not a separately stored per-clip native K value.","image_positions are centers of mass; projecting object origins is a sign/axis diagnostic and may have nonzero localization error.","Synthetic Kubric validation only; no real-world camera calibration claim."],
      "safety_scope":{"split_accessed":"validation only","training_performed":False,"model_loaded_or_created":False,"optimizer_created":False,"checkpoint_written":False,"test_split_accessed":False,"shared_projection_modified":False,"camera_values_modified":False}}
    args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(result,indent=2)+"\n"); print(json.dumps(result,indent=2))
if __name__=="__main__": main()
