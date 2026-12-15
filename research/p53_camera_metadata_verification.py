"""Phase 5.3.33 read-only camera metadata and coordinate-convention verification."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import tensorflow_datasets as tfds

DATASETS = ("movi_c/128x128", "movi_e/128x128")
DATA_DIR = "gs://kubric-public/tfds"
EPS = 1e-8


def quat_matrix(q, order="wxyz"):
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all():
        raise ValueError("quaternion must contain four finite values")
    if order == "wxyz": w,x,y,z = q
    elif order == "xyzw": x,y,z,w = q
    else: raise ValueError("unsupported quaternion order")
    norm = float(np.linalg.norm(q))
    if norm < EPS: raise ValueError("zero-norm quaternion")
    w,x,y,z = np.array([w,x,y,z], dtype=np.float64) / norm
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
      [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
      [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]], dtype=np.float64)


def quaternion_diagnostics(quaternions):
    q = np.asarray(quaternions, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 4: raise ValueError("quaternions must have shape [T,4]")
    finite = np.isfinite(q).all(axis=1)
    norms = np.linalg.norm(q, axis=1)
    nonzero = norms > EPS
    valid = finite & nonzero
    normalized = np.zeros_like(q)
    normalized[valid] = q[valid] / norms[valid, None]
    norm_error = np.abs(norms[valid] - 1.0)
    orth_errors, determinants = [], []
    for row in normalized[valid]:
        rot = quat_matrix(row)
        orth_errors.append(float(np.linalg.norm(rot.T @ rot - np.eye(3), ord="fro")))
        determinants.append(float(np.linalg.det(rot)))
    adjacent_angles = []
    for i in range(1, len(normalized)):
        if valid[i-1] and valid[i]:
            dot = float(np.clip(abs(np.dot(normalized[i-1], normalized[i])), 0.0, 1.0))
            adjacent_angles.append(float(2.0 * np.arccos(dot)))
    return {"frames": int(len(q)), "finite_frames": int(finite.sum()),
      "zero_norm_frames": int((finite & ~nonzero).sum()),
      "nonfinite_frames": int((~finite).sum()),
      "norm_min": float(norms[valid].min()) if valid.any() else None,
      "norm_max": float(norms[valid].max()) if valid.any() else None,
      "max_abs_unit_norm_error": float(norm_error.max()) if norm_error.size else None,
      "rotation_matrix_max_orthogonality_error": max(orth_errors) if orth_errors else None,
      "rotation_matrix_determinant_min": min(determinants) if determinants else None,
      "rotation_matrix_determinant_max": max(determinants) if determinants else None,
      "adjacent_rotation_step_max_degrees": float(np.degrees(max(adjacent_angles))) if adjacent_angles else None,
      "adjacent_rotation_step_median_degrees": float(np.degrees(np.median(adjacent_angles))) if adjacent_angles else None,
      "q_and_minus_q_treated_as_same_rotation": True,
      "all_frames_finite_and_nonzero": bool(valid.all()),
      "all_rotation_matrices_proper_orthonormal": bool(orth_errors and max(orth_errors) < 1e-8 and min(determinants) > 0.999999 and max(determinants) < 1.000001)}


def camera_frame_audit(camera, video_frame_count):
    required = ("positions", "quaternions", "focal_length", "sensor_width")
    missing = [k for k in required if k not in camera]
    if missing: return {"status":"FAIL","missing_fields":missing}
    positions = np.asarray(camera["positions"], dtype=np.float64)
    quats = np.asarray(camera["quaternions"], dtype=np.float64)
    focal = np.asarray(camera["focal_length"], dtype=np.float64)
    sensor = np.asarray(camera["sensor_width"], dtype=np.float64)
    pos_shape = positions.ndim == 2 and positions.shape[1] == 3
    quat_shape = quats.ndim == 2 and quats.shape[1] == 4
    pos_frames = int(positions.shape[0]) if positions.ndim else 0
    quat_frames = int(quats.shape[0]) if quats.ndim else 0
    qdiag = quaternion_diagnostics(quats) if quat_shape else None
    pos_finite = bool(np.isfinite(positions).all()) if pos_shape else False
    focal_valid = bool(focal.size == 1 and np.isfinite(focal).all() and float(focal.reshape(-1)[0]) > 0)
    sensor_valid = bool(sensor.size == 1 and np.isfinite(sensor).all() and float(sensor.reshape(-1)[0]) > 0)
    aligned = pos_frames == video_frame_count and quat_frames == video_frame_count and pos_frames == quat_frames
    checks = {"positions_shape_Tx3":pos_shape,"quaternions_shape_Tx4":quat_shape,
      "camera_position_frames_match_video":pos_frames == video_frame_count,
      "camera_quaternion_frames_match_video":quat_frames == video_frame_count,
      "position_and_quaternion_frame_counts_match":pos_frames == quat_frames,
      "camera_positions_all_finite":pos_finite,
      "quaternions_all_finite_nonzero":bool(qdiag and qdiag["all_frames_finite_and_nonzero"]),
      "quaternion_rotations_proper_orthonormal":bool(qdiag and qdiag["all_rotation_matrices_proper_orthonormal"]),
      "focal_length_positive_scalar":focal_valid,"sensor_width_positive_scalar":sensor_valid}
    return {"status":"PASS" if all(checks.values()) else "FAIL","video_frame_count":int(video_frame_count),
      "position_frame_count":pos_frames,"quaternion_frame_count":quat_frames,
      "camera_arrays_frame_aligned":bool(aligned),"checks":checks,"quaternion_diagnostics":qdiag,
      "camera_position_range_xyz":np.stack([positions.min(axis=0),positions.max(axis=0)]).tolist() if pos_shape and pos_finite else None,
      "focal_length_raw":focal.tolist(),"sensor_width_raw":sensor.tolist()}


def project_box_order(corners, pos, quat, focal, sensor, height, width, order):
    rot = quat_matrix(quat, order)
    cam = (np.asarray(corners, dtype=np.float64) - np.asarray(pos, dtype=np.float64)) @ rot
    depth = -cam[:,2]
    if not np.isfinite(cam).all() or np.any(depth <= EPS): return None
    sensor_h = sensor * height / width
    x = 0.5 + cam[:,0] / depth * (focal / sensor)
    y = 0.5 - cam[:,1] / depth * (focal / sensor_h)
    return np.array([y.min(),x.min(),y.max(),x.max()])


def compare_quaternion_orders(sample):
    video = np.asarray(sample["video"]); _,h,w = video.shape[:3]
    camera=sample["camera"]; inst=sample["instances"]
    pos=np.asarray(camera["positions"],dtype=np.float64); quat=np.asarray(camera["quaternions"],dtype=np.float64)
    focal=float(np.asarray(camera["focal_length"])); sensor=float(np.asarray(camera["sensor_width"]))
    b3=np.asarray(inst["bboxes_3d"],dtype=np.float64); b2=list(inst["bboxes"]); frames=list(inst["bbox_frames"])
    scores={}
    for order in ("wxyz","xyzw"):
        errors=[]; matched=0; rejected=0
        for oi,(boxes,box_frames) in enumerate(zip(b2,frames)):
            for target,frame in zip(np.asarray(boxes,dtype=np.float64),np.asarray(box_frames,dtype=np.int64)):
                if frame < 0 or frame >= len(pos) or frame >= len(quat) or oi >= len(b3): rejected+=1; continue
                pred=project_box_order(b3[oi,frame],pos[frame],quat[frame],focal,sensor,h,w,order)
                if pred is None: rejected+=1; continue
                errors.extend(np.abs(pred-target).tolist()); matched+=1
        scores[order]={"matched_boxes":matched,"rejected_boxes":rejected,
          "coordinate_mae":float(np.mean(errors)) if errors else None}
    a,b=scores["wxyz"]["coordinate_mae"],scores["xyzw"]["coordinate_mae"]
    scores["lower_error_order"] = ("wxyz" if a is not None and b is not None and a < b else
      "xyzw" if a is not None and b is not None and b < a else "tie_or_insufficient_matches")
    scores["interpretation_limit"] = "This is a cross-check against synthetic native 2D boxes under the already validated remaining projection convention; it is not independent physical camera ground truth."
    return scores


def inspect_clip(sample, dataset, clip_index):
    video=np.asarray(sample["video"]); camera=sample["camera"]
    if video.ndim != 4: raise ValueError(f"Unexpected video shape: {video.shape}")
    audit=camera_frame_audit(camera,int(video.shape[0]))
    convention=compare_quaternion_orders(sample) if audit["status"] == "PASS" else None
    return {"dataset":dataset,"clip_index":int(clip_index),"video_shape":list(video.shape),
      "camera_audit":audit,"quaternion_order_cross_check":convention}


def audit_dataset(name, clips):
    builder=tfds.builder(name,data_dir=DATA_DIR)
    if "validation" not in builder.info.splits: raise RuntimeError(f"{name}: validation split unavailable")
    ds=tfds.load(name,split="validation",data_dir=DATA_DIR,download=False,shuffle_files=False)
    rows=[inspect_clip(x,name,i) for i,x in enumerate(tfds.as_numpy(ds.take(clips)))]
    if len(rows)!=clips: raise RuntimeError(f"{name}: expected {clips} clips, got {len(rows)}")
    statuses=[r["camera_audit"]["status"] for r in rows]
    order_counts={o:sum(1 for r in rows if r["quaternion_order_cross_check"] and r["quaternion_order_cross_check"]["lower_error_order"]==o) for o in ("wxyz","xyzw","tie_or_insufficient_matches")}
    return {"dataset":name,"split":"validation","clips_checked":len(rows),
      "camera_audit_pass_clips":statuses.count("PASS"),"camera_audit_fail_clips":statuses.count("FAIL"),
      "quaternion_order_lower_error_clip_counts":order_counts,"clips":rows}


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--clips",type=int,default=8); p.add_argument("--output",type=Path,required=True); a=p.parse_args()
    if not 2 <= a.clips <= 16: p.error("--clips must be between 2 and 16")
    datasets=[audit_dataset(n,a.clips) for n in DATASETS]
    failures=[(d["dataset"],r["clip_index"]) for d in datasets for r in d["clips"] if r["camera_audit"]["status"]!="PASS"]
    result={"phase":"5.3.33","status":"PASS" if not failures else "REVIEW_REQUIRED",
      "purpose":"read-only camera metadata integrity, frame synchronization, and quaternion convention cross-check",
      "datasets":datasets,"camera_audit_failures":[{"dataset":d,"clip_index":i} for d,i in failures],
      "conclusions":{"camera_frame_alignment":"verified" if not failures else "not fully verified; inspect failing clips",
        "quaternion_component_order":"supported by cross-check only; synthetic 2D boxes are not independent physical ground truth",
        "coordinate_convention":"rotation matrices were checked for mathematical validity; handedness/world-axis semantics cannot be proven from numeric metadata alone",
        "frame_correspondence":"camera array lengths were compared to video frame count; this does not independently prove temporal timestamp semantics"},
      "limitations":["Only synthetic Kubric MOVi validation data were inspected.","A shape and orthogonality audit cannot establish the semantic meaning of each coordinate axis.","Quaternion order comparison reuses native synthetic 2D annotations and the established remaining projection assumptions.","No real-world camera metadata or independent calibration target was available."],
      "safety_scope":{"split_accessed":"validation only","training_performed":False,"model_loaded_or_created":False,"optimizer_created":False,"checkpoint_written":False,"test_split_accessed":False,"shared_projection_modified":False,"camera_values_modified":False}}
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(result,indent=2)+"\n"); print(json.dumps(result,indent=2))
    if failures: raise SystemExit(1)
if __name__=="__main__": main()
