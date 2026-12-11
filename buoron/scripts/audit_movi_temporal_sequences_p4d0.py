#!/usr/bin/env python3
"""P4-D0 read-only audit of temporal alignment in held-out MOVi-A clips."""
import argparse, json
from pathlib import Path
import numpy as np
import tensorflow_datasets as tfds

def py(v):
    if hasattr(v, "numpy"): v = v.numpy()
    if isinstance(v, np.ndarray): return v.tolist()
    if isinstance(v, (bytes, np.bytes_)): return v.decode("utf-8", "replace")
    if isinstance(v, dict): return {str(k): py(x) for k,x in v.items()}
    if isinstance(v, (list,tuple)): return [py(x) for x in v]
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, (np.floating,)): return float(v)
    return v

def arr(v):
    if hasattr(v, "numpy"): v=v.numpy()
    return np.asarray(v)

def audit_clip(sample, index):
    errors=[]; warnings=[]
    video=arr(sample["video"])
    if video.ndim != 4 or video.shape[-1] != 3: errors.append(f"bad video shape {video.shape}")
    frames=video.shape[0] if video.ndim==4 else 0
    seg=arr(sample["segmentations"]) if "segmentations" in sample else None
    dep=arr(sample["depth"]) if "depth" in sample else None
    if seg is None: errors.append("missing segmentations")
    elif seg.ndim not in (3,4) or seg.shape[0] != frames: errors.append(f"segmentation/video frame mismatch {seg.shape} vs {video.shape}")
    if dep is None: errors.append("missing depth")
    elif dep.shape[0] != frames: errors.append(f"depth/video frame mismatch {dep.shape} vs {video.shape}")
    inst=sample.get("instances", {})
    fields=("color","color_label","material_label","shape_label","size_label","visibility")
    missing=[k for k in fields if k not in inst]
    if missing: errors.append("missing instance fields: "+",".join(missing))
    nobj=None
    if "visibility" in inst:
        vis=arr(inst["visibility"])
        # MOVi-A visibility is [objects, frames].
        if vis.ndim != 2 or vis.shape[1] != frames:
            errors.append(f"visibility frame mismatch {vis.shape}; expected [objects, {frames}]")
        nobj=vis.shape[0] if vis.ndim == 2 else 0
    if nobj is not None:
        for k in fields:
            if k in inst and k!="visibility":
                a=arr(inst[k])
                if a.shape[0] != nobj: errors.append(f"{k} object count {a.shape[0]} != {nobj}")
    ids_per_frame=[]; mapping_ok=True
    if seg is not None and seg.shape[0]==frames:
        for f in range(frames):
            a=seg[f]
            if a.ndim==3 and a.shape[-1]==1: a=a[...,0]
            ids=set(int(x) for x in np.unique(a))
            ids_per_frame.append(sorted(ids))
            unexpected=[x for x in ids if x<0 or (nobj is not None and x>nobj)]
            if unexpected: mapping_ok=False; errors.append(f"frame {f}: unexpected segmentation IDs {unexpected[:8]}")
    depth_finite=float(np.isfinite(dep).mean()) if dep is not None and dep.size else 0.0
    if dep is not None and depth_finite < 1.0: warnings.append(f"depth finite fraction {depth_finite:.6f}")
    stable_ids=True
    if ids_per_frame:
        # IDs may disappear when objects are fully occluded; they must not be reassigned.
        union=set().union(*(set(x) for x in ids_per_frame))
        stable_ids=(nobj is None or union.issubset(set(range(nobj+1))))
    return {"clip_index":index,"frames":frames,"video_shape":list(video.shape),
      "segmentation_shape":list(seg.shape) if seg is not None else None,
      "depth_shape":list(dep.shape) if dep is not None else None,"object_count":nobj,
      "instance_fields_present":[k for k in fields if k in inst],"missing_instance_fields":missing,
      "segmentation_ids_by_frame":ids_per_frame,"instance_id_mapping_valid":mapping_ok and stable_ids,
      "depth_finite_fraction":depth_finite,"errors":errors,"warnings":warnings,"passed":not errors}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--clips",type=int,default=4)
    p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args()
    if not 1 <= a.clips <= 8: p.error("--clips must be between 1 and 8")
    a.output_dir.mkdir(parents=True,exist_ok=True)
    ds=tfds.load("movi_a/128x128",split=f"validation[:{a.clips}]",data_dir="gs://kubric-public/tfds",shuffle_files=False)
    rows=[audit_clip(s,i) for i,s in enumerate(tfds.as_numpy(ds))]
    summary={"phase":"P4-D0","status":"PASS" if len(rows)==a.clips and all(r["passed"] for r in rows) else "FAIL",
      "training_performed":False,"model_created":False,"clips_requested":a.clips,"clips_audited":len(rows),
      "clips_passed":sum(r["passed"] for r in rows),"clips_failed":sum(not r["passed"] for r in rows),
      "all_clips_have_24_frames":all(r["frames"]==24 for r in rows),
      "all_instance_id_mappings_valid":all(r["instance_id_mapping_valid"] for r in rows),
      "limitations":["Small four-clip audit only.","MOVi-A is synthetic.","This audit checks annotation alignment, not generated-video temporal consistency."]}
    (a.output_dir/"p4d0_results.json").write_text(json.dumps({"summary":summary,"clips":rows},indent=2))
    (a.output_dir/"P4D0_REPORT.md").write_text("# P4-D0 Temporal Data Audit\n\n"+json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
    if summary["status"]!="PASS": raise SystemExit(2)
if __name__=="__main__": main()
