#!/usr/bin/env python3
"""Read-only raw MOVi-A annotation audit for Phase 4 P4-A."""
import argparse, json
from pathlib import Path
import numpy as np
import tensorflow_datasets as tfds
from PIL import Image, ImageDraw

def py(v):
    if hasattr(v,"numpy"): v=v.numpy()
    if isinstance(v,np.ndarray): return v.tolist()
    if isinstance(v,np.generic): return v.item()
    if isinstance(v,bytes): return v.decode("utf-8","replace")
    return v

def map3(v,name):
    a=np.asarray(v)
    if a.ndim==4 and a.shape[-1]==1: a=a[...,0]
    if a.ndim!=3: raise ValueError(f"{name} shape invalid: {a.shape}")
    return a

def mask_rgb(m):
    out=np.zeros((*m.shape,3),dtype=np.uint8)
    for k in np.unique(m):
        if k: out[m==k]=((int(k)*67)%220+25,(int(k)*131)%220+25,(int(k)*197)%220+25)
    return out

def preview(rgb,mask,depth,path):
    h,w=rgb.shape[:2]; canvas=Image.new("RGB",(w*3,h+24),"white"); d=ImageDraw.Draw(canvas)
    panels=[Image.fromarray(rgb).convert("RGB"),Image.fromarray(mask_rgb(mask)),Image.fromarray(depth).convert("L").convert("RGB")]
    for i,(label,p) in enumerate(zip(["RGB","Segmentation IDs","Decoded depth"],panels)):
        canvas.paste(p,(i*w,24)); d.text((i*w+4,5),label,fill="black")
    canvas.save(path)

def audit(s,split,idx,size,out):
    err=[]; warn=[]; video=np.asarray(s["video"])
    if video.ndim!=4 or video.shape[-1]!=3: err.append("RGB shape invalid")
    if not np.isfinite(video).all(): err.append("RGB non-finite")
    t,h,w=video.shape[:3]; mask0=np.zeros((size,size),dtype=np.int64)
    seg={}; raw=None
    if "segmentations" not in s:
        seg={"present":False,"errors":["missing"]}; err.append("segmentation missing")
    else:
        raw=map3(s["segmentations"],"segmentation"); se=[]
        if raw.shape!=(t,h,w): se.append(f"shape mismatch {raw.shape}")
        if not np.issubdtype(raw.dtype,np.integer): se.append(f"noninteger dtype {raw.dtype}")
        if not np.isfinite(raw).all(): se.append("nonfinite values")
        ids=np.unique(raw); preserved=True; uc=[]
        for j in range(min(t,raw.shape[0])):
            rs=np.asarray(Image.fromarray(raw[j].astype(np.int32),mode="I").resize((size,size),Image.Resampling.NEAREST),dtype=np.int64)
            if not set(np.unique(rs)).issubset(set(np.unique(raw[j]))): preserved=False
            uc.append(np.unique(rs).size)
            if j==0: mask0=rs
        if ids.size and ids.min()<0: se.append("negative IDs")
        if ids.size and ids.max()>255: warn.append("segmentation IDs exceed uint8; current exporter cast truncates")
        if not preserved: se.append("nearest resize changed IDs")
        seg={"present":True,"dtype":str(raw.dtype),"shape":list(raw.shape),"unique_ids":int(ids.size),
             "min_id":int(ids.min()) if ids.size else None,"max_id":int(ids.max()) if ids.size else None,
             "background_zero":bool(np.any(raw==0)),"nearest_resize_preserves_ids":preserved,
             "mean_unique_ids_after_resize":float(np.mean(uc)) if uc else 0,"errors":se}
        err += ["segmentation: "+x for x in se]
    dep={}; depth0=np.zeros((size,size),dtype=np.uint8)
    if "depth" not in s:
        dep={"present":False,"errors":[]}; warn.append("depth absent; consider segmentation-only conditioning")
    else:
        meta=s.get("metadata",{}); dr=np.asarray(py(meta.get("depth_range",[])),dtype=np.float64).reshape(-1)
        enc=np.asarray(s["depth"]); de=[]
        if dr.size<2 or not np.isfinite(dr[:2]).all() or dr[1]<=dr[0]:
            de.append("invalid metadata depth_range"); decoded=np.full(enc.shape,np.nan,dtype=np.float32)
        else: decoded=enc.astype(np.float32)/65535.0*(dr[1]-dr[0])+dr[0]
        dm=map3(decoded,"depth")
        if dm.shape!=(t,h,w): de.append(f"shape mismatch {dm.shape}")
        finite=np.isfinite(dm); fraction=float(finite.mean()) if finite.size else 0
        if fraction<1: de.append(f"finite fraction {fraction:.6f}")
        vals=dm[finite]
        if vals.size and dr.size>=2 and (vals.min()<dr[0]-1e-3 or vals.max()>dr[1]+1e-3): de.append("outside metadata range")
        if vals.size:
            lo,hi=np.percentile(vals,[1,99]); first=dm[0]; ok=np.isfinite(first); n=np.zeros(first.shape,dtype=np.uint8)
            if hi>lo: n[ok]=np.clip((first[ok]-lo)/(hi-lo)*255,0,255).astype(np.uint8)
            depth0=np.asarray(Image.fromarray(n).resize((size,size),Image.Resampling.BILINEAR))
        dep={"present":True,"encoded_dtype":str(enc.dtype),"shape":list(dm.shape),
             "range":dr[:2].tolist() if dr.size>=2 else None,"finite_fraction":fraction,
             "decoded_min":float(vals.min()) if vals.size else None,"decoded_max":float(vals.max()) if vals.size else None,"errors":de}
        err += ["depth: "+x for x in de]
    inst=s.get("instances",{}); vis=inst.get("visibility") if isinstance(inst,dict) else None
    nobj=int(np.asarray(py(vis)).shape[0]) if vis is not None and np.asarray(py(vis)).ndim else (1 if vis is not None else None)
    nz=max(0,int(seg.get("unique_ids",0))-int(seg.get("background_zero",False)))
    fields=["color","color_label","material_label","shape_label","size_label"]
    app={"present":isinstance(inst,dict),"missing_fields":[],"field_shapes":{},"field_lengths_match":False,"color_values_valid":False}
    if isinstance(inst,dict):
        for key in fields:
            if key not in inst: app["missing_fields"].append(key)
            else:
                arr=np.asarray(py(inst[key])); app["field_shapes"][key]=list(arr.shape)
        lengths=[int(np.asarray(py(inst[k])).shape[0]) for k in fields if k in inst and np.asarray(py(inst[k])).ndim>0]
        app["field_lengths_match"]=(len(lengths)==len(fields) and nobj is not None and all(x==nobj for x in lengths))
        if "color" in inst:
            c=np.asarray(py(inst["color"]),dtype=np.float32)
            app["color_values_valid"]=(nobj is not None and c.shape==(nobj,3) and np.isfinite(c).all() and c.min()>=-1e-4 and c.max()<=1.0001)
    raw_ids=set(int(x) for x in np.unique(raw)) if raw is not None else set()
    expected_ids=set(range(1,(nobj or 0)+1))
    app["observed_nonzero_ids"]=sorted(x for x in raw_ids if x!=0)
    app["expected_nonzero_ids"]=sorted(expected_ids)
    app["exact_segmentation_mapping"]=bool(nobj is not None and raw is not None and raw_ids==(expected_ids|{0}))
    if app["missing_fields"] or not app["field_lengths_match"] or not app["color_values_valid"]:
        err.append("appearance metadata missing, malformed, or length-mismatched")
    if not app["exact_segmentation_mapping"]:
        err.append("segmentation IDs do not exactly match instance-order-plus-one mapping")
    rec={"split":split,"source_index":idx,"frames":t,"rgb_shape":list(video.shape),"segmentation":seg,"depth":dep,
         "metadata_visibility_object_count":nobj,"segmentation_nonzero_id_count":nz,
         "object_count_cardinality_match":nobj==nz if nobj is not None else None,
         "appearance_metadata":app,
         "errors":err,"warnings":warn,"passed":not err}
    rgb=np.asarray(Image.fromarray(video[0].astype(np.uint8)).resize((size,size),Image.Resampling.BILINEAR))
    preview(rgb,mask0,depth0,out)
    return rec

def main():
    p=argparse.ArgumentParser(); p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--size",type=int,default=96); p.add_argument("--train-clips",type=int,default=256)
    p.add_argument("--validation-clips",type=int,default=32); p.add_argument("--test-clips",type=int,default=32); a=p.parse_args()
    a.output_dir.mkdir(parents=True,exist_ok=True); pv=a.output_dir/"previews"; pv.mkdir(exist_ok=True)
    n=a.train_clips+a.validation_clips
    print("Loading bounded MOVi-A data; no model is created.",flush=True)
    tr=tfds.load("movi_a/128x128",split=f"train[:{n}]",data_dir="gs://kubric-public/tfds",shuffle_files=False)
    te=tfds.load("movi_a/128x128",split=f"validation[:{a.test_clips}]",data_dir="gs://kubric-public/tfds",shuffle_files=False)
    rows=[]; train_ids=[]; val_ids=[]; test_ids=[]
    for i,s in enumerate(tfds.as_numpy(tr)):
        if i>=n: break
        split="train" if i<a.train_clips else "validation"; (train_ids if split=="train" else val_ids).append(i)
        local=i if split=="train" else i-a.train_clips
        rows.append(audit(s,split,i,a.size,pv/f"{split}_{local:04d}.png")); print(f"AUDITED {split} {i}",flush=True)
    for i,s in enumerate(tfds.as_numpy(te)):
        if i>=a.test_clips: break
        test_ids.append(i); rows.append(audit(s,"test",i,a.size,pv/f"test_{i:04d}.png")); print(f"AUDITED test {i}",flush=True)
    expected={"train":a.train_clips,"validation":a.validation_clips,"test":a.test_clips}
    observed={k:sum(r["split"]==k for r in rows) for k in expected}
    split_ok=set(train_ids).isdisjoint(val_ids) and len(set(test_ids))==len(test_ids)
    critical=[]
    if observed!=expected: critical.append(f"counts expected {expected}, observed {observed}")
    if not split_ok: critical.append("clip-level split integrity failed")
    failed=sum(not r["passed"] for r in rows)
    if failed: critical.append(f"{failed} clips failed annotation checks")
    summary={"status":"PASS" if not critical else "FAIL","audit":"P4-A raw MOVi-A annotation audit",
      "training_performed":False,"model_or_optimizer_created":False,"dataset":"Kubric MOVi-A",
      "expected_clip_counts":expected,"observed_clip_counts":observed,"clip_level_split_integrity_passed":split_ok,
      "clips_audited":len(rows),"clips_passed":len(rows)-failed,"clips_failed":failed,
      "segmentation_present":sum(r["segmentation"]["present"] for r in rows),
      "depth_present":sum(r["depth"]["present"] for r in rows),
      "segmentation_ids_exceed_uint8":sum("exceed uint8" in " ".join(r["warnings"]) for r in rows),
      "segmentation_error_clips":sum(bool(r["segmentation"].get("errors")) for r in rows),
      "depth_error_clips":sum(bool(r["depth"].get("errors")) for r in rows),
      "object_metadata_checked":sum(r["object_count_cardinality_match"] is not None for r in rows),
      "object_metadata_cardinality_matches":sum(r["object_count_cardinality_match"] is True for r in rows),
       "appearance_metadata_complete_clips":sum(not r["appearance_metadata"]["missing_fields"] and r["appearance_metadata"]["field_lengths_match"] and r["appearance_metadata"]["color_values_valid"] for r in rows),
       "exact_segmentation_mapping_clips":sum(r["appearance_metadata"]["exact_segmentation_mapping"] for r in rows),
       "critical_failures":critical,"limitations":["MOVi-A is synthetic.","No training was performed."]}
    (a.output_dir/"p4a_audit.json").write_text(json.dumps(summary,indent=2,default=py)+"\n")
    (a.output_dir/"p4a_clip_details.json").write_text(json.dumps(rows,indent=2,default=py)+"\n")
    (a.output_dir/"p4a_appearance_details.json").write_text(json.dumps([{"split":r["split"],"source_index":r["source_index"],"appearance_metadata":r["appearance_metadata"]} for r in rows],indent=2,default=py)+"\n")
    report=["# Phase 4 P4-A — MOVi-A Annotation Audit","",f"Status: {summary['status']}","Training performed: No",
      f"Clips audited: {len(rows)}; passed: {len(rows)-failed}; failed: {failed}","","## Split integrity",
      f"Expected counts: {expected}",f"Observed counts: {observed}",f"Split integrity passed: {split_ok}","","## Annotation checks",
      f"Segmentation present: {summary['segmentation_present']}",f"Depth present: {summary['depth_present']}",
      f"Segmentation IDs above uint8: {summary['segmentation_ids_exceed_uint8']}",
      f"Segmentation-error clips: {summary['segmentation_error_clips']}",f"Depth-error clips: {summary['depth_error_clips']}",
      f"Object cardinality checked: {summary['object_metadata_checked']}",
      f"Object cardinality matches: {summary['object_metadata_cardinality_matches']}",
      f"Appearance metadata complete clips: {summary['appearance_metadata_complete_clips']}",
      f"Exact segmentation mapping clips: {summary['exact_segmentation_mapping_clips']}","","## Critical failures"]
    report += ["- "+x for x in critical] if critical else ["- None."]
    report += ["","Inspect RGB / segmentation / depth triptychs in previews. Exact segmentation IDs are checked against the documented instance-order-plus-one convention.",
      "Raw segmentation is checked before the exporter's uint8 cast. Depth uses per-clip metadata depth_range.",
      "This audit does not train a model. MOVi-A is synthetic and does not establish real-world generalization.",""]
    (a.output_dir/"P4A_AUDIT_REPORT.md").write_text("\n".join(report))
    print(json.dumps(summary,indent=2,default=py),flush=True)
    if critical: raise SystemExit(2)
if __name__=="__main__": main()
