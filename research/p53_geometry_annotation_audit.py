"""Read-only inventory of MOVi-C/E camera and object annotation fields."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from typing import Any
import numpy as np
import tensorflow_datasets as tfds
DATASETS = ("movi_c/128x128", "movi_e/128x128")
DATA_DIR = "gs://kubric-public/tfds"
def _array(value: Any) -> np.ndarray:
    if hasattr(value, "numpy"): value = value.numpy()
    return np.asarray(value)
def summarize_value(value: Any, path: str = "", max_depth: int = 8) -> dict[str, Any]:
    if max_depth <= 0: return {"kind": "depth_limit"}
    if isinstance(value, dict):
        return {"kind": "mapping", "fields": {str(k): summarize_value(v, f"{path}.{k}" if path else str(k), max_depth-1) for k,v in sorted(value.items(), key=lambda item:str(item[0]))}}
    try: arr = _array(value)
    except Exception as exc: return {"kind":"unreadable", "error":f"{type(exc).__name__}: {exc}"}
    result = {"kind":"array", "shape":list(arr.shape), "dtype":str(arr.dtype)}
    if arr.size == 0: result["empty"] = True; return result
    if arr.dtype.kind in "biufc":
        finite = np.isfinite(arr); result["finite_fraction"] = float(finite.mean())
        if finite.any(): result["min"] = float(arr[finite].min()); result["max"] = float(arr[finite].max())
    if arr.size <= 24:
        flat=arr.reshape(-1)
        if arr.dtype.kind in "biufc": result["values_preview"]=[x.item() for x in flat]
        elif arr.dtype.kind in "SU": result["values_preview"]=[str(x) for x in flat]
    return result
def audit_one(name: str) -> dict[str, Any]:
    builder=tfds.builder(name,data_dir=DATA_DIR)
    if "validation" not in builder.info.splits: raise ValueError(f"{name} has no validation split")
    ds=tfds.load(name,split="validation",data_dir=DATA_DIR,download=False,shuffle_files=False)
    it=iter(tfds.as_numpy(ds.take(1)))
    try: sample=next(it)
    except StopIteration as exc: raise RuntimeError(f"{name}: empty validation split") from exc
    if not isinstance(sample,dict): raise TypeError(f"{name}: sample is not a mapping")
    return {"dataset":name,"split":"validation","sample_count":1,"top_level_feature_names":sorted(str(k) for k in sample),"video_shape":list(_array(sample["video"]).shape) if "video" in sample else None,"metadata_annotation_schema":summarize_value(sample.get("metadata",{}),"metadata"),"instances_annotation_schema":summarize_value(sample.get("instances",{}),"instances"),"interpretation_limits":["Schema inventory only, not a geometry-accuracy benchmark.","Field names and numeric ranges do not establish coordinate-frame conventions.","Camera/object pose comparisons require source-confirmed axis, handedness, units, and transform conventions.","Only one validation clip is inspected per dataset; no test split is read."],"training_performed":False,"model_loaded_or_created":False,"optimizer_created":False,"checkpoint_written":False,"test_split_accessed":False}
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--output",type=Path,required=True); a=p.parse_args()
    reports=[audit_one(n) for n in DATASETS]
    result={"status":"PASS" if len(reports)==2 else "FAIL","datasets":reports,"datasets_audited":len(reports),"split":"validation","training_performed":False,"model_loaded_or_created":False,"optimizer_created":False,"checkpoint_written":False,"test_split_accessed":False}
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(result,indent=2),encoding="utf-8"); print(json.dumps(result,indent=2))
    if result["status"]!="PASS": raise SystemExit(1)
if __name__=="__main__": main()
