#!/usr/bin/env python3
"""Evaluate PairFlow v4 against the zero-flow baseline on MOVi-A."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from buoron_core.pair_flow_v4 import BuorinPairFlowV4

def image_tensor(path,size):
    im=Image.open(path).convert("RGB").resize((size,size),Image.Resampling.BILINEAR)
    return torch.from_numpy(np.asarray(im,dtype=np.float32).copy()).permute(2,0,1)/255.0

def evaluate(root, checkpoint, size, device):
    ck=torch.load(checkpoint,map_location="cpu",weights_only=True)
    model=BuorinPairFlowV4(max_displacement=float(ck.get("max_displacement",0.45))).to(device).eval()
    model.load_state_dict(ck["model"])
    epe_values=[]; zero_values=[]; photometric=[]; pairs=0; pixels=0
    with torch.inference_mode():
        for clip in sorted(p for p in root.iterdir() if p.is_dir()):
            ann=clip/f"{clip.name}_annotations.npz"
            if not ann.exists(): continue
            frames=sorted(p for p in clip.iterdir() if p.suffix.lower() in {".jpg",".jpeg",".png",".webp"})
            with np.load(ann) as z: flows=np.asarray(z["backward_flow"],dtype=np.float32)
            for i in range(1,min(len(frames),len(flows))):
                gt=np.stack((flows[i,...,1]*2/(size-1),flows[i,...,0]*2/(size-1)),axis=0)
                valid=np.isfinite(gt).all(axis=0)&(np.max(np.abs(gt),axis=0)<=model.max_displacement)
                if not valid.any(): continue
                src=image_tensor(frames[i-1],size).unsqueeze(0).to(device)
                dst=image_tensor(frames[i],size).unsqueeze(0).to(device)
                pred=model(src,dst)[0].cpu().numpy()
                diff=np.sqrt(np.square(pred-gt).sum(axis=0))
                zero=np.sqrt(np.square(gt).sum(axis=0))
                epe_values.extend(diff[valid].tolist()); zero_values.extend(zero[valid].tolist())
                photometric.append(float(np.abs(src.cpu().numpy()[0]-dst.cpu().numpy()[0]).mean()))
                pairs+=1; pixels+=int(valid.sum())
    if not epe_values: raise ValueError(f"No valid annotated pairs in {root}")
    me=float(np.mean(epe_values)); ze=float(np.mean(zero_values))
    return {"split":root.name,"checkpoint":checkpoint.name,"model_input":"source_and_target_frames",
      "adjacent_pairs":pairs,"valid_pixels":pixels,"flow_epe_normalized":me,
      "zero_flow_baseline_epe_normalized":ze,
      "flow_epe_improvement_percent":(ze-me)/max(ze,1e-12)*100,
      "mean_adjacent_frame_mae":float(np.mean(photometric)),
      "interpretation":"Two-frame backward-flow estimation against MOVi-A labels; target frame is an input. Not one-image future video generation."}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-dir",type=Path,required=True); p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True); p.add_argument("--size",type=int,default=64)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    a=p.parse_args(); d=torch.device("cuda" if a.device=="cuda" and torch.cuda.is_available() else "cpu")
    result=evaluate(a.data_dir,a.checkpoint,a.size,d); a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+"\n"); print(json.dumps(result,indent=2))
if __name__=="__main__": main()
