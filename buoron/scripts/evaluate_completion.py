#!/usr/bin/env python3
"""Evaluate the experimental RGB-completion model against copy-source baseline."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from buoron_core import BuorinTinyMotionCompletion

def load(path,size):
    im=Image.open(path).convert("RGB").resize((size,size),Image.Resampling.BILINEAR)
    return torch.from_numpy(np.asarray(im,dtype=np.float32).copy()/255.).permute(2,0,1)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-dir",type=Path,required=True); p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True); p.add_argument("--size",type=int,default=64)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    a=p.parse_args(); device=torch.device("cuda" if a.device=="cuda" and torch.cuda.is_available() else "cpu")
    ck=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
    if ck.get("architecture")!="BuorinTinyMotionCompletion-v0.1": raise ValueError("Wrong checkpoint architecture")
    model=BuorinTinyMotionCompletion().to(device).eval(); model.load_state_dict(ck["model"])
    clips=sorted(x for x in a.data_dir.iterdir() if x.is_dir())
    model_errors=[]; baseline_errors=[]
    with torch.inference_mode():
        for clip in clips:
            frames=sorted(x for x in clip.iterdir() if x.suffix.lower() in {".jpg",".jpeg",".png",".webp"})
            if len(frames)<2: continue
            src=load(frames[0],a.size).unsqueeze(0).to(device)
            for j,path in enumerate(frames[1:],1):
                tgt=load(path,a.size).unsqueeze(0).to(device)
                t=torch.tensor([j/(len(frames)-1)],device=device)
                pred,_,_=model(src,t)
                model_errors.append((pred-tgt).abs().mean().item())
                baseline_errors.append((src-tgt).abs().mean().item())
    if not model_errors: raise ValueError("No frame pairs found")
    mae=float(np.mean(model_errors)); base=float(np.mean(baseline_errors))
    result={"split":a.data_dir.name,"clips":len(clips),"frame_pairs":len(model_errors),"image_size":a.size,
      "model_mae":mae,"copy_source_baseline_mae":base,
      "mae_improvement_percent_vs_copy_source":(base-mae)/max(base,1e-12)*100,
      "interpretation":"Synthetic benchmark only. Positive improvement is pixel reconstruction against copy-source, not proof of realistic video generation or reliable inpainting."}
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()
