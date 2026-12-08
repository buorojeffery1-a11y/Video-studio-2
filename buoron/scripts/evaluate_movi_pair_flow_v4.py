#!/usr/bin/env python3
"""Evaluate PairFlow v4 against zero flow on held-out MOVi-A clips."""
import argparse,json,sys
from pathlib import Path
import numpy as np, torch
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
from train_movi_pair_flow_v4 import PairFlowV4

def image_tensor(path,size):
    im=Image.open(path).convert("RGB").resize((size,size),Image.Resampling.BILINEAR)
    return torch.from_numpy(np.asarray(im,dtype=np.float32).copy()).permute(2,0,1).unsqueeze(0)/255
def main():
    p=argparse.ArgumentParser(); p.add_argument("--data-dir",type=Path,required=True); p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True); p.add_argument("--size",type=int,default=64); p.add_argument("--device",default="cpu",choices=["cpu","cuda"])
    a=p.parse_args(); dev=torch.device("cuda" if a.device=="cuda" and torch.cuda.is_available() else "cpu")
    ck=torch.load(a.checkpoint,map_location="cpu",weights_only=True); model=PairFlowV4(max_flow=float(ck["max_flow"]),radius=int(ck["radius"])).to(dev)
    model.load_state_dict(ck["model"]); model.eval(); es=[]; zs=[]; n=0; pixels=0
    with torch.inference_mode():
        for clip in sorted(x for x in a.data_dir.iterdir() if x.is_dir()):
            ap=a.data_dir/f"{clip.name}_annotations.npz"
            if not ap.exists(): continue
            frames=sorted(x for x in clip.iterdir() if x.suffix.lower() in {".jpg",".jpeg",".png",".webp"})
            with np.load(ap) as ann: flows=np.asarray(ann["backward_flow"],dtype=np.float32)
            for i in range(1,min(len(frames),len(flows))):
                raw=flows[i]
                gt=np.stack((raw[...,1]*2/max(a.size-1,1),raw[...,0]*2/max(a.size-1,1)),axis=0)
                valid=np.isfinite(gt).all(0)&(np.abs(gt).max(0)<=float(ck["max_flow"]))
                if not valid.any(): continue
                src=image_tensor(frames[i-1],a.size).to(dev); dst=image_tensor(frames[i],a.size).to(dev)
                pred=model(src,dst)[0].cpu().numpy()
                diff=np.sqrt(((pred-gt)**2).sum(0)); base=np.sqrt((gt**2).sum(0))
                es.extend(diff[valid].tolist()); zs.extend(base[valid].tolist()); n+=1; pixels+=int(valid.sum())
    if not es: raise RuntimeError(f"No valid evaluation pairs in {a.data_dir}")
    me=float(np.mean(es)); ze=float(np.mean(zs))
    out={"split":a.data_dir.name,"checkpoint":str(a.checkpoint),"adjacent_pairs":n,"valid_pixels":pixels,
         "flow_epe_normalized":me,"zero_flow_baseline_epe_normalized":ze,
         "flow_epe_improvement_percent":(ze-me)/max(ze,1e-12)*100,
         "interpretation":"Two-frame backward-flow estimation; both source and target frames are inputs. Not one-image future-frame generation."}
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(out,indent=2)+"\n"); print(json.dumps(out,indent=2))
if __name__=="__main__": main()
