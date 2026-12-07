#!/usr/bin/env python3
"""Train the experimental TinyMotion RGB-completion variant on frame sequences."""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from buoron_core import BuorinTinyMotionCompletion

class VideoPairDataset(Dataset):
    def __init__(self,root:Path,size:int):
        self.size=size; self.sequences=[]
        for folder in sorted(p for p in root.iterdir() if p.is_dir()):
            frames=sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg",".jpeg",".png",".webp"})
            if len(frames)>=2: self.sequences.append(frames)
        if not self.sequences: raise ValueError(f"No frame sequences in {root}")
    def __len__(self): return sum(len(s)-1 for s in self.sequences)
    def _load(self,path):
        im=Image.open(path).convert("RGB").resize((self.size,self.size),Image.Resampling.BILINEAR)
        return torch.from_numpy(np.asarray(im).copy()).permute(2,0,1).float()/255.
    def __getitem__(self,index):
        for seq in self.sequences:
            n=len(seq)-1
            if index<n:
                j=index+1
                return self._load(seq[0]),self._load(seq[j]),torch.tensor([j/(len(seq)-1)],dtype=torch.float32)
            index-=n
        raise IndexError(index)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-dir",type=Path,required=True); p.add_argument("--output",type=Path,required=True)
    p.add_argument("--steps",type=int,default=1500); p.add_argument("--batch-size",type=int,default=4)
    p.add_argument("--size",type=int,default=64); p.add_argument("--lr",type=float,default=2e-4)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    a=p.parse_args()
    if a.steps<1 or a.size<32 or a.size%8: p.error("steps must be positive; size >=32 and divisible by 8")
    device=torch.device("cuda" if a.device=="cuda" and torch.cuda.is_available() else "cpu")
    ds=VideoPairDataset(a.data_dir,a.size)
    loader=DataLoader(ds,batch_size=a.batch_size,shuffle=True,num_workers=0)
    model=BuorinTinyMotionCompletion().to(device).train()
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr)
    step=0
    while step<a.steps:
        for source,target,t in loader:
            source,target,t=source.to(device),target.to(device),t.to(device)
            pred,flow,residual=model(source,t)
            photo=(pred-target).abs().mean()
            smooth=((flow[:,:,:,1:]-flow[:,:,:,:-1]).abs().mean()
                    +(flow[:,:,1:,:]-flow[:,:,:-1,:]).abs().mean())
            residual_penalty=residual.abs().mean()
            loss=photo+0.05*smooth+0.005*residual_penalty
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            step+=1
            if step==1 or step%25==0: print(f"step={step}/{a.steps} loss={loss.item():.5f} photo={photo.item():.5f} residual={residual_penalty.item():.5f}")
            if step>=a.steps: break
    a.output.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"model":model.cpu().state_dict(),"size":a.size,"architecture":"BuorinTinyMotionCompletion-v0.1"},a.output)
    print("Saved completion checkpoint:",a.output)
if __name__=="__main__": main()
