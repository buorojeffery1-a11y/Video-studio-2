#!/usr/bin/env python3
"""BUORIN FrameGen v1: two-frame-conditioned next-RGB-frame prediction."""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image

class Triplets(Dataset):
    def __init__(self, root, size):
        self.items=[]; self.size=size
        for clip in sorted(p for p in Path(root).iterdir() if p.is_dir()):
            frames=sorted(p for p in clip.iterdir() if p.suffix.lower() in {".jpg",".jpeg",".png",".webp"})
            self.items.extend((frames[i],frames[i+1],frames[i+2]) for i in range(len(frames)-2))
        if not self.items: raise ValueError(f"No frame triplets in {root}")
        print(f"Loaded {len(self.items)} triplets from {root}",flush=True)
    def __len__(self): return len(self.items)
    def load(self,p):
        im=Image.open(p).convert("RGB").resize((self.size,self.size),Image.Resampling.BILINEAR)
        return torch.from_numpy(np.asarray(im,dtype=np.float32).copy()).permute(2,0,1)/255.
    def __getitem__(self,i):
        a,b,c=self.items[i]; return self.load(a),self.load(b),self.load(c)

def augment(a,b,y):
    if torch.rand(())<.5: a,b,y=[x.flip(-1) for x in (a,b,y)]
    if torch.rand(())<.5: a,b,y=[x.flip(-2) for x in (a,b,y)]
    return a,b,y

class Block(nn.Module):
    def __init__(self,ci,co):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(ci,co,3,padding=1,bias=False),nn.GroupNorm(4,co),nn.SiLU(),
                               nn.Conv2d(co,co,3,padding=1,bias=False),nn.GroupNorm(4,co),nn.SiLU())
    def forward(self,x): return self.net(x)

class FrameGenV1(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1=Block(6,24); self.d1=nn.Conv2d(24,40,4,2,1); self.e2=Block(40,40)
        self.d2=nn.Conv2d(40,64,4,2,1); self.mid=Block(64,64)
        self.u2=Block(104,40); self.u1=Block(64,24); self.head=nn.Conv2d(24,3,3,padding=1)
    def forward(self,a,b):
        x=torch.cat((a,b),1); s1=self.e1(x); s2=self.e2(self.d1(s1)); z=self.mid(self.d2(s2))
        z=F.interpolate(z,size=s2.shape[-2:],mode="bilinear",align_corners=False)
        z=self.u2(torch.cat((z,s2),1))
        z=F.interpolate(z,size=s1.shape[-2:],mode="bilinear",align_corners=False)
        z=self.u1(torch.cat((z,s1),1))
        return torch.sigmoid(self.head(z))

def grad_loss(p,y):
    return (p[:,:,:,1:]-p[:,:,:,:-1]-(y[:,:,:,1:]-y[:,:,:,:-1])).abs().mean() + (p[:,:,1:,:]-p[:,:,:-1,:]-(y[:,:,1:,:]-y[:,:,:-1,:])).abs().mean()

def evaluate(model,root,size,device):
    ds=Triplets(root,size); errs=[]; bases=[]; sq=[]
    model.eval()
    with torch.inference_mode():
        for a,b,y in DataLoader(ds,batch_size=4,shuffle=False,num_workers=0):
            a,b,y=[v.to(device) for v in (a,b,y)]; pred=model(a,b).clamp(0,1)
            errs.extend((pred-y).abs().mean(1).flatten().cpu().tolist())
            bases.extend((b-y).abs().mean(1).flatten().cpu().tolist())
            sq.extend(((pred-y)**2).mean(1).flatten().cpu().tolist())
    mae=float(np.mean(errs)); base=float(np.mean(bases)); mse=float(np.mean(sq))
    return {"split":Path(root).name,"checkpoint":"buorin_framegen_v1.pt","triplets":len(ds),
      "predicted_frame_mae":mae,"copy_current_frame_baseline_mae":base,
      "improvement_over_copy_current_percent":(base-mae)/max(base,1e-12)*100,
      "predicted_frame_psnr_db":10*float(np.log10(1/max(mse,1e-12))),
      "interpretation":"Next RGB frame prediction from two observed frames; not text-to-video generation."}

def main():
    p=argparse.ArgumentParser(); p.add_argument("--mode",choices=["train","evaluate"],required=True)
    p.add_argument("--data-dir",type=Path,required=True); p.add_argument("--output",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path); p.add_argument("--size",type=int,default=96)
    p.add_argument("--steps",type=int,default=6000); p.add_argument("--batch-size",type=int,default=4)
    p.add_argument("--lr",type=float,default=.0001); p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--seed",type=int,default=20261214); a=p.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(a.seed)
    device=torch.device("cuda" if a.device=="cuda" and torch.cuda.is_available() else "cpu")
    if a.mode=="train":
        ds=Triplets(a.data_dir,a.size); loader=DataLoader(ds,batch_size=a.batch_size,shuffle=True,num_workers=0)
        model=FrameGenV1().to(device).train(); opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-5)
        step=0
        while step<a.steps:
            for a0,b0,y in loader:
                a0,b0,y=[v.to(device) for v in (a0,b0,y)]; a0,b0,y=augment(a0,b0,y)
                pred=model(a0,b0); loss=F.l1_loss(pred,y)+.1*grad_loss(pred,y)
                opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
                step+=1
                if step==1 or step%100==0: print(f"step={step}/{a.steps} loss={float(loss.detach()):.6f}",flush=True)
                if step>=a.steps: break
        a.output.parent.mkdir(parents=True,exist_ok=True)
        torch.save({"model":model.cpu().state_dict(),"architecture":"FrameGenV1-two-frame-small-unet","size":a.size,"steps":a.steps,"seed":a.seed},a.output)
        print(f"SAVED_FRAMEGEN_V1 {a.output}",flush=True)
    else:
        if not a.checkpoint: p.error("--checkpoint required for evaluate")
        ck=torch.load(a.checkpoint,map_location="cpu",weights_only=False); model=FrameGenV1().to(device); model.load_state_dict(ck["model"])
        result=evaluate(model,a.data_dir,int(ck["size"]),device); a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8"); print(json.dumps(result,indent=2),flush=True)
if __name__=="__main__": main()
