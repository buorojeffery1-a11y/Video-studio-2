#!/usr/bin/env python3
"""BUORIN PairFlow v4: local feature-correlation motion estimator."""
from __future__ import annotations
import argparse, sys, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

class PairDataset(Dataset):
    def __init__(self, root: Path, size: int, max_flow: float):
        self.items, self.size = [], size
        for clip in sorted(p for p in root.iterdir() if p.is_dir()):
            ann_path = root / f"{clip.name}_annotations.npz"
            if not ann_path.exists(): continue
            frames = sorted(p for p in clip.iterdir() if p.suffix.lower() in {".jpg",".jpeg",".png",".webp"})
            with np.load(ann_path) as ann:
                flow = np.asarray(ann["backward_flow"], dtype=np.float32)
            if flow.shape[1:3] != (size,size) or flow.shape[-1] != 2:
                raise ValueError(f"Unexpected flow shape {flow.shape} in {ann_path}")
            # MOVi stores (row,column); model uses normalized (x,y).
            norm = np.stack((flow[...,1] * 2 / max(size-1,1), flow[...,0] * 2 / max(size-1,1)), axis=1)
            for i in range(1, min(len(frames), len(norm))):
                f = norm[i]
                valid = np.isfinite(f).all(axis=0) & (np.abs(f).max(axis=0) <= max_flow)
                if valid.mean() >= .05:
                    self.items.append((frames[i-1], frames[i], f, valid.astype(np.float32)))
        if not self.items: raise ValueError(f"No valid frame pairs in {root}")
        print(f"Loaded {len(self.items)} pairs from {root}", flush=True)
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        a,b,flow,valid = self.items[i]
        def load(p):
            im=Image.open(p).convert("RGB").resize((self.size,self.size), Image.Resampling.BILINEAR)
            return torch.from_numpy(np.asarray(im,dtype=np.float32).copy()).permute(2,0,1)/255
        return load(a),load(b),torch.from_numpy(flow.copy()),torch.from_numpy(valid.copy()).unsqueeze(0)

def augment(a,b,f,m):
    if torch.rand(()) < .5:
        a,b,f,m = a.flip(-1),b.flip(-1),f.flip(-1).clone(),m.flip(-1)
        f[:<0] *= -1
    if torch.rand(()) < .5:
        a,b,f,m = a.flip(-2),b.flip(-2),f.flip(-2).clone(),m.flip(-2)
        f[:,1] *= -1
    return a,b,f,m

class Conv(nn.Module):
    def __init__(self, ci, co, stride=1):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(ci,co,3,stride,1,bias=False),nn.BatchNorm2d(co),nn.SiLU(),
                                nn.Conv2d(co,co,3,1,1,bias=False),nn.BatchNorm2d(co),nn.SiLU())
    def forward(self,x): return self.net(x)

class PairFlowV4(nn.Module):
    def __init__(self, radius=3, max_flow=.45):
        super().__init__(); self.radius=radius; self.max_flow=max_flow
        self.stem=Conv(3,12,2)
        self.enc=nn.Sequential(Conv(12,20,2),Conv(20,24))
        n=(2*radius+1)**2
        self.fuse=nn.Sequential(Conv(24*2+n,48),Conv(48,32))
        self.up32=Conv(32+12,24)
        self.up64=Conv(24+6,16)
        self.head=nn.Conv2d(16,2,3,padding=1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
    def forward(self, source, target):
        s0=self.stem(source); t0=self.stem(target)
        sf=self.enc(s0); tf=self.enc(t0)
        b,c,h,w=tf.shape; r=self.radius
        padded=F.pad(sf,(r,r,r,r))
        corr=[]
        for dy in range(-r,r+1):
            for dx in range(-r,r+1):
                shifted=padded[:,:,r+dy:r+dy+h,r+dx:r+dx+w]
                corr.append((tf*shifted).mean(1,keepdim=True))
        cv=torch.cat(corr,1)
        x=self.fuse(torch.cat((tf,sf,cv),1))
        x=F.interpolate(x,size=t0.shape[-2:],mode="bilinear",align_corners=False)
        x=self.up32(torch.cat((x,t0),1))
        x=F.interpolate(x,size=source.shape[-2:],mode="bilinear",align_corners=False)
        x=self.up64(torch.cat((x,torch.cat((source,target),1)[:,:6]),1))
        return torch.tanh(self.head(x))*self.max_flow

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-dir",type=Path,required=True); p.add_argument("--output",type=Path,required=True)
    p.add_argument("--size",type=int,default=64); p.add_argument("--steps",type=int,default=2400)
    p.add_argument("--batch-size",type=int,default=4); p.add_argument("--lr",type=float,default=0.0001)
    p.add_argument("--max-flow",type=float,default=.45); p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--seed",type=int,default=20261209)
    a=p.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(a.seed)
    device=torch.device("cuda" if a.device=="cuda" and torch.cuda.is_available() else "cpu")
    ds=PairDataset(a.data_dir,a.size,a.max_flow)
    loader=DataLoader(ds,batch_size=a.batch_size,shuffle=True,num_workers=0,drop_last=False)
    model=PairFlowV4(max_flow=a.max_flow).to(device).train()
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-5)
    step=0; running=0
    while step<a.steps:
        for src,dst,gt,mask in loader:
            src,dst,gt,mask=[x.to(device) for x in (src,dst,gt,mask)]
            src,dst,gt,mask=augment(src,dst,gt,mask)
            pred=model(src,dst)
            epe=torch.sqrt(((pred-gt)**2).sum(1,keepdim=True)+1e-6)
            loss=(epe*mask).sum()/mask.sum().clamp_min(1)
            dx=(pred[:,:,:,1:]-pred[:,:,:,:-1]).abs().mean()
            dy=(pred[:,:,1:,:]-pred[:,:,:-1,:]).abs().mean()
            loss=loss+.005*(dx+dy)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
            step+=1; running+=float(loss.detach())
            if step==1 or step%100==0:
                print(f"step={step}/{a.steps} loss={running/min(step,100):.6f}",flush=True); running=0
            if step>=a.steps: break
    a.output.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"model":model.cpu().state_dict(),"size":a.size,"architecture":"PairFlowV4-local-correlation",
                "max_flow":a.max_flow,"radius":model.radius,"training":"masked endpoint error + edge smoothness",
                "steps":a.steps,"seed":a.seed},a.output)
    print(f"SAVED_PAIRFLOW_V5_REPEAT {a.output}",flush=True)
if __name__=="__main__": main()
