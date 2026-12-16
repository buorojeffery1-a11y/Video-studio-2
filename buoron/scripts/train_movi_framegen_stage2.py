#!/usr/bin/env python3
"""BUORIN FrameGen multi-frame experiments: autoregressive future RGB prediction."""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image

class Sequences(Dataset):
    def __init__(self, root, size, history, horizon):
        self.items=[]; self.size=size; self.history=history; self.horizon=horizon
        for clip in sorted(p for p in Path(root).iterdir() if p.is_dir()):
            frames=sorted(p for p in clip.iterdir() if p.suffix.lower() in {".jpg",".jpeg",".png",".webp"})
            n=history+horizon
            self.items.extend(tuple(frames[i:i+n]) for i in range(max(0,len(frames)-n+1)))
        if not self.items: raise ValueError(f"No sequences of {history+horizon} frames in {root}")
        print(f"Loaded {len(self.items)} sequences (history={history}, horizon={horizon}) from {root}",flush=True)
    def load(self,p):
        im=Image.open(p).convert("RGB").resize((self.size,self.size),Image.Resampling.BILINEAR)
        return torch.from_numpy(np.asarray(im,dtype=np.float32).copy()).permute(2,0,1)/255.
    def __len__(self): return len(self.items)
    def __getitem__(self,i):
        frames=[self.load(p) for p in self.items[i]]
        return torch.stack(frames[:self.history]),torch.stack(frames[self.history:])

def augment(x,y):
    if torch.rand(())<.5: x,y=x.flip(-1),y.flip(-1)
    if torch.rand(())<.5: x,y=x.flip(-2),y.flip(-2)
    return x,y

class Block(nn.Module):
    def __init__(self,ci,co):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(ci,co,3,padding=1,bias=False),nn.GroupNorm(4,co),nn.SiLU(),
                               nn.Conv2d(co,co,3,padding=1,bias=False),nn.GroupNorm(4,co),nn.SiLU())
    def forward(self,x): return self.net(x)

class FutureFrameNet(nn.Module):
    ARCHITECTURES = ("baseline", "residual", "motion", "combined")
    def __init__(self, history, architecture="baseline"):
        super().__init__()
        if architecture not in self.ARCHITECTURES: raise ValueError(f"Unknown architecture: {architecture}")
        self.architecture = architecture
        use_motion = architecture in ("motion", "combined")
        self.motion = Block(3, 8) if use_motion else None
        ci = history * 3 + (8 if use_motion else 0)
        self.e1=Block(ci,24); self.d1=nn.Conv2d(24,40,4,2,1); self.e2=Block(40,40)
        self.d2=nn.Conv2d(40,64,4,2,1); self.mid=Block(64,64)
        self.u2=Block(104,40); self.u1=Block(64,24); self.head=nn.Conv2d(24,3,3,padding=1)
    def forward(self,history):
        x=torch.cat(list(history.unbind(1)),1)
        if self.motion is not None:
            x=torch.cat((x,self.motion(history[:,-1]-history[:,-2])),1)
        s1=self.e1(x); s2=self.e2(self.d1(s1)); z=self.mid(self.d2(s2))
        z=F.interpolate(z,size=s2.shape[-2:],mode="bilinear",align_corners=False)
        z=self.u2(torch.cat((z,s2),1))
        z=F.interpolate(z,size=s1.shape[-2:],mode="bilinear",align_corners=False)
        raw=self.head(self.u1(torch.cat((z,s1),1)))
        if self.architecture in ("residual","combined"): return (history[:,-1]+0.25*torch.tanh(raw)).clamp(0,1)
        return torch.sigmoid(raw)

def grad_loss(p,y):
    dx=(p[:,:,:,1:]-p[:,:,:,:-1])-(y[:,:,:,1:]-y[:,:,:,:-1])
    dy=(p[:,:,1:,:]-p[:,:,:-1,:])-(y[:,:,1:,:]-y[:,:,:-1,:])
    return dx.abs().mean()+dy.abs().mean()

def rollout(model,history,horizon):
    window=history
    preds=[]
    for _ in range(horizon):
        pred=model(window)
        preds.append(pred)
        window=torch.cat((window[:,1:],pred.unsqueeze(1)),1)
    return torch.stack(preds,1)

def evaluate(model,root,size,history,horizon,device):
    ds=Sequences(root,size,history,horizon); loader=DataLoader(ds,batch_size=4,shuffle=False,num_workers=0)
    per_pred=[[] for _ in range(horizon)]; per_base=[[] for _ in range(horizon)]; per_sq=[[] for _ in range(horizon)]; per_temporal=[[] for _ in range(horizon)]
    model.eval()
    with torch.inference_mode():
        for x,y in loader:
            x,y=x.to(device),y.to(device); preds=rollout(model,x,horizon).clamp(0,1)
            for h in range(horizon):
                pp=x[:,-1] if h==0 else preds[:,h-1]
                pt=x[:,-1] if h==0 else y[:,h-1]
                per_pred[h].extend((preds[:,h]-y[:,h]).abs().mean(1).flatten().cpu().tolist())
                per_base[h].extend((x[:,-1]-y[:,h]).abs().mean(1).flatten().cpu().tolist())
                per_sq[h].extend(((preds[:,h]-y[:,h])**2).mean(1).flatten().cpu().tolist())
                per_temporal[h].extend(((preds[:,h]-pp)-(y[:,h]-pt)).abs().mean(1).flatten().cpu().tolist())
    pmae=[float(np.mean(v)) for v in per_pred]; bmae=[float(np.mean(v)) for v in per_base]
    mse=float(np.mean([np.mean(v) for v in per_sq]))
    mae=float(np.mean(pmae)); base=float(np.mean(bmae))
    return {"split":Path(root).name,"architecture":model.architecture,
      "history_frames":history,"future_frames":horizon,"sequences":len(ds),
      "parameter_count":sum(p.numel() for p in model.parameters()),
      "temporal_difference_mae":float(np.mean([np.mean(v) for v in per_temporal])),
      "predicted_frame_mae":mae,"repeat_last_observed_frame_baseline_mae":base,
      "improvement_over_repeat_baseline_percent":(base-mae)/max(base,1e-12)*100,
      "predicted_frame_psnr_db":10*float(np.log10(1/max(mse,1e-12))),
      "per_horizon":{"predicted_mae":pmae,"repeat_baseline_mae":bmae},
      "interpretation":"Autoregressive future RGB-frame prediction; not text-to-video generation."}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=["train","evaluate"],required=True)
    p.add_argument("--data-dir",type=Path,required=True); p.add_argument("--output",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path); p.add_argument("--size",type=int,default=96)
    p.add_argument("--history-frames",type=int,choices=[2,4],required=True)
    p.add_argument("--architecture",choices=FutureFrameNet.ARCHITECTURES,default="baseline")
    p.add_argument("--future-frames",type=int,default=3); p.add_argument("--steps",type=int,default=6000)
    p.add_argument("--batch-size",type=int,default=4); p.add_argument("--lr",type=float,default=.0001)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu"); p.add_argument("--seed",type=int,default=20261216)
    a=p.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(a.seed)
    device=torch.device("cuda" if a.device=="cuda" and torch.cuda.is_available() else "cpu")
    if a.mode=="train":
        ds=Sequences(a.data_dir,a.size,a.history_frames,a.future_frames)
        loader=DataLoader(ds,batch_size=a.batch_size,shuffle=True,num_workers=0)
        model=FutureFrameNet(a.history_frames,a.architecture).to(device).train()
        opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-5); step=0
        while step<a.steps:
            for x,y in loader:
                x,y=x.to(device),y.to(device); x,y=augment(x,y)
                preds=rollout(model,x,a.future_frames)
                losses=[F.l1_loss(preds[:,h],y[:,h])+.1*grad_loss(preds[:,h],y[:,h]) for h in range(a.future_frames)]
                loss=torch.stack(losses).mean()
                opt.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); step+=1
                if step==1 or step%100==0: print(f"step={step}/{a.steps} loss={float(loss.detach()):.6f}",flush=True)
                if step>=a.steps: break
        a.output.parent.mkdir(parents=True,exist_ok=True)
        torch.save({"model":model.cpu().state_dict(),"architecture":a.architecture,
          "history_frames":a.history_frames,"future_frames":a.future_frames,"size":a.size,"steps":a.steps,"seed":a.seed},a.output)
        print(f"SAVED_FRAMEGEN_MULTI {a.output}",flush=True)
    else:
        if not a.checkpoint: p.error("--checkpoint required for evaluate")
        ck=torch.load(a.checkpoint,map_location="cpu",weights_only=False)
        architecture=ck.get("architecture","baseline")
        model=FutureFrameNet(int(ck["history_frames"]),architecture).to(device); model.load_state_dict(ck["model"])
        result=evaluate(model,a.data_dir,int(ck["size"]),int(ck["history_frames"]),int(ck["future_frames"]),device)
        a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
        print(json.dumps(result,indent=2),flush=True)
if __name__=="__main__": main()
