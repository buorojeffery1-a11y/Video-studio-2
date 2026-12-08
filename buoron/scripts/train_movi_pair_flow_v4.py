#!/usr/bin/env python3
"""Train PairFlow v4 using local feature matching and endpoint-error loss."""
from __future__ import annotations
import argparse,sys
from pathlib import Path
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src")); sys.path.insert(0,str(ROOT/"scripts"))
from buoron_core.pair_flow_v4 import BuorinPairFlowV4
from train_movi_pair_flow_v3 import MoviPairs,augment

def smoothness(flow):
    return ((flow[:,:,:,1:]-flow[:,:,:,:-1]).abs().mean()
            +(flow[:,:,1:,:]-flow[:,:,:-1,:]).abs().mean())

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-dir",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--size",type=int,default=64)
    p.add_argument("--steps",type=int,default=3000)
    p.add_argument("--batch-size",type=int,default=4)
    p.add_argument("--lr",type=float,default=0.0001)
    p.add_argument("--max-flow",type=float,default=.45)
    a=p.parse_args()
    torch.manual_seed(404); torch.set_num_threads(2)
    ds=MoviPairs(a.data_dir,a.size,a.max_flow)
    loader=DataLoader(ds,batch_size=a.batch_size,shuffle=True,num_workers=0)
    model=BuorinPairFlowV4(max_displacement=a.max_flow).train()
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4)
    step=0; running=0.
    while step<a.steps:
        for src,dst,gt,valid in loader:
            src,dst,gt,valid=[x for x in (src,dst,gt,valid)]
            src,dst,gt,valid=augment(src,dst,gt,valid)
            pred=model(src,dst)
            error=torch.sqrt(((pred-gt)**2).sum(1,keepdim=True)+1e-6)
            epe=(error*valid).sum()/valid.sum().clamp_min(1.)
            loss=epe+.002*smoothness(pred)
            if not torch.isfinite(loss): raise FloatingPointError("non-finite v4 loss")
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step(); step+=1; running+=float(epe.detach())
            if step==1 or step%100==0:
                print(f"step={step}/{a.steps} endpoint_error={running/min(step,100):.6f}",flush=True)
                running=0.
            if step>=a.steps: break
    a.output.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"model":model.cpu().state_dict(),"size":a.size,
      "architecture":"BuorinPairFlowV4-LocalCorrelation",
      "max_displacement":a.max_flow,
      "training":"local feature cost-volume matching + endpoint-error supervision + flip augmentation"},a.output)
    print(f"SAVED_PAIR_FLOW_V4_CHECKPOINT {a.output}",flush=True)
if __name__=="__main__": main()
