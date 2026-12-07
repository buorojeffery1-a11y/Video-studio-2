#!/usr/bin/env python3
"""Train a separate BUORIN checkpoint with MOVi-A backward-flow supervision.

Uses adjacent RGB frame pairs and the backward flow attached to the target frame.
Flow channels in the exported NPZ are (delta_row, delta_column) in 64px pixels;
this script converts them to grid_sample's normalized (x=column, y=row) units.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from buoron_core.model import BuorinTinyMotion

class MoviPairs(Dataset):
    def __init__(self, root: Path, size: int, max_flow: float):
        self.items=[]; self.size=size; self.max_flow=max_flow
        for clip in sorted(p for p in root.iterdir() if p.is_dir()):
            frames=sorted(p for p in clip.iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png','.webp'})
            ann_path=root/f'{clip.name}_annotations.npz'
            if len(frames)<2 or not ann_path.exists():
                continue
            with np.load(ann_path) as ann:
                if 'backward_flow' not in ann:
                    raise ValueError(f'Missing backward_flow in {ann_path}')
                flow=np.asarray(ann['backward_flow'],dtype=np.float32)
            if flow.shape[:3] != (len(frames),size,size) or flow.shape[-1] != 2:
                raise ValueError(f'Unexpected backward_flow shape {flow.shape} in {ann_path}')
            if not np.isfinite(flow).all():
                raise ValueError(f'Non-finite decoded flow in {ann_path}; refusing to train')
            # Flow is (row, col) in pixels. grid_sample expects (x=col, y=row).
            normalized=np.stack((flow[...,1]*2.0/max(size-1,1),flow[...,0]*2.0/max(size-1,1)),axis=1)
            for target_idx in range(1,len(frames)):
                target_flow=normalized[target_idx]
                valid=np.max(np.abs(target_flow),axis=0) <= max_flow
                if valid.mean() < 0.05:
                    continue
                self.items.append((frames[target_idx-1],frames[target_idx],target_flow.astype(np.float32),valid.astype(np.float32)))
        if not self.items:
            raise ValueError(f'No valid adjacent frame pairs with annotations in {root}')
        print(f'Loaded {len(self.items)} adjacent frame pairs from {root}',flush=True)
    def __len__(self): return len(self.items)
    def __getitem__(self,index):
        src,dst,flow,valid=self.items[index]
        def load(p):
            im=Image.open(p).convert('RGB').resize((self.size,self.size),Image.Resampling.BILINEAR)
            return torch.from_numpy(np.asarray(im,dtype=np.float32).copy()).permute(2,0,1)/255.0
        return load(src),load(dst),torch.from_numpy(flow),torch.from_numpy(valid).unsqueeze(0)

def smoothness(flow):
    return (flow[:,:,:,1:]-flow[:,:,:,:-1]).abs().mean()+(flow[:,:,1:,:]-flow[:,:,:-1,:]).abs().mean()

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--size',type=int,default=64); p.add_argument('--steps',type=int,default=1600); p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--lr',type=float,default=1e-4); p.add_argument('--device',choices=['cpu','cuda'],default='cpu'); p.add_argument('--max-flow',type=float,default=0.45)
    a=p.parse_args(); device=torch.device('cuda' if a.device=='cuda' and torch.cuda.is_available() else 'cpu')
    ds=MoviPairs(a.data_dir,a.size,a.max_flow); loader=DataLoader(ds,batch_size=a.batch_size,shuffle=True,num_workers=0)
    model=BuorinTinyMotion(max_displacement=a.max_flow).to(device).train(); opt=torch.optim.AdamW(model.parameters(),lr=a.lr)
    step=0; running=0.0
    while step<a.steps:
        for src,dst,flow_gt,valid in loader:
            src,dst,flow_gt,valid=[x.to(device) for x in (src,dst,flow_gt,valid)]
            t=torch.ones(src.shape[0],device=device)
            pred,flow,vis=model(src,t)
            denom=valid.sum().clamp_min(1.0)
            flow_loss=((flow-flow_gt).abs()*valid).sum()/(denom*2.0)
            photo=((pred-dst).abs()).mean()
            smooth=smoothness(flow)
            vis_penalty=(1.0-vis).mean()
            loss=flow_loss+0.35*photo+0.01*smooth+0.02*vis_penalty
            if not torch.isfinite(loss): raise FloatingPointError('Non-finite supervised training loss')
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
            step+=1; running+=float(loss.detach())
            if step==1 or step%100==0: print(f'step={step}/{a.steps} loss={running/min(step,100):.6f} flow={flow_loss.item():.6f} photo={photo.item():.6f} valid={valid.mean().item():.3f}',flush=True); running=0.0
            if step>=a.steps: break
    a.output.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'model':model.cpu().state_dict(),'size':a.size,'architecture':'BuorinTinyMotion-MOViBackwardFlow-v1','max_displacement':a.max_flow,'training':'adjacent-frame backward-flow supervision'},a.output)
    print(f'SAVED_SUPERVISED_CHECKPOINT {a.output}',flush=True)
if __name__=='__main__': main()
