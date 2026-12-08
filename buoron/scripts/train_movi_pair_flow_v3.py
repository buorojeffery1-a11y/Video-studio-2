#!/usr/bin/env python3
"""BUORIN PairFlow v3: supervised flow plus backward-warp photometric loss."""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from buoron_core.model import BuorinPairFlow


class MoviPairs(Dataset):
    def __init__(self, root: Path, size: int, max_flow: float):
        self.items, self.size = [], size
        for clip in sorted(p for p in root.iterdir() if p.is_dir()):
            frames = sorted(p for p in clip.iterdir()
                            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
            ann_path = root / f"{clip.name}_annotations.npz"
            if len(frames) < 2 or not ann_path.exists():
                continue
            with np.load(ann_path) as ann:
                flow = np.asarray(ann["backward_flow"], dtype=np.float32)
            if flow.shape[:3] != (len(frames), size, size) or flow.shape[-1] != 2:
                raise ValueError(f"Unexpected backward_flow shape {flow.shape} in {ann_path}")
            if not np.isfinite(flow).all():
                raise ValueError(f"Non-finite flow in {ann_path}")
            # MOVi annotation order is (row, column); model order is (x, y).
            normalized = np.stack((flow[..., 1] * 2 / max(size - 1, 1),
                                   flow[..., 0] * 2 / max(size - 1, 1)), axis=1)
            for i in range(1, len(frames)):
                target_flow = normalized[i]
                valid = np.max(np.abs(target_flow), axis=0) <= max_flow
                if valid.mean() >= 0.05:
                    self.items.append((frames[i-1], frames[i],
                                       target_flow.astype(np.float32),
                                       valid.astype(np.float32)))
        if not self.items:
            raise ValueError(f"No valid pairs found in {root}")
        print(f"Loaded {len(self.items)} pairs from {root}", flush=True)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        a, b, flow, valid = self.items[i]
        def load(p):
            im = Image.open(p).convert("RGB").resize(
                (self.size, self.size), Image.Resampling.BILINEAR)
            return torch.from_numpy(np.asarray(im, dtype=np.float32).copy()).permute(2,0,1)/255
        return load(a), load(b), torch.from_numpy(flow), torch.from_numpy(valid)[None]


def augment(src, dst, flow, valid):
    h = torch.rand(src.shape[0], device=src.device) < .5
    v = torch.rand(src.shape[0], device=src.device) < .5
    def pick(mask, a, b):
        return torch.where(mask[:,None,None,None], b, a)
    sh, dh, fh, vh = src.flip(-1), dst.flip(-1), flow.flip(-1).clone(), valid.flip(-1)
    fh[:,0] *= -1
    src, dst, flow, valid = pick(h,src,sh), pick(h,dst,dh), pick(h,flow,fh), pick(h,valid,vh)
    sv, dv, fv, vv = src.flip(-2), dst.flip(-2), flow.flip(-2).clone(), valid.flip(-2)
    fv[:,1] *= -1
    return pick(v,src,sv), pick(v,dst,dv), pick(v,flow,fv), pick(v,valid,vv)


def warp_backward(source, flow):
    b, _, h, w = source.shape
    ys = torch.linspace(-1,1,h,device=source.device,dtype=source.dtype)
    xs = torch.linspace(-1,1,w,device=source.device,dtype=source.dtype)
    yy, xx = torch.meshgrid(ys,xs,indexing="ij")
    base = torch.stack((xx,yy),dim=-1)[None].expand(b,-1,-1,-1)
    return F.grid_sample(source, base + flow.permute(0,2,3,1),
                         mode="bilinear", padding_mode="border", align_corners=True)


def smoothness(flow):
    return ((flow[:,:,:,1:] - flow[:,:,:,:-1]).abs().mean()
            + (flow[:,:,1:,:] - flow[:,:,:-1,:]).abs().mean())


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-dir",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--size",type=int,default=64)
    p.add_argument("--steps",type=int,default=3000)
    p.add_argument("--batch-size",type=int,default=4)
    p.add_argument("--lr",type=float,default=7e-5)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--max-flow",type=float,default=.45)
    p.add_argument("--photo-weight",type=float,default=.1)
    a=p.parse_args()
    device=torch.device("cuda" if a.device=="cuda" and torch.cuda.is_available() else "cpu")
    ds=MoviPairs(a.data_dir,a.size,a.max_flow)
    loader=DataLoader(ds,batch_size=a.batch_size,shuffle=True,num_workers=0)
    model=BuorinPairFlow(max_displacement=a.max_flow).to(device).train()
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr)
    step=0; total=0.
    while step<a.steps:
        for src,dst,gt,valid in loader:
            src,dst,gt,valid=[x.to(device) for x in (src,dst,gt,valid)]
            src,dst,gt,valid=augment(src,dst,gt,valid)
            pred=model(src,dst)
            denom=valid.sum().clamp_min(1.)
            flow_loss=((pred-gt).abs()*valid).sum()/(2*denom)
            reconstructed=warp_backward(src,pred)
            photo=((reconstructed-dst).abs()*valid).sum()/(3*denom)
            loss=flow_loss+a.photo_weight*photo+.005*smoothness(pred)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite v3 objective")
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step(); step+=1; total+=float(loss.detach())
            if step==1 or step%100==0:
                print(f"step={step}/{a.steps} loss={total/min(step,100):.6f} "
                      f"flow={flow_loss.item():.6f} photo={photo.item():.6f} "
                      f"valid={valid.mean().item():.3f}",flush=True)
                total=0.
            if step>=a.steps: break
    a.output.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"model":model.cpu().state_dict(),"size":a.size,
                "architecture":"BuorinPairFlow-MOViBackwardFlow-v3-Photo",
                "max_displacement":a.max_flow,
                "training":"supervised backward flow + masked photometric warp loss + flip augmentation",
                "photo_weight":a.photo_weight},a.output)
    print(f"SAVED_PAIR_FLOW_V3_CHECKPOINT {a.output}",flush=True)

if __name__=="__main__": main()
