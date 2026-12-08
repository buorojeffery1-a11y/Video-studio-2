"""PairFlow v4: local feature-correlation motion estimator."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

class Conv(nn.Module):
    def __init__(self, a, b, stride=1):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(a,b,3,stride=stride,padding=1),
                               nn.GroupNorm(8,b),nn.SiLU(),
                               nn.Conv2d(b,b,3,padding=1),
                               nn.GroupNorm(8,b),nn.SiLU())
    def forward(self,x): return self.net(x)

class BuorinPairFlowV4(nn.Module):
    """Local cost-volume matching plus a small full-resolution flow refiner."""
    def __init__(self, max_displacement=.45, radius=4, temperature=.07):
        super().__init__()
        self.max_displacement=float(max_displacement)
        self.radius=int(radius); self.temperature=float(temperature)
        self.features=nn.Sequential(Conv(3,32,2),Conv(32,48,2))
        self.refine=nn.Sequential(
            Conv(8,32),Conv(32,32),nn.Conv2d(32,2,3,padding=1))
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self, source, target):
        if source.shape != target.shape or source.ndim != 4 or source.shape[1] != 3:
            raise ValueError("source and target must have matching [B,3,H,W] shapes")
        b,_,h,w=source.shape
        fs=F.normalize(self.features(source),dim=1,eps=1e-6)
        ft=F.normalize(self.features(target),dim=1,eps=1e-6)
        _,c,hh,ww=fs.shape
        pad=self.radius
        padded=F.pad(fs,(pad,pad,pad,pad))
        costs=[]
        for dy in range(-pad,pad+1):
            for dx in range(-pad,pad+1):
                shifted=padded[:,:,pad+dy:pad+dy+hh,pad+dx:pad+dx+ww]
                costs.append((ft*shifted).sum(1))
        logits=torch.stack(costs,dim=1)/self.temperature
        probs=torch.softmax(logits,dim=1)
        offsets=torch.tensor([(dx,dy) for dy in range(-pad,pad+1)
                              for dx in range(-pad,pad+1)],
                             device=source.device,dtype=source.dtype)
        expected=torch.einsum("bkhw,kd->bdhw",probs,offsets)
        # Feature stride is four input pixels; grid coordinates are normalized.
        initial=torch.stack((expected[:,0]*8/max(w-1,1),
                             expected[:,1]*8/max(h-1,1)),dim=1)
        initial=F.interpolate(initial,size=(h,w),mode="bilinear",align_corners=True)
        residual=torch.tanh(self.refine(torch.cat((source,target,initial),dim=1)))*0.08
        return (initial+residual).clamp(-self.max_displacement,self.max_displacement)
