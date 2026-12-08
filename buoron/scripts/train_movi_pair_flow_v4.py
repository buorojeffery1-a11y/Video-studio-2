#!/usr/bin/env python3
"""Train PairFlow v4 using local feature correlation and endpoint-error loss."""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from buoron_core.pair_flow_v4 import BuorinPairFlowV4
from train_movi_pair_flow_v3 import MoviPairs, augment

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.0001)
    p.add_argument("--max-flow", type=float, default=0.45)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a = p.parse_args()
    device = torch.device("cuda" if a.device == "cuda" and torch.cuda.is_available() else "cpu")
    ds = MoviPairs(a.data_dir, a.size, a.max_flow)
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=True, num_workers=0, drop_last=True)
    model = BuorinPairFlowV4(max_displacement=a.max_flow).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    step = 0
    while step < a.steps:
        for src, dst, gt, valid in loader:
            src, dst, gt, valid = [x.to(device) for x in (src, dst, gt, valid)]
            src, dst, gt, valid = augment(src, dst, gt, valid)
            pred = model(src, dst)
            # Match the evaluator's endpoint-error metric directly.
            epe = torch.sqrt(torch.sum((pred - gt) ** 2, dim=1) + 1e-8)
            mask = valid[:, 0]
            data_loss = (epe * mask).sum() / mask.sum().clamp_min(1.0)
            dx = pred[:, :, :, 1:] - pred[:, :, :, :-1]
            dy = pred[:, :, 1:, :] - pred[:, :, :-1, :]
            smooth = dx.abs().mean() + dy.abs().mean()
            loss = data_loss + 0.002 * smooth
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite PairFlow v4 loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step == 1 or step % 100 == 0:
                print(f"step={step}/{a.steps} epe_loss={data_loss.item():.6f} smooth={smooth.item():.6f}", flush=True)
            if step >= a.steps:
                break
    a.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.cpu().state_dict(), "size": a.size,
                "architecture": "BuorinPairFlowV4-local-correlation",
                "max_displacement": a.max_flow,
                "training": "MOVi-A supervised backward flow; endpoint-error loss; flip augmentation"},
               a.output)
    print(f"SAVED_PAIR_FLOW_V4_CHECKPOINT {a.output}", flush=True)
if __name__ == "__main__":
    main()
