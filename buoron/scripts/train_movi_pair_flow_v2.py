#!/usr/bin/env python3
"""Train BUORIN PairFlow v2 with symmetry-preserving MOVi-A augmentation.

This remains a two-frame backward-flow estimator, not a video generator.
Horizontal/vertical flips transform both RGB inputs and the corresponding
flow-vector signs. The validation and test splits are never augmented.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from buoron_core.model import BuorinPairFlow


class MoviPairs(Dataset):
    def __init__(self, root: Path, size: int, max_flow: float):
        self.items = []
        self.size = size
        for clip in sorted(p for p in root.iterdir() if p.is_dir()):
            frames = sorted(p for p in clip.iterdir()
                            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
            ann_path = root / f"{clip.name}_annotations.npz"
            if len(frames) < 2 or not ann_path.exists():
                continue
            with np.load(ann_path) as ann:
                if "backward_flow" not in ann:
                    raise ValueError(f"Missing backward_flow in {ann_path}")
                flow = np.asarray(ann["backward_flow"], dtype=np.float32)
            if flow.shape[:3] != (len(frames), size, size) or flow.shape[-1] != 2:
                raise ValueError(f"Unexpected backward_flow shape {flow.shape} in {ann_path}")
            if not np.isfinite(flow).all():
                raise ValueError(f"Non-finite flow in {ann_path}; refusing to train")
            normalized = np.stack(
                (flow[..., 1] * 2.0 / max(size - 1, 1),
                 flow[..., 0] * 2.0 / max(size - 1, 1)), axis=1)
            for target_idx in range(1, len(frames)):
                target_flow = normalized[target_idx]
                valid = np.max(np.abs(target_flow), axis=0) <= max_flow
                if valid.mean() < 0.05:
                    continue
                self.items.append((frames[target_idx - 1], frames[target_idx],
                                   target_flow.astype(np.float32),
                                   valid.astype(np.float32)))
        if not self.items:
            raise ValueError(f"No valid adjacent frame pairs in {root}")
        print(f"Loaded {len(self.items)} adjacent frame pairs from {root}", flush=True)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        src, dst, flow, valid = self.items[index]
        def load(path):
            im = Image.open(path).convert("RGB").resize(
                (self.size, self.size), Image.Resampling.BILINEAR)
            arr = np.asarray(im, dtype=np.float32).copy()
            return torch.from_numpy(arr).permute(2, 0, 1) / 255.0
        return (load(src), load(dst), torch.from_numpy(flow),
                torch.from_numpy(valid).unsqueeze(0))


def augment_pair_batch(src, dst, flow, valid):
    """Apply independent per-example flips and transform vector signs."""
    batch = src.shape[0]
    horizontal = torch.rand(batch, device=src.device) < 0.5
    vertical = torch.rand(batch, device=src.device) < 0.5

    def choose(mask, original, flipped):
        return torch.where(mask[:, None, None, None], flipped, original)

    src_h, dst_h = src.flip(-1), dst.flip(-1)
    flow_h = flow.flip(-1).clone()
    valid_h = valid.flip(-1)
    flow_h[:, 0] = -flow_h[:, 0]
    src = choose(horizontal, src, src_h)
    dst = choose(horizontal, dst, dst_h)
    flow = choose(horizontal, flow, flow_h)
    valid = choose(horizontal, valid, valid_h)

    src_v, dst_v = src.flip(-2), dst.flip(-2)
    flow_v = flow.flip(-2).clone()
    valid_v = valid.flip(-2)
    flow_v[:, 1] = -flow_v[:, 1]
    src = choose(vertical, src, src_v)
    dst = choose(vertical, dst, dst_v)
    flow = choose(vertical, flow, flow_v)
    valid = choose(vertical, valid, valid_v)
    return src, dst, flow, valid


def smoothness(flow):
    dx = (flow[:, :, :, 1:] - flow[:, :, :, :-1]).abs().mean()
    dy = (flow[:, :, 1:, :] - flow[:, :, :-1, :]).abs().mean()
    return dx + dy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--max-flow", type=float, default=0.45)
    p.add_argument("--no-flip-augmentation", action="store_true")
    a = p.parse_args()
    device = torch.device("cuda" if a.device == "cuda" and torch.cuda.is_available() else "cpu")
    ds = MoviPairs(a.data_dir, a.size, a.max_flow)
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=True, num_workers=0)
    model = BuorinPairFlow(max_displacement=a.max_flow).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    step = 0
    running = 0.0
    while step < a.steps:
        for src, dst, flow_gt, valid in loader:
            src, dst, flow_gt, valid = [
                x.to(device) for x in (src, dst, flow_gt, valid)]
            if not a.no_flip_augmentation:
                src, dst, flow_gt, valid = augment_pair_batch(src, dst, flow_gt, valid)
            flow = model(src, dst)
            denom = valid.sum().clamp_min(1.0)
            flow_loss = ((flow - flow_gt).abs() * valid).sum() / (denom * 2.0)
            loss = flow_loss + 0.01 * smoothness(flow)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite PairFlow v2 training loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            running += float(loss.detach())
            if step == 1 or step % 100 == 0:
                print(f"step={step}/{a.steps} loss={running/min(step,100):.6f} "
                      f"flow={flow_loss.item():.6f} valid={valid.mean().item():.3f} "
                      f"flip_aug={not a.no_flip_augmentation}", flush=True)
                running = 0.0
            if step >= a.steps:
                break
    a.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.cpu().state_dict(),
        "size": a.size,
        "architecture": "BuorinPairFlow-MOViBackwardFlow-v2-FlipAug",
        "max_displacement": a.max_flow,
        "training": "two-frame backward-flow estimation; horizontal and vertical "
                    "flip augmentation with vector-sign correction",
    }, a.output)
    print(f"SAVED_PAIR_FLOW_V2_CHECKPOINT {a.output}", flush=True)


if __name__ == "__main__":
    main()
