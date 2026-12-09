#!/usr/bin/env python3
"""BUORIN PairFlow v9: object-aware smoothness for three-frame optical flow."""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image


class TripletDataset(Dataset):
    def __init__(self, root: Path, size: int, max_flow: float):
        self.items, self.size = [], size
        for clip in sorted(p for p in root.iterdir() if p.is_dir()):
            ap = root / f"{clip.name}_annotations.npz"
            if not ap.exists():
                continue
            frames = sorted(p for p in clip.iterdir()
                            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
            with np.load(ap) as ann:
                flows = np.asarray(ann["backward_flow"], dtype=np.float32)
                if "segmentations" not in ann:
                    raise ValueError(f"Missing segmentation masks in {ap}; v9 requires exported masks")
                segments = np.asarray(ann["segmentations"])
            if flows.shape[1:3] != (size, size) or flows.shape[-1] != 2:
                raise ValueError(f"Unexpected flow shape {flows.shape} in {ap}")
            if segments.shape != (len(frames), size, size):
                raise ValueError(
                    f"Unexpected segmentation shape {segments.shape}; "
                    f"expected {(len(frames), size, size)} in {ap}"
                )
            norm = np.stack((flows[..., 1] * 2 / max(size - 1, 1),
                             flows[..., 0] * 2 / max(size - 1, 1)), axis=1)
            for i in range(1, min(len(frames) - 1, len(norm) - 1)):
                pair = []
                for f in (norm[i], norm[i + 1]):
                    valid = np.isfinite(f).all(axis=0) & (np.abs(f).max(axis=0) <= max_flow)
                    pair.append((f, valid.astype(np.float32)))
                if pair[0][1].mean() >= .05 and pair[1][1].mean() >= .05:
                    self.items.append((frames[i - 1], frames[i], frames[i + 1],
                                       pair[0], pair[1],
                                       segments[i].astype(np.int64),
                                       segments[i + 1].astype(np.int64)))
        if not self.items:
            raise ValueError(f"No valid frame triplets in {root}")
        print(f"Loaded {len(self.items)} frame triplets with segmentation masks from {root}",
              flush=True)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        a, b, c, p1, p2, s1, s2 = self.items[i]

        def load(path):
            im = Image.open(path).convert("RGB").resize(
                (self.size, self.size), Image.Resampling.BILINEAR)
            return torch.from_numpy(np.asarray(im, dtype=np.float32).copy()).permute(2, 0, 1) / 255

        def target(pair):
            f, m = pair
            return torch.from_numpy(f.copy()), torch.from_numpy(m.copy()).unsqueeze(0)

        f1, m1 = target(p1)
        f2, m2 = target(p2)
        return (load(a), load(b), load(c), f1, m1, f2, m2,
                torch.from_numpy(s1.copy()), torch.from_numpy(s2.copy()))


def augment(a, b, c, f1, m1, f2, m2, s1, s2):
    if torch.rand(()) < .5:
        a, b, c = [x.flip(-1) for x in (a, b, c)]
        f1, f2 = [x.flip(-1).clone() for x in (f1, f2)]
        m1, m2 = m1.flip(-1), m2.flip(-1)
        s1, s2 = s1.flip(-1), s2.flip(-1)
        f1[:, 0] *= -1
        f2[:, 0] *= -1
    if torch.rand(()) < .5:
        a, b, c = [x.flip(-2) for x in (a, b, c)]
        f1, f2 = [x.flip(-2).clone() for x in (f1, f2)]
        m1, m2 = m1.flip(-2), m2.flip(-2)
        s1, s2 = s1.flip(-2), s2.flip(-2)
        f1[:, 1] *= -1
        f2[:, 1] *= -1
    return a, b, c, f1, m1, f2, m2, s1, s2


class Conv(nn.Module):
    def __init__(self, ci, co, stride=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ci, co, 3, stride, 1, bias=False), nn.BatchNorm2d(co), nn.SiLU(),
            nn.Conv2d(co, co, 3, 1, 1, bias=False), nn.BatchNorm2d(co), nn.SiLU())

    def forward(self, x):
        return self.net(x)


class TemporalFlowV9(nn.Module):
    def __init__(self, radius=3, max_flow=.45):
        super().__init__()
        self.radius = radius
        self.max_flow = max_flow
        self.stem = Conv(3, 12, 2)
        self.enc = nn.Sequential(Conv(12, 20, 2), Conv(20, 24))
        n = (2 * radius + 1) ** 2
        self.fuse = nn.Sequential(Conv(48 + 2 * n, 48), Conv(48, 32))
        self.up32 = Conv(32 + 12, 24)
        self.up64 = Conv(24 + 6, 16)
        self.head = nn.Conv2d(16, 2, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def correlation(self, source, target):
        b, c, h, w = target.shape
        r = self.radius
        padded = F.pad(source, (r, r, r, r))
        corr = []
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                shifted = padded[:, :, r + dy:r + dy + h, r + dx:r + dx + w]
                corr.append((target * shifted).mean(1, keepdim=True))
        return torch.cat(corr, 1)

    def decode(self, source_img, target_img, sf, tf, main_corr, context_corr):
        x = self.fuse(torch.cat((tf, sf, main_corr, context_corr), 1))
        target_features = self.stem(target_img)
        x = F.interpolate(x, size=target_features.shape[-2:],
                          mode="bilinear", align_corners=False)
        x = self.up32(torch.cat((x, target_features), 1))
        x = F.interpolate(x, size=source_img.shape[-2:],
                          mode="bilinear", align_corners=False)
        x = self.up64(torch.cat((x, torch.cat((source_img, target_img), 1)), 1))
        return torch.tanh(self.head(x)) * self.max_flow

    def forward(self, previous, current, following):
        p0, c0, n0 = [self.stem(x) for x in (previous, current, following)]
        pf, cf, nf = [self.enc(x) for x in (p0, c0, n0)]
        pc = self.correlation(pf, cf)
        cn = self.correlation(cf, nf)
        flow_prev = self.decode(previous, current, pf, cf, pc, cn)
        flow_next = self.decode(current, following, cf, nf, cn, pc)
        return flow_prev, flow_next


def masked_epe(pred, gt, mask):
    epe = torch.sqrt(((pred - gt) ** 2).sum(1, keepdim=True) + 1e-6)
    return (epe * mask).sum() / mask.sum().clamp_min(1)


def object_aware_smoothness(flow, segments, valid):
    """Penalize flow changes only between neighboring valid pixels in the same segment."""
    same_x = (segments[:, :, 1:] == segments[:, :, :-1]).unsqueeze(1)
    same_y = (segments[:, 1:, :] == segments[:, :-1, :]).unsqueeze(1)
    valid_x = valid[:, :, :, 1:].bool() & valid[:, :, :, :-1].bool()
    valid_y = valid[:, :, 1:, :].bool() & valid[:, :, :-1, :].bool()
    dx = (flow[:, :, :, 1:] - flow[:, :, :, :-1]).abs().mean(1, keepdim=True)
    dy = (flow[:, :, 1:, :] - flow[:, :, :-1, :]).abs().mean(1, keepdim=True)
    mx = same_x & valid_x
    my = same_y & valid_y
    loss_x = (dx * mx).sum() / mx.sum().clamp_min(1)
    loss_y = (dy * my).sum() / my.sum().clamp_min(1)
    return loss_x + loss_y


def evaluate(model, root, size, max_flow, device):
    ds = TripletDataset(root, size, max_flow)
    errors, bases, pixels = [], [], 0
    model.eval()
    with torch.inference_mode():
        for batch in DataLoader(ds, batch_size=4, shuffle=False, num_workers=0):
            previous, current, following, f2, m2 = [
                x.to(device) for x in (batch[0], batch[1], batch[2], batch[5], batch[6])]
            _, pred = model(previous, current, following)
            epe = torch.sqrt(((pred - f2) ** 2).sum(1) + 1e-6)
            base = torch.sqrt((f2 ** 2).sum(1) + 1e-6)
            valid = m2[:, 0].bool()
            errors.extend(epe[valid].cpu().tolist())
            bases.extend(base[valid].cpu().tolist())
            pixels += int(valid.sum())
    if not errors:
        raise RuntimeError(f"No valid evaluation pixels in {root}")
    me, be = float(np.mean(errors)), float(np.mean(bases))
    return {
        "split": root.name,
        "checkpoint": "temporal_flow_v9.pt",
        "adjacent_pairs": len(ds),
        "valid_pixels": pixels,
        "flow_epe_normalized": me,
        "zero_flow_baseline_epe_normalized": be,
        "flow_epe_improvement_percent": (be - me) / max(be, 1e-12) * 100,
        "interpretation": (
            "Three-frame temporal-context backward-flow estimation with "
            "segmentation-aware smoothness. This is not a video generator.")
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["train", "evaluate"], required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--size", type=int, default=96)
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=.0001)
    p.add_argument("--max-flow", type=float, default=.45)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--seed", type=int, default=20261212)
    a = p.parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    device = torch.device("cuda" if a.device == "cuda" and torch.cuda.is_available() else "cpu")

    if a.mode == "train":
        ds = TripletDataset(a.data_dir, a.size, a.max_flow)
        loader = DataLoader(ds, batch_size=a.batch_size, shuffle=True,
                            num_workers=0, drop_last=False)
        model = TemporalFlowV9(max_flow=a.max_flow).to(device).train()
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-5)
        step, running = 0, 0.0
        while step < a.steps:
            for batch in loader:
                previous, current, following, f1, m1, f2, m2, s1, s2 = [
                    x.to(device) for x in batch]
                (previous, current, following, f1, m1, f2, m2, s1, s2) = augment(
                    previous, current, following, f1, m1, f2, m2, s1, s2)
                pred1, pred2 = model(previous, current, following)
                loss1 = masked_epe(pred1, f1, m1)
                loss2 = masked_epe(pred2, f2, m2)
                smooth = object_aware_smoothness(pred1, s1, m1) + object_aware_smoothness(pred2, s2, m2)
                loss = .5 * (loss1 + loss2) + .005 * smooth
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                step += 1
                running += float(loss.detach())
                if step == 1 or step % 100 == 0:
                    print(f"step={step}/{a.steps} loss={running / min(step, 100):.6f}",
                          flush=True)
                    running = 0.0
                if step >= a.steps:
                    break
        a.output.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model": model.cpu().state_dict(),
            "size": a.size,
            "architecture": "TemporalFlowV9-three-frame-object-aware-smoothness",
            "max_flow": a.max_flow,
            "radius": model.radius,
            "steps": a.steps,
            "seed": a.seed,
            "smoothness": "same-segment-neighbor-pairs-only"
        }, a.output)
        print(f"SAVED_TEMPORAL_FLOW_V9 {a.output}", flush=True)
    else:
        if not a.checkpoint:
            p.error("--checkpoint is required for evaluate mode")
        ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
        model = TemporalFlowV9(max_flow=float(ck["max_flow"]),
                               radius=int(ck["radius"])).to(device)
        model.load_state_dict(ck["model"])
        result = evaluate(model, a.data_dir, int(ck["size"]),
                          float(ck["max_flow"]), device)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
