#!/usr/bin/env python3
"""Train BUORON TinyMotion on extracted, licensed video frames.

Expected layout:
  dataset/
    clip_001/frame_0001.jpg
    clip_001/frame_0002.jpg
    clip_002/frame_0001.jpg
    ...

This first baseline learns image-space warping only. It is not yet capable of
synthesizing unseen content. Training should initially be done on a computer
with PyTorch; the OPPO is the target inference device, not the training host.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from buoron_core import BuoronTinyMotion  # noqa: E402


class VideoPairDataset(Dataset):
    def __init__(self, root: Path, size: int):
        self.size = size
        self.sequences = []
        for folder in sorted(p for p in root.iterdir() if p.is_dir()):
            frames = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
            if len(frames) >= 2:
                self.sequences.append(frames)
        if not self.sequences:
            raise ValueError(f"No sequence folders with at least two image frames found in {root}")

    def __len__(self):
        return sum(len(seq) - 1 for seq in self.sequences)

    def __getitem__(self, index):
        for seq in self.sequences:
            count = len(seq) - 1
            if index < count:
                target_index = index + 1
                source = self._load(seq[0])
                target = self._load(seq[target_index])
                t = torch.tensor([target_index / (len(seq) - 1)], dtype=torch.float32)
                return source, target, t
            index -= count
        raise IndexError(index)

    def _load(self, path: Path):
        image = Image.open(path).convert("RGB").resize((self.size, self.size), Image.Resampling.BILINEAR)
        data = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
        return data


def smoothness(flow: torch.Tensor) -> torch.Tensor:
    dx = (flow[:, :, :, 1:] - flow[:, :, :, :-1]).abs().mean()
    dy = (flow[:, :, 1:, :] - flow[:, :, :-1, :]).abs().mean()
    return dx + dy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output", default="buoron_tiny_motion.pt", type=Path)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()

    if args.size < 32 or args.size % 8:
        parser.error("--size must be at least 32 and divisible by 8")
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    dataset = VideoPairDataset(args.data_dir, args.size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=False)
    model = BuoronTinyMotion().to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    step = 0
    while step < args.steps:
        for source, target, time_value in loader:
            source, target, time_value = source.to(device), target.to(device), time_value.to(device)
            predicted, flow, visibility = model(source, time_value)
            photo = (predicted - target).abs().mean()
            smooth = smoothness(flow)
            visible_penalty = (1.0 - visibility).mean()
            loss = photo + 0.05 * smooth + 0.05 * visible_penalty
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            step += 1
            if step == 1 or step % 25 == 0:
                print(f"step={step}/{args.steps} loss={loss.item():.5f} photo={photo.item():.5f}")
            if step >= args.steps:
                break
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.cpu().state_dict(), "size": args.size, "architecture": "BuoronTinyMotion-v0.1"}, args.output)
    print(f"Saved checkpoint: {args.output}")


if __name__ == "__main__":
    main()
