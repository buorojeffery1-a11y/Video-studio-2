"""BUORIN PairFlow v4: local feature-correlation motion estimator."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

class ConvBlock(nn.Module):
    def __init__(self, a: int, b: int, stride: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(a, b, 3, stride=stride, padding=1),
            nn.GroupNorm(8, b), nn.SiLU(inplace=True),
            nn.Conv2d(b, b, 3, padding=1),
            nn.GroupNorm(8, b), nn.SiLU(inplace=True),
        )
    def forward(self, x):
        return self.net(x)

class BuorinPairFlowV4(nn.Module):
    """Two-frame backward-flow estimator; not a one-frame video generator."""
    def __init__(self, max_displacement: float = 0.45, radius: int = 4):
        super().__init__()
        self.max_displacement = float(max_displacement)
        self.radius = int(radius)
        self.encoder = nn.Sequential(
            ConvBlock(3, 32, 2),
            ConvBlock(32, 48, 2),
            ConvBlock(48, 64),
        )
        corr_channels = (2 * self.radius + 1) ** 2
        self.decoder = nn.Sequential(
            ConvBlock(64 * 2 + corr_channels, 128),
            ConvBlock(128, 96),
            ConvBlock(96, 64),
        )
        self.flow_head = nn.Sequential(nn.Conv2d(64, 32, 3, padding=1),
                                       nn.SiLU(inplace=True),
                                       nn.Conv2d(32, 2, 3, padding=1))

    def correlation(self, source, target):
        # Cost volume: each channel compares source features with one local
        # displacement of target features. Features are L2-normalized.
        source = F.normalize(source, dim=1, eps=1e-6)
        target = F.normalize(target, dim=1, eps=1e-6)
        r = self.radius
        padded = F.pad(target, (r, r, r, r))
        h, w = source.shape[-2:]
        costs = []
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                shifted = padded[:, :, r + dy:r + dy + h, r + dx:r + dx + w]
                costs.append((source * shifted).sum(dim=1, keepdim=True))
        return torch.cat(costs, dim=1)

    def forward(self, source, target):
        if source.shape != target.shape or source.ndim != 4 or source.shape[1] != 3:
            raise ValueError("source and target must have matching [B,3,H,W] shapes")
        sf = self.encoder(source)
        tf = self.encoder(target)
        corr = self.correlation(sf, tf)
        fused = torch.cat((sf, tf, corr), dim=1)
        decoded = self.decoder(fused)
        decoded = F.interpolate(decoded, size=source.shape[-2:], mode="bilinear", align_corners=False)
        raw = self.flow_head(decoded)
        return torch.tanh(raw) * self.max_displacement
