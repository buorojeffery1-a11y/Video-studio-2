"""BUORIN TinyMotion: compact image-space motion-warping baseline.

This is an early research model, not a complete generative video model.
It predicts a bounded flow field and visibility mask, then warps the
source frame. It cannot synthesize unseen content.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _bilinear_sample_border(image: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Bilinear sampler matching grid_sample(align_corners=True, padding_mode='border').

    Uses gather + arithmetic instead of ONNX GridSample so mobile CPU runtimes
    without a GridSample kernel can execute the completion model.
    """
    batch, channels, height, width = image.shape
    x = ((grid[..., 0] + 1.0) * (width - 1) * 0.5).clamp(0.0, float(width - 1))
    y = ((grid[..., 1] + 1.0) * (height - 1) * 0.5).clamp(0.0, float(height - 1))
    x0 = torch.floor(x).to(torch.long)
    y0 = torch.floor(y).to(torch.long)
    x1 = torch.clamp(x0 + 1, max=width - 1)
    y1 = torch.clamp(y0 + 1, max=height - 1)
    wx = (x - x0.to(x.dtype)).unsqueeze(1)
    wy = (y - y0.to(y.dtype)).unsqueeze(1)
    flat = image.reshape(batch, channels, height * width)

    def pick(ix: torch.Tensor, iy: torch.Tensor) -> torch.Tensor:
        index = (iy * width + ix).reshape(batch, 1, height * width)
        index = index.expand(batch, channels, height * width)
        return torch.gather(flat, 2, index).reshape(batch, channels, height, width)

    top_left = pick(x0, y0)
    top_right = pick(x1, y0)
    bottom_left = pick(x0, y1)
    bottom_right = pick(x1, y1)
    top = top_left * (1.0 - wx) + top_right * wx
    bottom = bottom_left * (1.0 - wx) + bottom_right * wx
    return top * (1.0 - wy) + bottom * wy


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class BuorinTinyMotion(nn.Module):
    """Predict a flow warp from one RGB image and normalized time.

    Inputs:
      image: [B, 3, H, W], RGB float in [0, 1]
      time: [B, 1] or [B], normalized time in [0, 1]
    Returns:
      generated_frame [B, 3, H, W], flow [B, 2, H, W],
      visibility [B, 1, H, W].
    """

    def __init__(self, base_channels: int = 16, max_displacement: float = 0.45):
        super().__init__()
        c = base_channels
        self.max_displacement = float(max_displacement)
        self.enc1 = ConvBlock(4, c)
        self.enc2 = ConvBlock(c, c * 2, stride=2)
        self.enc3 = ConvBlock(c * 2, c * 3, stride=2)
        self.bottleneck = ConvBlock(c * 3, c * 4, stride=2)
        self.dec3 = ConvBlock(c * 7, c * 3)
        self.dec2 = ConvBlock(c * 5, c * 2)
        self.dec1 = ConvBlock(c * 3, c)
        self.head = nn.Conv2d(c, 3, kernel_size=3, padding=1)

    def forward(self, image: torch.Tensor, time: torch.Tensor):
        if time.ndim == 1:
            time = time[:, None]
        tmap = time.reshape(time.shape[0], 1, 1, 1).expand(
            -1, 1, image.shape[-2], image.shape[-1]
        )
        x = torch.cat((image, tmap), dim=1)
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        z = self.bottleneck(e3)
        d3 = self.dec3(torch.cat((
            F.interpolate(z, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3
        ), dim=1))
        d2 = self.dec2(torch.cat((
            F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2
        ), dim=1))
        d1 = self.dec1(torch.cat((
            F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1
        ), dim=1))
        raw = self.head(d1)
        flow = torch.tanh(raw[:, :2]) * self.max_displacement * tmap
        visibility = torch.sigmoid(raw[:, 2:3])

        height, width = image.shape[-2:]
        ys = torch.linspace(-1.0, 1.0, height, device=image.device, dtype=image.dtype)
        xs = torch.linspace(-1.0, 1.0, width, device=image.device, dtype=image.dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        base_grid = torch.stack((xx, yy), dim=-1).unsqueeze(0).expand(image.shape[0], -1, -1, -1)
        sample_grid = base_grid + flow.permute(0, 2, 3, 1)
        warped = F.grid_sample(
            image, sample_grid, mode="bilinear", padding_mode="border", align_corners=True
        )
        frame = warped * visibility + image * (1.0 - visibility)
        return frame, flow, visibility


# Backwards-compatible alias so existing export and Android tooling keeps working.
BuoronTinyMotion = BuorinTinyMotion

class BuorinPairFlow(nn.Module):
    """Estimate backward optical flow from a source/target RGB frame pair.

    This is a motion-estimation research component, not a one-image video
    generator. Inputs are two RGB tensors in [0, 1], each [B, 3, H, W].
    Output is normalized backward flow in grid_sample (x, y) order.
    """
    def __init__(self, base_channels: int = 16, max_displacement: float = 0.45):
        super().__init__()
        c = base_channels
        self.max_displacement = float(max_displacement)
        self.enc1 = ConvBlock(6, c)
        self.enc2 = ConvBlock(c, c * 2, stride=2)
        self.enc3 = ConvBlock(c * 2, c * 3, stride=2)
        self.bottleneck = ConvBlock(c * 3, c * 4, stride=2)
        self.dec3 = ConvBlock(c * 7, c * 3)
        self.dec2 = ConvBlock(c * 5, c * 2)
        self.dec1 = ConvBlock(c * 3, c)
        self.head = nn.Conv2d(c, 2, kernel_size=3, padding=1)

    def forward(self, source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if source.shape != target.shape or source.ndim != 4 or source.shape[1] != 3:
            raise ValueError("source and target must have matching [B, 3, H, W] shapes")
        x = torch.cat((source, target), dim=1)
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        z = self.bottleneck(e3)
        d3 = self.dec3(torch.cat((F.interpolate(z, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3), dim=1))
        d2 = self.dec2(torch.cat((F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2), dim=1))
        d1 = self.dec1(torch.cat((F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1), dim=1))
        return torch.tanh(self.head(d1)) * self.max_displacement



class BuorinTinyMotionCompletion(nn.Module):
    """Experimental motion warp plus learned RGB completion residual.

    Unlike v0.1, this variant can alter pixels using decoder features rather
    than only sampling existing source pixels. This is an experiment, not a
    claim of reliable inpainting or realistic video generation.
    """
    def __init__(self, base_channels: int = 16, max_displacement: float = 0.45,
                 max_residual: float = 0.25):
        super().__init__()
        c = base_channels
        self.max_displacement = float(max_displacement)
        self.max_residual = float(max_residual)
        self.enc1 = ConvBlock(4, c)
        self.enc2 = ConvBlock(c, c * 2, stride=2)
        self.enc3 = ConvBlock(c * 2, c * 3, stride=2)
        self.bottleneck = ConvBlock(c * 3, c * 4, stride=2)
        self.dec3 = ConvBlock(c * 7, c * 3)
        self.dec2 = ConvBlock(c * 5, c * 2)
        self.dec1 = ConvBlock(c * 3, c)
        self.head = nn.Conv2d(c, 5, kernel_size=3, padding=1)

    def forward(self, image: torch.Tensor, time: torch.Tensor):
        if time.ndim == 1:
            time = time[:, None]
        tmap = time.reshape(time.shape[0], 1, 1, 1).expand(
            -1, 1, image.shape[-2], image.shape[-1]
        )
        x = torch.cat((image, tmap), dim=1)
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        z = self.bottleneck(e3)
        d3 = self.dec3(torch.cat((
            F.interpolate(z, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3
        ), dim=1))
        d2 = self.dec2(torch.cat((
            F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2
        ), dim=1))
        d1 = self.dec1(torch.cat((
            F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1
        ), dim=1))
        raw = self.head(d1)
        flow = torch.tanh(raw[:, :2]) * self.max_displacement * tmap
        residual = torch.tanh(raw[:, 2:5]) * self.max_residual * tmap
        height, width = image.shape[-2:]
        ys = torch.linspace(-1.0, 1.0, height, device=image.device, dtype=image.dtype)
        xs = torch.linspace(-1.0, 1.0, width, device=image.device, dtype=image.dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        base_grid = torch.stack((xx, yy), dim=-1).unsqueeze(0).expand(image.shape[0], -1, -1, -1)
        sample_grid = base_grid + flow.permute(0, 2, 3, 1)
        warped = _bilinear_sample_border(image, sample_grid)
        frame = (warped + residual).clamp(0.0, 1.0)
        # grid_sample can introduce tiny floating-point differences even for
        # an identity grid. Guarantee exact identity when the requested time
        # is zero, which is an important invariant for video frame prediction.
        frame = torch.where(tmap == 0, image, frame)
        return frame, flow, residual
