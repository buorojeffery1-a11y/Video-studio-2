"""P5-B6 trainable latent-appearance decoder (research architecture).

P5-B4 supplies text-conditioned temporal tokens and trajectory/visibility
controls. P5-B6 learns spatial appearance from those tokens rather than using
the P5-B4 RGB decoder. This module is an architecture milestone, not a
trained or production-ready video generator.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ResidualUpsampleBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.main = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(min(8, out_channels), out_channels), nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(min(8, out_channels), out_channels),
        )
        self.skip = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_channels, out_channels, 1),
        )
        self.activation = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.main(x) + self.skip(x))


class P5B6AppearanceDecoder(nn.Module):
    """Decode [B,T,C] temporal latents into temporally linked RGB frames."""

    def __init__(self, width: int = 64, image_size: int = 64) -> None:
        super().__init__()
        if width < 8 or width % 8 or image_size < 32 or image_size % 8:
            raise ValueError("width must be >=8 and divisible by 8; image_size >=32 and divisible by 8")
        self.width = width
        self.image_size = image_size
        self.latent_projection = nn.Linear(width, width * 16)
        self.temporal_fusion = nn.Sequential(
            nn.Conv3d(width, width, kernel_size=(3, 1, 1), padding=(1, 0, 0)),
            nn.GroupNorm(8, width), nn.SiLU(),
            nn.Conv3d(width, width, kernel_size=(3, 1, 1), padding=(1, 0, 0)),
            nn.SiLU(),
        )
        self.spatial_condition = nn.Conv2d(4, width, 1)
        self.fuse = nn.Sequential(nn.Conv2d(width * 2, width, 3, padding=1), nn.SiLU())
        self.up1 = ResidualUpsampleBlock(width, width // 2)
        self.up2 = ResidualUpsampleBlock(width // 2, width // 4)
        self.up3 = ResidualUpsampleBlock(width // 4, width // 8)
        self.to_rgb = nn.Sequential(nn.Conv2d(width // 8, 3, 3, padding=1), nn.Sigmoid())

    def forward(self, temporal_latents: torch.Tensor, spatial_controls: torch.Tensor) -> torch.Tensor:
        if temporal_latents.ndim != 3 or temporal_latents.shape[-1] != self.width:
            raise ValueError("temporal_latents must have shape [B,T,width]")
        if spatial_controls.ndim != 5 or spatial_controls.shape[:3] != (
            temporal_latents.shape[0], temporal_latents.shape[1], 4
        ):
            raise ValueError("spatial_controls must have shape [B,T,4,H,W]")
        batch, frames, _ = temporal_latents.shape
        height, width = spatial_controls.shape[-2:]
        if height != self.image_size or width != self.image_size:
            raise ValueError("spatial control dimensions must match configured image_size")

        latent = self.latent_projection(temporal_latents).reshape(
            batch, frames, self.width, 4, 4
        ).permute(0, 2, 1, 3, 4).contiguous()
        latent = self.temporal_fusion(latent).permute(0, 2, 1, 3, 4)
        latent = latent.reshape(batch * frames, self.width, 4, 4)

        # Keep fusion at the true 4x4 latent scale; resize only the controls.
        controls = spatial_controls.reshape(batch * frames, 4, height, width)
        controls = F.interpolate(controls, size=(4, 4), mode="bilinear", align_corners=False)
        controls = self.spatial_condition(controls)
        x = self.fuse(torch.cat((latent, controls), dim=1))

        # Learned stages grow 4x4 -> 8x8 -> 16x16 -> 32x32.
        x = self.up1(x)
        x = self.up2(x)
        x = self.up3(x)
        if x.shape[-2:] != (self.image_size, self.image_size):
            x = F.interpolate(
                x, size=(self.image_size, self.image_size),
                mode="bilinear", align_corners=False
            )
        rgb = self.to_rgb(x)
        return rgb.reshape(batch, frames, 3, self.image_size, self.image_size)


def temporal_consistency_loss(video: torch.Tensor) -> torch.Tensor:
    """Penalize abrupt frame-to-frame changes; zero for single-frame clips.

    This is a conservative smoothness regularizer. Prefer temporal_difference
    reconstruction when training on moving target videos so real motion is not
    incorrectly pushed toward still frames.
    """
    if video.ndim != 5 or video.shape[2] != 3:
        raise ValueError("video must have shape [B,T,3,H,W]")
    if video.shape[1] < 2:
        return video.sum() * 0.0
    return (video[:, 1:] - video[:, :-1]).abs().mean()


def temporal_difference_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Match motion changes between adjacent frames without suppressing motion."""
    if prediction.shape != target.shape or prediction.ndim != 5 or prediction.shape[2] != 3:
        raise ValueError("prediction and target must share [B,T,3,H,W] shape")
    if prediction.shape[1] < 2:
        return prediction.sum() * 0.0
    pred_delta = prediction[:, 1:] - prediction[:, :-1]
    target_delta = target[:, 1:] - target[:, :-1]
    return F.l1_loss(pred_delta, target_delta)


def spatial_gradient_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Match horizontal and vertical image gradients to preserve edges/textures."""
    if prediction.shape != target.shape or prediction.ndim != 5 or prediction.shape[2] != 3:
        raise ValueError("prediction and target must share [B,T,3,H,W] shape")
    pred_dx = prediction[..., :, 1:] - prediction[..., :, :-1]
    target_dx = target[..., :, 1:] - target[..., :, :-1]
    pred_dy = prediction[..., 1:, :] - prediction[..., :-1, :]
    target_dy = target[..., 1:, :] - target[..., :-1, :]
    return F.l1_loss(pred_dx, target_dx) + F.l1_loss(pred_dy, target_dy)


def p5b6_reconstruction_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    pixel_weight: float = 1.0,
    temporal_weight: float = 0.25,
    spatial_weight: float = 0.1,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Composite RGB reconstruction objective that explicitly preserves motion.

    The temporal term matches adjacent-frame differences to the target rather
    than minimizing motion magnitude. All terms remain differentiable.
    """
    if prediction.shape != target.shape or prediction.ndim != 5 or prediction.shape[2] != 3:
        raise ValueError("prediction and target must share [B,T,3,H,W] shape")
    weights = (pixel_weight, temporal_weight, spatial_weight)
    if any(not torch.isfinite(torch.tensor(w)).item() or w < 0 for w in weights):
        raise ValueError("loss weights must be finite and non-negative")
    pixel = F.l1_loss(prediction, target)
    temporal = temporal_difference_loss(prediction, target)
    spatial = spatial_gradient_loss(prediction, target)
    total = pixel_weight * pixel + temporal_weight * temporal + spatial_weight * spatial
    return total, {"pixel": pixel, "temporal_difference": temporal, "spatial_gradient": spatial}
