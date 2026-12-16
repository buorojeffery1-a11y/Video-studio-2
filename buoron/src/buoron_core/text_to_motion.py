"""P5-B4D text-to-motion architecture prototype (research only)."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.nn import functional as F


class P5B4TextToMotion(nn.Module):
    """Text-conditioned short video generator with explicit spatial/temporal hints.

    Inference accepts token IDs only. Ground-truth tracks are targets for a
    future training loss and are never passed into this forward method.
    """

    def __init__(
        self,
        vocab_size: int,
        pad_token_id: int = 0,
        frames: int = 8,
        image_size: int = 32,
        width: int = 64,
        heads: int = 4,
    ):
        super().__init__()
        if (
            vocab_size < 2 or frames < 1 or image_size < 8
            or width < 4 or width % 2 != 0 or width % heads != 0
            or width // 4 < 1
        ):
            raise ValueError("invalid model dimensions")
        if not 0 <= pad_token_id < vocab_size:
            raise ValueError("pad_token_id must be inside the vocabulary")

        self.pad_token_id = pad_token_id
        self.frames = frames
        self.image_size = image_size
        self.width = width
        self.token_embedding = nn.Embedding(
            vocab_size, width, padding_idx=pad_token_id
        )
        self.text_encoder = nn.GRU(
            width, width // 2, batch_first=True, bidirectional=True
        )
        self.frame_queries = nn.Parameter(torch.randn(1, frames, width) * 0.02)
        self.cross_attention = nn.MultiheadAttention(
            width, heads, batch_first=True
        )
        self.temporal_norm = nn.LayerNorm(width)
        self.trajectory_head = nn.Sequential(
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3)
        )

        self.latent_projection = nn.Linear(width * 4, width)
        self.temporal_mixer = nn.Conv3d(
            width, width, kernel_size=(3, 1, 1), padding=(1, 0, 0)
        )
        self.spatial_fusion = nn.Sequential(
            nn.Conv2d(width + 4, width, kernel_size=1),
            nn.SiLU(),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(width, width // 2, 3, padding=1),
            nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(width // 2, width // 4, 3, padding=1),
            nn.SiLU(),
            nn.Upsample(
                size=(image_size, image_size),
                mode="bilinear",
                align_corners=False,
            ),
            nn.Conv2d(width // 4, 3, 3, padding=1),
            nn.Sigmoid(),
        )

    @staticmethod
    def _spatial_condition(
        trajectory: torch.Tensor,
        visibility: torch.Tensor,
        height: int,
        width: int,
        sigma: float = 0.12,
    ) -> torch.Tensor:
        """Return [B,T,4,H,W]: x/y grids, trajectory heatmap, visibility."""
        if trajectory.ndim != 3 or trajectory.shape[-1] != 2:
            raise ValueError("trajectory must have shape [B,T,2]")
        if visibility.shape != trajectory.shape[:2] + (1,):
            raise ValueError("visibility must have shape [B,T,1]")
        axis_x = torch.linspace(
            0, 1, width, device=trajectory.device, dtype=trajectory.dtype
        )
        axis_y = torch.linspace(
            0, 1, height, device=trajectory.device, dtype=trajectory.dtype
        )
        grid_y, grid_x = torch.meshgrid(axis_y, axis_x, indexing="ij")
        dx = grid_x[None, None] - trajectory[..., 0, None, None]
        dy = grid_y[None, None] - trajectory[..., 1, None, None]
        heatmap = torch.exp(-(dx.square() + dy.square()) / (2 * sigma * sigma))
        heatmap = heatmap * visibility[..., 0, None, None]
        batch, frames = trajectory.shape[:2]
        x_map = grid_x.expand(batch, frames, -1, -1)
        y_map = grid_y.expand(batch, frames, -1, -1)
        vis_map = visibility[..., 0, None, None].expand(batch, frames, height, width)
        return torch.stack((x_map, y_map, heatmap, vis_map), dim=2)

    def forward(self, token_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        if (
            token_ids.ndim != 2
            or token_ids.dtype != torch.long
            or token_ids.shape[1] < 1
        ):
            raise ValueError("token_ids must be a non-empty LongTensor [B,L]")
        padding_mask = token_ids.eq(self.pad_token_id)
        if padding_mask.all(dim=1).any():
            raise ValueError("each prompt needs a non-padding token")
        # The packed GRU below assumes right padding. Reject interior padding
        # instead of silently changing token order or allowing contamination.
        if (padding_mask[:, :-1] & ~padding_mask[:, 1:]).any():
            raise ValueError("token sequences must use right padding only")

        lengths = (~padding_mask).sum(dim=1)
        embedded = self.token_embedding(token_ids)
        packed = pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_encoded, _ = self.text_encoder(packed)
        encoded, _ = pad_packed_sequence(
            packed_encoded, batch_first=True, total_length=token_ids.shape[1]
        )

        queries = self.frame_queries.expand(token_ids.shape[0], -1, -1)
        attended, _ = self.cross_attention(
            queries, encoded, encoded,
            key_padding_mask=padding_mask,
            need_weights=False,
        )
        temporal_text = self.temporal_norm(queries + attended)
        raw = self.trajectory_head(temporal_text)
        trajectory = torch.sigmoid(raw[..., :2])
        visibility = torch.sigmoid(raw[..., 2:3])

        batch = token_ids.shape[0]
        latent = self.latent_projection(
            temporal_text.reshape(batch, self.frames, 4, 4, self.width)
            .reshape(batch, self.frames, 4, 4 * self.width)
        )
        latent = latent.permute(0, 4, 1, 2, 3).contiguous()
        latent = F.silu(self.temporal_mixer(latent))
        latent = latent.permute(0, 2, 1, 3, 4).reshape(
            batch * self.frames, self.width, 4, 4
        )

        spatial = self._spatial_condition(
            trajectory, visibility, self.image_size, self.image_size
        ).reshape(batch * self.frames, 4, self.image_size, self.image_size)
        spatial_features = F.interpolate(
            latent, size=(self.image_size, self.image_size),
            mode="bilinear", align_corners=False,
        )
        decoded = self.decoder(self.spatial_fusion(
            torch.cat((spatial_features, spatial), dim=1)
        ))
        video = decoded.reshape(
            batch, self.frames, 3, self.image_size, self.image_size
        )
        return {
            "video": video,
            "trajectory": trajectory,
            "visibility": visibility,
            "temporal_text": temporal_text,
        }


def masked_trajectory_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Masked smooth-L1 loss for normalized [B,T,2] trajectory targets."""
    if prediction.shape != target.shape or prediction.ndim != 3 or prediction.shape[-1] != 2:
        raise ValueError("prediction and target must match [B,T,2]")
    if valid_mask.shape == prediction.shape[:2] + (1,):
        valid_mask = valid_mask.squeeze(-1)
    if valid_mask.shape != prediction.shape[:2]:
        raise ValueError("valid_mask must be [B,T] or [B,T,1]")
    weights = valid_mask.to(dtype=prediction.dtype)
    if weights.sum() == 0:
        return prediction.sum() * 0.0
    errors = F.smooth_l1_loss(prediction, target, reduction="none")
    return (errors * weights.unsqueeze(-1)).sum() / (weights.sum() * 2.0)
