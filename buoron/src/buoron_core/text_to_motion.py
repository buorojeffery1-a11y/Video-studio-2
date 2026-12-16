"""P5-B4B text-to-motion architecture prototype."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

class P5B4TextToMotion(nn.Module):
    """Token cross-attention and predicted-trajectory-conditioned video decoder.

    Input: token_ids LongTensor [B,L]. Ground-truth trajectories are never
    accepted by forward; the generator uses its own predicted trajectory.
    """
    def __init__(self, vocab_size: int, pad_token_id: int = 0, frames: int = 8,
                 image_size: int = 32, width: int = 64, heads: int = 4):
        super().__init__()
        if vocab_size < 2 or frames < 1 or image_size < 8 or width % heads:
            raise ValueError("invalid model dimensions")
        self.pad_token_id, self.frames, self.image_size = pad_token_id, frames, image_size
        self.token_embedding = nn.Embedding(vocab_size, width, padding_idx=pad_token_id)
        self.text_encoder = nn.GRU(width, width // 2, batch_first=True, bidirectional=True)
        self.frame_queries = nn.Parameter(torch.randn(1, frames, width) * 0.02)
        self.cross_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.temporal_norm = nn.LayerNorm(width)
        self.trajectory_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))
        self.condition = nn.Sequential(nn.Linear(width + 3, width), nn.SiLU(), nn.Linear(width, 4 * 4 * width))
        self.decoder = nn.Sequential(
            nn.Conv2d(width, width // 2, 3, padding=1), nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(width // 2, width // 4, 3, padding=1), nn.SiLU(),
            nn.Upsample(size=(image_size, image_size), mode="bilinear", align_corners=False),
            nn.Conv2d(width // 4, 3, 3, padding=1), nn.Sigmoid())

    def forward(self, token_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        if token_ids.ndim != 2 or token_ids.dtype != torch.long or token_ids.shape[1] < 1:
            raise ValueError("token_ids must be a non-empty LongTensor [B,L]")
        padding_mask = token_ids.eq(self.pad_token_id)
        if padding_mask.all(dim=1).any():
            raise ValueError("each prompt needs a non-padding token")
        encoded, _ = self.text_encoder(self.token_embedding(token_ids))
        queries = self.frame_queries.expand(token_ids.shape[0], -1, -1)
        attended, _ = self.cross_attention(queries, encoded, encoded,
                                           key_padding_mask=padding_mask, need_weights=False)
        temporal_text = self.temporal_norm(queries + attended)
        raw = self.trajectory_head(temporal_text)
        trajectory, visibility = torch.sigmoid(raw[..., :2]), torch.sigmoid(raw[..., 2:3])
        latent = self.condition(torch.cat((temporal_text, trajectory, visibility), dim=-1))
        latent = latent.reshape(token_ids.shape[0] * self.frames, -1, 4, 4)
        video = self.decoder(latent).reshape(token_ids.shape[0], self.frames, 3,
                                              self.image_size, self.image_size)
        return {"video": video, "trajectory": trajectory, "visibility": visibility,
                "temporal_text": temporal_text}

def masked_trajectory_loss(prediction: torch.Tensor, target: torch.Tensor,
                           valid_mask: torch.Tensor) -> torch.Tensor:
    """Masked smooth-L1 loss for normalized [B,T,2] trajectory coordinates."""
    if prediction.shape != target.shape or prediction.ndim != 3 or prediction.shape[-1] != 2:
        raise ValueError("prediction and target must match [B,T,2]")
    if valid_mask.shape == prediction.shape[:2]:
        valid_mask = valid_mask.unsqueeze(-1)
    if valid_mask.shape != prediction.shape[:2] + (1,):
        raise ValueError("valid_mask must be [B,T] or [B,T,1]")
    weights = valid_mask.to(dtype=prediction.dtype)
    if weights.sum() == 0:
        return prediction.sum() * 0.0
    errors = F.smooth_l1_loss(prediction, target, reduction="none")
    return (errors * weights).sum() / (weights.sum() * 2.0)