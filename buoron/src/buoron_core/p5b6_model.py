"""P5-B6 text-to-video architecture combining P5-B4 controls and latent appearance."""
from __future__ import annotations

import torch
from torch import nn

from buoron_core.text_to_motion import P5B4TextToMotion
from buoron_core.p5b6_appearance import P5B6AppearanceDecoder


class P5B6TextToVideo(nn.Module):
    """Research model: P5-B4 text/motion backbone plus learned appearance decoder.

    A P5-B4 checkpoint can initialise the backbone. The P5-B6 appearance
    decoder starts newly initialised and must be trained before useful output
    quality can be expected.
    """
    def __init__(self, *, backbone_config: dict, image_size: int = 64) -> None:
        super().__init__()
        self.backbone = P5B4TextToMotion(**backbone_config)
        self.appearance = P5B6AppearanceDecoder(
            width=self.backbone.width, image_size=image_size
        )
        self.image_size = image_size

    def forward(self, token_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        controls = self.backbone(token_ids)
        spatial = self.backbone._spatial_condition(
            controls["trajectory"], controls["visibility"],
            self.image_size, self.image_size,
        )
        video = self.appearance(controls["temporal_text"], spatial)
        return {
            "video": video,
            "trajectory": controls["trajectory"],
            "visibility": controls["visibility"],
            "temporal_latents": controls["temporal_text"],
        }

    def load_p5b4_backbone(self, state_dict: dict[str, torch.Tensor], *, strict: bool = True) -> None:
        """Load only the compatible P5-B4 backbone weights."""
        self.backbone.load_state_dict(state_dict, strict=strict)
