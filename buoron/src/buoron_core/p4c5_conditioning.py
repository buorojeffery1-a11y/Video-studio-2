"""Convert procedural text scenes into the frozen P4-C5 25-channel input layout.

This is a conditioning adapter only. It does not load, modify, or train a model.
The flat depth plane is an explicit synthetic placeholder, not estimated depth.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from PIL import Image, ImageDraw

from .text_scene import PALETTE, Scene, _draw_object, object_position

SIZE = 96
MAX_OBJECTS = 10
INPUT_CHANNELS = 25
MATERIAL_KNOWN = 2
SHAPE_KNOWN = 3
SIZE_KNOWN = 2


def scene_to_p4c5_clip(
    scene: Scene,
    frame_count: int = 24,
    size: int = SIZE,
) -> np.ndarray:
    """Return [T, 96, 96, 25] float32 P4-C5-style conditioning.

    Channel layout:
      0:10  per-object instance masks (prompt order, at most ten objects)
      10    normalized synthetic flat depth (0.5)
      11    depth-valid flag (1; indicates the placeholder plane is present)
      12:15 per-object RGB appearance
      15:18 material one-hot (2 known + unknown; unknown used here)
      18:22 shape one-hot (3 known + unknown; unknown used here)
      22:25 size one-hot (2 known + unknown; unknown used here)

    Category labels are not inferred from English object names. Until a
    separately validated mapping exists, the explicit unknown channel is used.
    """
    if not 1 <= frame_count <= 600:
        raise ValueError("frame_count must be between 1 and 600")
    if size != SIZE:
        raise ValueError(f"P4-C5 conditioning requires {SIZE}x{SIZE} frames")
    if not scene.objects:
        raise ValueError("scene must contain at least one object")
    if len(scene.objects) > MAX_OBJECTS:
        raise ValueError(f"P4-C5 supports at most {MAX_OBJECTS} object slots")

    clip = np.zeros((frame_count, size, size, INPUT_CHANNELS), dtype=np.float32)

    for frame_index in range(frame_count):
        segmentation = np.zeros((size, size), dtype=np.uint8)
        for slot, item in enumerate(scene.objects, start=1):
            x, y = object_position(item, frame_index, frame_count)
            mask_image = Image.new("RGB", (size, size), (0, 0, 0))
            mask_draw = ImageDraw.Draw(mask_image)
            white_item = replace(item, color="white")
            _draw_object(
                mask_draw,
                white_item,
                int(x * size),
                int(y * size),
                size,
            )
            mask = np.asarray(mask_image).max(axis=2) > 0
            # Later prompt objects are drawn in front of earlier ones.
            segmentation[mask] = slot

        frame = clip[frame_index]
        # The first ten channels are stable per-object mask slots.
        for slot, item in enumerate(scene.objects):
            region = segmentation == (slot + 1)
            if not np.any(region):
                continue
            frame[..., slot][region] = 1.0
            rgb = np.asarray(PALETTE[item.color], dtype=np.float32) / 255.0
            frame[..., 12:15][region] = rgb

            # Unknown-category channels are deliberately explicit. We do not
            # guess MOVi-A training vocabulary labels from prompt nouns.
            frame[..., 17][region] = 1.0  # material: 2 known + unknown
            frame[..., 21][region] = 1.0  # shape: 3 known + unknown
            frame[..., 24][region] = 1.0  # size: 2 known + unknown

        # Synthetic flat-depth placeholder. This preserves the expected
        # channel range but is not a substitute for real scene depth.
        frame[..., 10] = 0.5
        frame[..., 11] = 1.0

    if clip.shape != (frame_count, SIZE, SIZE, INPUT_CHANNELS):
        raise AssertionError("unexpected P4-C5 conditioning tensor shape")
    if not np.isfinite(clip).all() or clip.min() < 0.0 or clip.max() > 1.0:
        raise AssertionError("conditioning values must be finite and within [0, 1]")
    return clip
