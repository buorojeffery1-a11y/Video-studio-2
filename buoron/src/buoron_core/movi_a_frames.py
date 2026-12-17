"""Lazy MOVi-A TFDS frame loader for P5-B4 (no training side effects)."""
from __future__ import annotations

from collections import OrderedDict

import numpy as np
import torch
from PIL import Image


class MOViAFrameLoader:
    """Load deterministic RGB frame clips from MOVi-A TFDS train/validation.

    The TFDS dataset is opened lazily on first access to each split. A bounded
    LRU cache avoids decoding the same clip repeatedly when several objects
    from one source clip are sampled. Only requested clip tensors are kept in
    memory. clip_counts must match the prefixes used for the audit report.
    """

    def __init__(
        self,
        clip_counts: dict[str, int],
        *,
        frame_count: int = 8,
        image_size: int = 32,
        data_dir: str = "gs://kubric-public/tfds",
        cache_size: int = 64,
        tfds_module=None,
    ) -> None:
        if set(clip_counts) != {"train", "validation"}:
            raise ValueError("clip_counts must define exactly train and validation")
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in clip_counts.values()):
            raise ValueError("each split clip count must be a positive integer")
        if frame_count < 1 or image_size < 8 or cache_size < 1:
            raise ValueError("frame_count, image_size, and cache_size must be positive")
        self.clip_counts = dict(clip_counts)
        self.frame_count = frame_count
        self.image_size = image_size
        self.data_dir = data_dir
        self.cache_size = cache_size
        self._tfds = tfds_module
        self._datasets = {}
        self._cache = OrderedDict()

    def _get_tfds(self):
        if self._tfds is None:
            try:
                import tensorflow_datasets as tfds
            except ImportError as exc:
                raise RuntimeError("tensorflow-datasets is required to load MOVi-A frames") from exc
            self._tfds = tfds
        return self._tfds

    def _get_dataset(self, split: str):
        if split not in self.clip_counts:
            raise ValueError("split must be 'train' or 'validation'")
        if split not in self._datasets:
            tfds = self._get_tfds()
            self._datasets[split] = tfds.load(
                "movi_a/128x128",
                split=f"{split}[:{self.clip_counts[split]}]",
                data_dir=self.data_dir,
                shuffle_files=False,
                download=False,
            )
        return self._datasets[split]

    def __call__(self, split: str, clip_index: int) -> torch.Tensor:
        if split not in self.clip_counts:
            raise ValueError("split must be 'train' or 'validation'")
        if isinstance(clip_index, bool) or not isinstance(clip_index, int):
            raise ValueError("clip_index must be an integer")
        if not 0 <= clip_index < self.clip_counts[split]:
            raise IndexError(f"{split} clip index {clip_index} is outside the configured prefix")

        key = (split, clip_index)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        dataset = self._get_dataset(split)
        tfds = self._get_tfds()
        samples = iter(tfds.as_numpy(dataset.skip(clip_index).take(1)))
        try:
            sample = next(samples)
        except StopIteration as exc:
            raise RuntimeError(f"TFDS {split} prefix ended before clip {clip_index}") from exc

        video = np.asarray(sample["video"])
        if video.ndim != 4 or video.shape[-1] != 3 or video.shape[0] < 1:
            raise ValueError(f"invalid MOVi-A RGB video shape: {video.shape}")
        if not np.isfinite(video).all():
            raise ValueError("MOVi-A video contains non-finite pixel values")

        indices = np.linspace(0, len(video) - 1, self.frame_count, dtype=np.int32)
        frames = []
        for frame_index in indices:
            image = Image.fromarray(np.asarray(video[int(frame_index)], dtype=np.uint8))
            image = image.convert("RGB").resize(
                (self.image_size, self.image_size), Image.Resampling.BILINEAR
            )
            array = np.asarray(image, dtype=np.float32) / 255.0
            frames.append(torch.from_numpy(array).permute(2, 0, 1).contiguous())
        result = torch.stack(frames).to(dtype=torch.float32)

        self._cache[key] = result
        self._cache.move_to_end(key)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return result
