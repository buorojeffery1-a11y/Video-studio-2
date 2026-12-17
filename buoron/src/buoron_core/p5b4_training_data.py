"""Split-safe PyTorch data pipeline for P5-B4 research experiments.

Consumes adapted track examples and a caller-supplied frame loader. It does not
download datasets, read credentials, or start training.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
import math

import torch
from torch.utils.data import DataLoader, Dataset, SequentialSampler

from buoron_core.motion_balance import build_motion_weighted_sampler

FrameLoader = Callable[[str, int], torch.Tensor]


class P5B4VideoDataset(Dataset):
    """Pair one captioned object track with its source clip frames.

    frame_loader(split, clip_index) must return float frames shaped
    [T, 3, H, W], RGB, finite, and normalized to [0, 1].
    """
    def __init__(self, examples: Sequence[dict], frame_loader: FrameLoader, split: str) -> None:
        if split not in ("train", "validation"):
            raise ValueError("split must be 'train' or 'validation'")
        if not examples:
            raise ValueError("examples must not be empty")
        if not callable(frame_loader):
            raise ValueError("frame_loader must be callable")
        for item in examples:
            if item.get("split") != split:
                raise ValueError("dataset examples must all belong to the requested split")
            if "clip_index" not in item or "object_id" not in item:
                raise ValueError("each example needs clip_index and object_id")
            if not item.get("caption") or not item.get("token_ids"):
                raise ValueError("each example needs a caption and token IDs")
            if len(item.get("trajectory", [])) < 1:
                raise ValueError("each example needs trajectory targets")
            if len(item.get("trajectory", [])) != len(item.get("visibility", [])):
                raise ValueError("trajectory and visibility lengths must match")
        self.examples = list(examples)
        self.frame_loader = frame_loader
        self.split = split

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict:
        item = self.examples[index]
        frames = self.frame_loader(self.split, int(item["clip_index"]))
        if not isinstance(frames, torch.Tensor) or frames.ndim != 4:
            raise ValueError("frame_loader must return a Tensor shaped [T, 3, H, W]")
        if frames.shape[0] != len(item["trajectory"]) or frames.shape[1] != 3:
            raise ValueError("frame tensor must match trajectory frame count and have 3 RGB channels")
        if frames.shape[2] < 1 or frames.shape[3] < 1:
            raise ValueError("frame height and width must be positive")
        if not frames.is_floating_point() or not torch.isfinite(frames).all():
            raise ValueError("frames must contain finite floating-point values")
        if torch.any(frames < 0) or torch.any(frames > 1):
            raise ValueError("frames must be normalized to [0, 1]")
        return {
            "split": self.split,
            "clip_index": int(item["clip_index"]),
            "object_id": int(item["object_id"]),
            "caption": item["caption"],
            "token_ids": torch.tensor(item["token_ids"], dtype=torch.long),
            "video_target": frames.to(dtype=torch.float32),
            "trajectory_target": torch.tensor(item["trajectory"], dtype=torch.float32),
            "visibility_target": torch.tensor(item["visibility"], dtype=torch.float32).unsqueeze(-1),
        }


def collate_p5b4_video_batch(batch: Sequence[dict]) -> dict[str, torch.Tensor]:
    """Right-pad captions and stack video, trajectory, and visibility targets."""
    if not batch:
        raise ValueError("cannot collate an empty batch")
    if len({item["split"] for item in batch}) != 1:
        raise ValueError("a batch cannot mix dataset splits")
    frame_shape = tuple(batch[0]["video_target"].shape)
    trajectory_shape = tuple(batch[0]["trajectory_target"].shape)
    for item in batch:
        if tuple(item["video_target"].shape) != frame_shape:
            raise ValueError("all clips in a batch must have identical frame dimensions")
        if tuple(item["trajectory_target"].shape) != trajectory_shape:
            raise ValueError("all trajectories in a batch must have identical dimensions")
    max_tokens = max(item["token_ids"].numel() for item in batch)
    if max_tokens < 1:
        raise ValueError("token sequences cannot be empty")
    token_ids = torch.zeros((len(batch), max_tokens), dtype=torch.long)
    for i, item in enumerate(batch):
        ids = item["token_ids"]
        if ids.ndim != 1 or torch.any(ids <= 0):
            raise ValueError("token IDs must be positive one-dimensional sequences")
        token_ids[i, :ids.numel()] = ids
    return {
        "token_ids": token_ids,
        "video_target": torch.stack([item["video_target"] for item in batch]),
        "trajectory_target": torch.stack([item["trajectory_target"] for item in batch]),
        "visibility_target": torch.stack([item["visibility_target"] for item in batch]),
    }


def build_p5b4_dataloader(
    dataset: P5B4VideoDataset,
    batch_size: int,
    *,
    weighted_training: bool = True,
    max_motion_weight: float = 4.0,
    num_workers: int = 0,
    generator: torch.Generator | None = None,
) -> DataLoader:
    """Use weighted replacement sampling for train and sequential validation."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if isinstance(num_workers, bool) or not isinstance(num_workers, int) or num_workers < 0:
        raise ValueError("num_workers must be a non-negative integer")
    if not math.isfinite(max_motion_weight) or max_motion_weight < 1.0:
        raise ValueError("max_motion_weight must be finite and at least 1.0")
    sampler = None
    shuffle = False
    if dataset.split == "train":
        if weighted_training:
            sampler, _ = build_motion_weighted_sampler(
                dataset.examples, max_weight=max_motion_weight, generator=generator
            )
        else:
            shuffle = True
    else:
        sampler = SequentialSampler(dataset)
    return DataLoader(
        dataset, batch_size=batch_size, sampler=sampler,
        shuffle=shuffle if sampler is None else False,
        num_workers=num_workers, collate_fn=collate_p5b4_video_batch,
        generator=generator,
    )
