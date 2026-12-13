"""Shape and integrity contract for a future variable-object scene model.

This module deliberately contains no neural network, optimizer, or training code.
"""
from __future__ import annotations
from typing import Sequence
import numpy as np


def pack_object_batch(object_features: Sequence[np.ndarray], *, pad_value: float = 0.0):
    """Pad [N_i,F] object-feature matrices to this batch's maximum N.

    The object dimension is data-dependent, never capped at a global slot count.
    Returns (features[B,Nmax,F], valid_mask[B,Nmax], counts[B]).
    A True mask entry means a real object; padding is always False.
    """
    if not object_features:
        raise ValueError("at least one scene is required")
    matrices = []
    feature_width = None
    counts = []
    for index, value in enumerate(object_features):
        arr = np.asarray(value)
        if arr.ndim != 2:
            raise ValueError(f"scene {index} object features must have shape [N,F]")
        if arr.dtype.kind not in "iuf":
            raise ValueError(f"scene {index} object features must be numeric")
        if not np.isfinite(arr).all():
            raise ValueError(f"scene {index} object features contain non-finite values")
        if feature_width is None:
            feature_width = int(arr.shape[1])
        elif arr.shape[1] != feature_width:
            raise ValueError("all scenes must use the same feature width")
        matrices.append(arr.astype(np.float32, copy=False))
        counts.append(int(arr.shape[0]))
    max_objects = max(counts, default=0)
    batch = np.full((len(matrices), max_objects, feature_width or 0),
                    np.float32(pad_value), dtype=np.float32)
    mask = np.zeros((len(matrices), max_objects), dtype=np.bool_)
    for i, (arr, count) in enumerate(zip(matrices, counts)):
        if count:
            batch[i, :count] = arr
            mask[i, :count] = True
    return batch, mask, np.asarray(counts, dtype=np.int64)


def validate_segmentation_ids(segmentation: np.ndarray, object_count: int):
    """Validate background=0 and object IDs in 1..N; never renumber IDs.

    Accepts [T,H,W] or [T,H,W,1]. Objects fully occluded in a frame (or
    absent from all visible pixels) are not removed from the metadata table.
    Returns the sorted IDs actually visible in the segmentation tensor.
    """
    if object_count < 0:
        raise ValueError("object_count cannot be negative")
    seg = np.asarray(segmentation)
    if seg.ndim == 4 and seg.shape[-1] == 1:
        seg = seg[..., 0]
    if seg.ndim != 3:
        raise ValueError("segmentation must have shape [T,H,W] or [T,H,W,1]")
    if not np.issubdtype(seg.dtype, np.integer):
        raise ValueError("segmentation IDs must have an integer dtype")
    ids = np.unique(seg).astype(np.int64)
    if ids.size and (ids.min() < 0 or ids.max() > object_count):
        raise ValueError(f"segmentation IDs must be within 0..{object_count}")
    return ids
