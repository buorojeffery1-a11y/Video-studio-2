"""Approximate decoders for packed MOVi-C/E uint16 feature images.

Depth and optical flow use per-clip metadata ranges. Normals and object
coordinates follow the documented Kubric uint16 packing conventions.
These inverses are approximate because the source values are quantized.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


def _uint16_array(raw: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(raw)
    if arr.dtype != np.uint16:
        raise TypeError(f"{name} must be uint16, got {arr.dtype}")
    return arr


def _metadata_range(value_range: Sequence[float]) -> tuple[float, float]:
    try:
        values = np.asarray(value_range, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("value_range must contain two finite numeric endpoints") from exc
    if values.size != 2:
        raise ValueError("value_range must contain exactly two endpoints")
    low, high = (float(x) for x in values.reshape(-1))
    if not np.isfinite(low) or not np.isfinite(high) or low > high:
        raise ValueError("value_range endpoints must be finite and ordered")
    return low, high


def _decode_range(raw: np.ndarray, value_range: Sequence[float], name: str) -> np.ndarray:
    arr = _uint16_array(raw, name)
    low, high = _metadata_range(value_range)
    unit = arr.astype(np.float32) / np.float32(65535.0)
    return (np.float32(low) + unit * np.float32(high - low)).astype(np.float32)


def decode_depth(raw: np.ndarray, value_range: Sequence[float]) -> np.ndarray:
    """Decode uint16 depth using the clip's metadata depth_range."""
    return _decode_range(raw, value_range, "depth")


def decode_flow(raw: np.ndarray, value_range: Sequence[float]) -> np.ndarray:
    """Decode uint16 flow using its clip range; channel order is unchanged."""
    arr = _uint16_array(raw, "flow")
    if arr.ndim < 1 or arr.shape[-1] != 2:
        raise ValueError(f"flow must have 2 channels in the last axis, got {arr.shape}")
    return _decode_range(arr, value_range, "flow")


def decode_normals(raw: np.ndarray) -> np.ndarray:
    """Approximate inverse of Kubric's signed [-1, 1] uint16 normal packing."""
    arr = _uint16_array(raw, "normals")
    if arr.ndim < 1 or arr.shape[-1] != 3:
        raise ValueError(f"normals must have 3 channels in the last axis, got {arr.shape}")
    return (arr.astype(np.float32) * np.float32(2.0 / 65535.0) - np.float32(1.0)).astype(np.float32)


def decode_object_coordinates(raw: np.ndarray) -> np.ndarray:
    """Approximate inverse of Kubric's [0, 1] uint16 object-coordinate packing."""
    arr = _uint16_array(raw, "object_coordinates")
    if arr.ndim < 1 or arr.shape[-1] != 3:
        raise ValueError(
            f"object_coordinates must have 3 channels in the last axis, got {arr.shape}"
        )
    return (arr.astype(np.float32) / np.float32(65535.0)).astype(np.float32)
