"""P5-D data-pipeline adapter for object-aligned attribute controls.

This module composes the existing P4-B geometry/depth frames with P5-D
per-object attribute maps. It does not load a model, download data, or train.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

try:
    from .p5d_object_attributes import (
        FIELDS,
        build_object_attribute_maps,
        permute_object_metadata,
    )
except ImportError:
    # Also support loading this research helper directly by file path, matching
    # the importlib-based pattern used by the existing P4/P5 research scripts.
    import importlib.util

    _helper_path = Path(__file__).with_name("p5d_object_attributes.py")
    _helper_spec = importlib.util.spec_from_file_location(
        "p5d_object_attributes", _helper_path
    )
    if _helper_spec is None or _helper_spec.loader is None:
        raise ImportError(f"Cannot load P5-D attribute helper at {_helper_path}")
    _helper_module = importlib.util.module_from_spec(_helper_spec)
    _helper_spec.loader.exec_module(_helper_module)
    FIELDS = _helper_module.FIELDS
    build_object_attribute_maps = _helper_module.build_object_attribute_maps
    permute_object_metadata = _helper_module.permute_object_metadata

GEOMETRY_CHANNELS = 12
RGB_CHANNELS = 3


def _selected_object_ids(masks: Sequence[np.ndarray], max_objects: int) -> list[int]:
    if not masks:
        raise ValueError("at least one segmentation frame is required")
    flattened = [np.asarray(mask).reshape(-1) for mask in masks]
    ids, counts = np.unique(np.concatenate(flattened), return_counts=True)
    visible = [
        (int(object_id), int(count))
        for object_id, count in zip(ids, counts)
        if int(object_id) != 0
    ]
    return [
        object_id
        for object_id, _ in sorted(visible, key=lambda pair: (-pair[1], pair[0]))[
            : int(max_objects)
        ]
    ]


def compose_p5d_clip(
    geometry_frames: Sequence[np.ndarray],
    segmentation_frames: Sequence[np.ndarray],
    instances: Mapping[str, np.ndarray],
    vocabs: Mapping[str, Sequence[str]],
    selected_ids: Sequence[int],
    *,
    attribute_mode: str = "correct",
    donor_order: Sequence[int] | None = None,
) -> list[np.ndarray]:
    """Compose 12 geometry/depth + object-aligned appearance maps per frame.

    attribute_mode:
      - correct: use each object's own metadata.
      - swapped: assign metadata from donor_order to the fixed object masks.
      - zero: zero all 13 appearance channels (OOD ablation for P4-C5).

    The geometry and segmentation inputs are never modified.
    """
    if attribute_mode not in {"correct", "swapped", "zero"}:
        raise ValueError("attribute_mode must be correct, swapped, or zero")
    if len(geometry_frames) != len(segmentation_frames) or not geometry_frames:
        raise ValueError("geometry and segmentation frame counts must match and be nonzero")

    metadata = instances
    if attribute_mode == "swapped":
        if donor_order is None:
            raise ValueError("swapped mode requires an explicit donor_order")
        metadata = permute_object_metadata(instances, selected_ids, donor_order)
    elif donor_order is not None:
        raise ValueError("donor_order is only valid in swapped mode")

    expected_appearance_channels = RGB_CHANNELS + sum(
        len(vocabs[field]) + 1 for field in FIELDS
    )
    outputs = []
    for index, (geometry, segmentation) in enumerate(
        zip(geometry_frames, segmentation_frames)
    ):
        geometry = np.asarray(geometry, dtype=np.float32)
        segmentation = np.asarray(segmentation)
        if geometry.ndim != 3 or geometry.shape[-1] != GEOMETRY_CHANNELS:
            raise ValueError(
                f"frame {index}: expected {GEOMETRY_CHANNELS} geometry channels, "
                f"got {geometry.shape}"
            )
        if segmentation.shape != geometry.shape[:2]:
            raise ValueError(f"frame {index}: segmentation/geometry spatial sizes differ")

        appearance = build_object_attribute_maps(
            segmentation, metadata, vocabs, selected_ids
        )
        if appearance.shape[-1] != expected_appearance_channels:
            raise ValueError("P5-D appearance channel count does not match vocabulary")
        if attribute_mode == "zero":
            appearance.fill(0.0)

        outputs.append(
            np.concatenate((geometry, appearance), axis=-1).astype(
                np.float32, copy=False
            )
        )

    expected_total = GEOMETRY_CHANNELS + expected_appearance_channels
    if any(frame.shape[-1] != expected_total for frame in outputs):
        raise AssertionError("P5-D composed input has an unexpected channel count")
    return outputs


def prepare_p5d_clip(
    sample: Mapping,
    original_prepare: Callable,
    resize_mask: Callable,
    max_objects: int,
    vocabs: Mapping[str, Sequence[str]],
    *,
    attribute_mode: str = "correct",
    donor_order: Sequence[int] | None = None,
):
    """Adapt the original P4-B prepare_clip function to P5-D object controls.

    Returns (composed_inputs, targets, object_count, truncated_count), preserving
    the P4-B/P4-C4 dataset interface while allowing object-level controls.
    """
    geometry_frames, targets, object_count, truncated_count = original_prepare(sample)
    raw = np.asarray(sample["segmentations"])
    if raw.ndim == 4 and raw.shape[-1] == 1:
        raw = raw[..., 0]
    if raw.ndim != 3:
        raise ValueError(f"expected T x H x W segmentations, got {raw.shape}")
    masks = [np.asarray(resize_mask(frame)) for frame in raw]
    selected_ids = _selected_object_ids(masks, max_objects)
    instances = sample.get("instances", {})
    composed = compose_p5d_clip(
        geometry_frames,
        masks,
        instances,
        vocabs,
        selected_ids,
        attribute_mode=attribute_mode,
        donor_order=donor_order,
    )
    if len(composed) != len(targets):
        raise ValueError("prepared input frame count does not match target frame count")
    return composed, targets, object_count, truncated_count
