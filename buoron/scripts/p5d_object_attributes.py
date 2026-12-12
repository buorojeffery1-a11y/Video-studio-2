"""P5-D object-aligned attribute-map construction.

Pure NumPy module: no TensorFlow dependency and no training side effects.
The output appearance channels preserve the P4-C4/P4-C5 channel order.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

FIELDS = ("material_label", "shape_label", "size_label")


def _scalar_token(value) -> str:
    item = np.asarray(value)
    if item.size != 1:
        raise ValueError(f"Expected scalar category label, got shape {item.shape}")
    value = item.reshape(()).item()
    if isinstance(value, bytes):
        value = value.decode("utf-8", "strict")
    return str(value)


def build_object_attribute_maps(
    segmentation: np.ndarray,
    instances: Mapping[str, np.ndarray],
    vocabs: Mapping[str, Sequence[str]],
    selected_ids: Sequence[int],
) -> np.ndarray:
    """Return HxWxC RGB + category maps, aligned to segmentation object IDs.

    MOVi-A segmentation IDs are one-based: ID n maps to instances[n - 1].
    Each category field contributes len(vocab) known channels plus one unknown
    channel. The RGB values and category one-hots are written only within the
    matching object's pixels. Background/unselected pixels remain all-zero.
    """
    seg = np.asarray(segmentation)
    if seg.ndim != 2 or not np.issubdtype(seg.dtype, np.integer):
        raise ValueError("segmentation must be a 2-D integer ID map")
    if not isinstance(instances, Mapping):
        raise ValueError("instances must be a mapping of per-object metadata")
    if set(FIELDS) - set(instances):
        raise ValueError(f"instances must contain fields {FIELDS}")

    colors = np.asarray(instances.get("color"), dtype=np.float32)
    if colors.ndim != 2 or colors.shape[1] != 3:
        raise ValueError("color metadata must have shape (objects, 3)")
    if not np.isfinite(colors).all() or np.any(colors < -1e-4) or np.any(colors > 1.0001):
        raise ValueError("RGB colours must be finite and within [0, 1]")
    count = colors.shape[0]

    labels = {field: np.asarray(instances[field]) for field in FIELDS}
    if any(values.ndim != 1 or len(values) != count for values in labels.values()):
        raise ValueError("all category metadata must be 1-D and match color row count")
    if set(FIELDS) - set(vocabs):
        raise ValueError(f"vocabs must contain fields {FIELDS}")
    vocab_lists = {field: tuple(str(v) for v in vocabs[field]) for field in FIELDS}
    if any(len(set(values)) != len(values) for values in vocab_lists.values()):
        raise ValueError("vocabulary entries must be unique")

    ids = [int(value) for value in selected_ids]
    if len(ids) != len(set(ids)):
        raise ValueError("selected object IDs must be unique")
    if any(value <= 0 or value > count for value in ids):
        raise ValueError("selected segmentation ID has no matching instances[ID - 1] row")

    offsets = {}
    cursor = 3
    for field in FIELDS:
        offsets[field] = cursor
        cursor += len(vocab_lists[field]) + 1  # final channel is unknown

    output = np.zeros((*seg.shape, cursor), dtype=np.float32)
    for object_id in ids:
        region = seg == object_id
        if not np.any(region):
            continue
        row = object_id - 1
        output[..., :3][region] = colors[row]
        for field in FIELDS:
            token = _scalar_token(labels[field][row])
            vocab = vocab_lists[field]
            channel = vocab.index(token) if token in vocab else len(vocab)
            output[..., offsets[field] + channel][region] = 1.0
    return output


def permute_object_metadata(
    instances: Mapping[str, np.ndarray],
    object_ids: Sequence[int],
    donor_order: Sequence[int],
) -> dict[str, np.ndarray]:
    """Return copied metadata with selected object rows assigned donor rows.

    donor_order is a permutation of object_ids. Geometry and segmentation are
    deliberately not accepted here, making it harder to accidentally shuffle
    the masks together with their descriptors.
    """
    ids = [int(value) for value in object_ids]
    donors = [int(value) for value in donor_order]
    if len(ids) < 2:
        raise ValueError("at least two object IDs are required for a swap control")
    if len(ids) != len(set(ids)) or set(ids) != set(donors) or len(donors) != len(set(donors)):
        raise ValueError("donor_order must be a permutation of object_ids")
    if set(FIELDS) - set(instances) or "color" not in instances:
        raise ValueError("instances must contain color and all category fields")

    copied = {key: np.array(value, copy=True) for key, value in instances.items()}
    row_count = len(np.asarray(copied["color"]))
    if any(value <= 0 or value > row_count for value in ids):
        raise ValueError("object ID has no matching instances[ID - 1] row")
    original = {key: np.array(value, copy=True) for key, value in copied.items()}
    for recipient_id, donor_id in zip(ids, donors):
        for key in ("color", *FIELDS):
            copied[key][recipient_id - 1] = original[key][donor_id - 1]
    return copied
