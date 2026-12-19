"""Training-only motion-class weighting and sampling; no data loading or training."""
from collections import Counter
import math
import re

from torch.utils.data import WeightedRandomSampler


MOTION_PHRASES = {
    "right": "moves right in the image",
    "left": "moves left in the image",
    "up": "moves upward in the image",
    "down": "moves downward in the image",
    "up_left": "moves diagonally up and left in the image",
    "up_right": "moves diagonally up and right in the image",
    "down_left": "moves diagonally down and left in the image",
    "down_right": "moves diagonally down and right in the image",
}

SUPPORTED_MOTION_LABELS = frozenset((*MOTION_PHRASES.keys(), "stationary"))

_DIRECTION_PATTERN = re.compile(
    r"moves\s+(?:(diagonally)\s+)?"
    r"(up|down|left|right)"
    r"(?:ward)?"
    r"(?:\s+and\s+(up|down|left|right))?",
    re.IGNORECASE,
)

_DIAGONAL_LABELS = {
    ("up", "left"): "up_left",
    ("up", "right"): "up_right",
    ("down", "left"): "down_left",
    ("down", "right"): "down_right",
}


def motion_class_from_caption(caption):
    """Extract exactly one directional movement clause from a grounded caption."""
    if not isinstance(caption, str) or not caption.strip():
        raise ValueError("each example needs a non-empty caption")

    matches = list(_DIRECTION_PATTERN.finditer(caption.lower()))
    if len(matches) != 1:
        raise ValueError("caption must contain exactly one directional movement clause")

    diagonal_word, first, second = matches[0].groups()
    if second is not None:
        label = _DIAGONAL_LABELS.get((first, second))
        if label is None:
            raise ValueError("caption contains an unsupported diagonal direction")
        return label

    if diagonal_word:
        raise ValueError("diagonal direction must specify both axes")
    return first


def compute_motion_sampling_weights(examples, max_weight=4.0):
    """Return mean-one, capped inverse-square-root weights and ordered class counts.

    Every record must explicitly belong to the training split. Validation and
    test records are rejected so they cannot accidentally influence sampling.
    Prefer trajectory-derived motion_label metadata when present because an
    augmented caption may intentionally contain multiple equivalent phrasings.
    Weights do not duplicate or modify stored examples.
    """
    if not examples:
        raise ValueError("examples must not be empty")
    if not math.isfinite(max_weight) or max_weight < 1.0:
        raise ValueError("max_weight must be finite and at least 1.0")

    for item in examples:
        if item.get("split") != "train":
            raise ValueError("motion sampling weights may only be computed for training examples")

    labels = []
    for item in examples:
        explicit_label = item.get("motion_label")
        if explicit_label is not None:
            if explicit_label not in SUPPORTED_MOTION_LABELS:
                raise ValueError(f"unsupported explicit motion label: {explicit_label!r}")
            labels.append(explicit_label)
        else:
            labels.append(motion_class_from_caption(item.get("caption")))
    counts = Counter(labels)
    largest = max(counts.values())
    raw = [min(max_weight, math.sqrt(largest / counts[label])) for label in labels]
    mean = sum(raw) / len(raw)
    weights = [value / mean for value in raw]
    ordered_counts = {
        label: counts[label]
        for label in (
            "right", "left", "up", "down",
            "up_left", "up_right", "down_left", "down_right", "stationary",
        )
        if label in counts
    }
    return weights, ordered_counts


def build_motion_weighted_sampler(
    examples,
    max_weight=4.0,
    num_samples=None,
    generator=None,
):
    """Build a PyTorch replacement sampler for training examples only.

    The underlying dataset remains unchanged. Replacement sampling can draw a
    rare-direction example more than once in an epoch; this is sampling, not
    physical dataset duplication. The caller passes the returned sampler to
    its training DataLoader. Do not use it for validation or test loaders.
    """
    weights, counts = compute_motion_sampling_weights(examples, max_weight=max_weight)
    if num_samples is None:
        num_samples = len(examples)
    if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples < 1:
        raise ValueError("num_samples must be a positive integer")

    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=num_samples,
        replacement=True,
        generator=generator,
    )
    return sampler, counts
