"""Training-only motion-class weighting; no data loading or training."""
from collections import Counter
import math
import re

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
    """Return deterministic capped inverse-square-root weights and class counts.

    Input examples must be training examples. Validation data must not be
    reweighted. Weights have mean 1.0 and do not duplicate examples.
    """
    if not examples:
        raise ValueError("examples must not be empty")
    if not math.isfinite(max_weight) or max_weight < 1.0:
        raise ValueError("max_weight must be finite and at least 1.0")

    labels = [motion_class_from_caption(item.get("caption")) for item in examples]
    counts = Counter(labels)
    largest = max(counts.values())
    raw = [min(max_weight, math.sqrt(largest / counts[label])) for label in labels]
    mean = sum(raw) / len(raw)
    weights = [value / mean for value in raw]
    ordered_counts = {
        label: counts[label]
        for label in (
            "right", "left", "up", "down",
            "up_left", "up_right", "down_left", "down_right",
        )
        if label in counts
    }
    return weights, ordered_counts
