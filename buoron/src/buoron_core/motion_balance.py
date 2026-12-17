"""Training-only motion-class weighting; no data loading or training."""
from collections import Counter
import math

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


def motion_class_from_caption(caption):
    if not isinstance(caption, str) or not caption.strip():
        raise ValueError("each example needs a non-empty caption")
    matches = [label for label, phrase in MOTION_PHRASES.items() if phrase in caption.lower()]
    if len(matches) != 1:
        raise ValueError("caption must contain exactly one recognized directional phrase")
    return matches[0]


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
    ordered_counts = {label: counts[label] for label in MOTION_PHRASES if label in counts}
    return weights, ordered_counts
