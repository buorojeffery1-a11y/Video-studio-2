"""Leakage-safe motion-language caption augmentation for P5 research pilots.

Only training-split captions are augmented. Direction labels are derived from
that same track's normalized centroid path; validation records are preserved
byte-for-byte at the Python object level.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

# A conservative normalized displacement threshold avoids labeling tiny jitter
# as intentional motion. Coordinates use x rightward and y downward.
MOTION_THRESHOLD = 0.06

_TEMPLATES = {
    "left": ("The object moves left.", "The subject travels toward the left."),
    "right": ("The object moves right.", "The subject travels toward the right."),
    "up": ("The object moves up.", "The subject travels upward."),
    "down": ("The object moves down.", "The subject travels downward."),
    "up_left": ("The object moves up and left.", "The subject travels diagonally toward the upper left."),
    "up_right": ("The object moves up and right.", "The subject travels diagonally toward the upper right."),
    "down_left": ("The object moves down and left.", "The subject travels diagonally toward the lower left."),
    "down_right": ("The object moves down and right.", "The subject travels diagonally toward the lower right."),
    "stationary": ("The object remains nearly still.", "The subject stays in almost the same position."),
}


def classify_track_motion(path: list[list[float] | None], threshold: float = MOTION_THRESHOLD) -> str:
    """Classify coarse net direction using first/last visible normalized points."""
    if not isinstance(path, list) or len(path) < 2:
        raise ValueError("centroid path must contain at least two entries")
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    points = []
    for point in path:
        if point is None:
            continue
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError("each visible centroid must be an x/y pair")
        x, y = float(point[0]), float(point[1])
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError("centroid coordinates must be normalized to [0, 1]")
        points.append((x, y))
    if len(points) < 2:
        raise ValueError("at least two visible centroids are required")

    dx = points[-1][0] - points[0][0]
    dy = points[-1][1] - points[0][1]
    horizontal = abs(dx) >= threshold
    vertical = abs(dy) >= threshold
    if not horizontal and not vertical:
        return "stationary"
    if horizontal and vertical:
        vertical_word = "up" if dy < 0 else "down"
        horizontal_word = "left" if dx < 0 else "right"
        return f"{vertical_word}_{horizontal_word}"
    if horizontal:
        return "right" if dx > 0 else "left"
    return "down" if dy > 0 else "up"


def augment_training_captions(report: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a copied audit report with one trajectory-grounded caption per train track.

    The official validation section is not edited or used to choose templates.
    """
    if not isinstance(report, dict):
        raise ValueError("audit report must be a dictionary")
    safeguards = report.get("safeguards", {})
    if safeguards.get("tfds_test_split_accessed") is not False:
        raise ValueError("audit report must confirm TFDS test-split isolation")
    if "test" in report or "test_split" in report:
        raise ValueError("test-split content must not be present")

    source_train = report.get("train", {}).get("track_examples")
    source_validation = report.get("official_validation", {}).get("track_examples")
    if not isinstance(source_train, list) or not source_train:
        raise ValueError("audit report must contain training track examples")
    if not isinstance(source_validation, list):
        raise ValueError("audit report must contain official validation track examples")
    if len(source_train) != report["train"].get("captioned_object_tracks"):
        raise ValueError("training track count does not match audit summary")
    if len(source_validation) != report["official_validation"].get("captioned_object_tracks"):
        raise ValueError("validation track count does not match audit summary")
    if any(item.get("split") != "train" for item in source_train):
        raise ValueError("train section contains a non-training record")
    if any(item.get("split") != "validation" for item in source_validation):
        raise ValueError("validation section contains a non-validation record")

    augmented = deepcopy(report)
    counts: dict[str, int] = {}
    for record in augmented["train"]["track_examples"]:
        caption = record.get("caption")
        path = record.get("centroid_path_normalized")
        if not isinstance(caption, str) or not caption.strip():
            raise ValueError("every training track needs a non-empty caption")
        if not isinstance(path, list):
            raise ValueError("every training track needs a centroid path")
        label = classify_track_motion(path)
        templates = _TEMPLATES[label]
        selector = (int(record.get("clip_index", 0)) + int(record.get("object_id", 0))) % len(templates)
        movement_text = templates[selector]
        record["caption"] = f"{caption.rstrip().rstrip('.')} . {movement_text}".replace(" .", ".")
        record["motion_label"] = label
        counts[label] = counts.get(label, 0) + 1

    # Validation records are deliberately untouched.
    summary = {
        "augmentation": "trajectory-grounded-motion-caption-v1",
        "training_records_augmented": len(augmented["train"]["track_examples"]),
        "validation_records_augmented": 0,
        "motion_label_counts": dict(sorted(counts.items())),
        "threshold": MOTION_THRESHOLD,
        "tfds_test_split_accessed": False,
    }
    return augmented, summary
