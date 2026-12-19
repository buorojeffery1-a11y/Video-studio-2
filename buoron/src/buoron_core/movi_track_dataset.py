"""Pure MOVi track-to-supervision adapter for P5-B4E (no dataset loading)."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch


def _resample_track(path: Sequence[Sequence[float] | None], frame_count: int):
    """Linearly resample normalized centroids; mark gaps as unobserved."""
    if frame_count < 1:
        raise ValueError("frame_count must be positive")
    if len(path) < 1:
        raise ValueError("centroid path cannot be empty")
    points: list[tuple[float, float] | None] = []
    for point in path:
        if point is None:
            points.append(None)
            continue
        if len(point) != 2:
            raise ValueError("each centroid must contain normalized x and y")
        x, y = float(point[0]), float(point[1])
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError("centroid coordinates must be normalized to [0, 1]")
        points.append((x, y))

    coords: list[list[float]] = []
    valid: list[bool] = []
    source_last = len(points) - 1
    for out_index in range(frame_count):
        position = 0.0 if frame_count == 1 else out_index * source_last / (frame_count - 1)
        lo = int(position)
        fraction = position - lo
        hi = min(lo + 1, source_last)
        a, b = points[lo], points[hi]
        # At an exact source-frame position, only that frame must be visible.
        # For a fractional position, both interpolation endpoints must exist.
        if a is None or (fraction > 1e-8 and b is None):
            coords.append([0.0, 0.0])
            valid.append(False)
        elif fraction <= 1e-8:
            coords.append([a[0], a[1]])
            valid.append(True)
        else:
            coords.append([
                a[0] * (1.0 - fraction) + b[0] * fraction,
                a[1] * (1.0 - fraction) + b[1] * fraction,
            ])
            valid.append(True)
    return coords, valid


def build_track_examples(
    clip_rows: Sequence[dict[str, Any]],
    tokenizer: Callable[[str], Sequence[int]],
    frame_count: int = 8,
) -> list[dict[str, Any]]:
    """Create one text/trajectory example per audited captioned object track.

    Input is the clip-row structure produced by the P5-B4A2 track audit.
    This function does not load TFDS or read/write files.
    """
    if frame_count < 1:
        raise ValueError("frame_count must be positive")
    examples: list[dict[str, Any]] = []
    for row in clip_rows:
        for track in row.get("objects", []):
            caption = track.get("caption")
            path = track.get("centroid_path_normalized")
            if not caption or path is None:
                continue
            token_ids = [int(value) for value in tokenizer(caption)]
            if not token_ids:
                raise ValueError("tokenizer returned an empty sequence")
            if any(value <= 0 for value in token_ids):
                raise ValueError("token IDs must be positive; zero is reserved for padding")
            trajectory, visibility = _resample_track(path, frame_count)
            if sum(visibility) < 2:
                continue
            examples.append({
                "split": row["split"],
                "clip_index": int(row["clip_index"]),
                "object_id": int(track["object_id"]),
                "caption": caption,
                **({"motion_label": track["motion_label"]} if "motion_label" in track else {}),
                "token_ids": token_ids,
                "trajectory": trajectory,
                "visibility": visibility,
            })
    return examples


def build_track_examples_from_audit_report(
    report: dict[str, Any],
    tokenizer: Callable[[str], Sequence[int]],
    frame_count: int = 8,
) -> list[dict[str, Any]]:
    """Adapt the complete P5-B4A2 JSON report without mixing its splits.

    The report stores machine-readable records under train.track_examples and
    official_validation.track_examples. The shorter caption_examples fields
    are display samples only and must never be treated as the full dataset.
    """
    clip_rows: list[dict[str, Any]] = []
    for report_key, expected_split in (("train", "train"), ("official_validation", "validation")):
        section = report.get(report_key)
        if not isinstance(section, dict):
            raise ValueError(f"audit report is missing {report_key!r} section")
        records = section.get("track_examples")
        if not isinstance(records, list):
            raise ValueError(f"audit report section {report_key!r} is missing complete track_examples")
        expected_count = section.get("captioned_object_tracks")
        if not isinstance(expected_count, int) or expected_count < 0:
            raise ValueError(f"audit report section {report_key!r} has no valid captioned_object_tracks count")
        if len(records) != expected_count:
            raise ValueError(
                f"{report_key} record count mismatch: expected {expected_count}, found {len(records)}"
            )
        grouped: dict[int, list[dict[str, Any]]] = {}
        seen_tracks: set[tuple[int, int]] = set()
        for record in records:
            if record.get("split") != expected_split:
                raise ValueError(f"{report_key} contains a record from the wrong split")
            clip_index = int(record["clip_index"])
            object_id = int(record["object_id"])
            track_key = (clip_index, object_id)
            if track_key in seen_tracks:
                raise ValueError(f"{report_key} contains duplicate clip/object track {track_key}")
            seen_tracks.add(track_key)
            grouped.setdefault(clip_index, []).append({
                "object_id": object_id,
                "caption": record["caption"],
                "centroid_path_normalized": record["centroid_path_normalized"],
                **({"motion_label": record["motion_label"]} if "motion_label" in record else {}),
            })
        for clip_index, objects in grouped.items():
            clip_rows.append({"split": expected_split, "clip_index": clip_index, "objects": objects})
    return build_track_examples(clip_rows, tokenizer, frame_count=frame_count)


def collate_track_examples(
    examples: Sequence[dict[str, Any]],
    pad_token_id: int = 0,
) -> dict[str, Any]:
    """Right-pad token IDs and stack trajectory/visibility supervision."""
    if not examples:
        raise ValueError("cannot collate an empty batch")
    if pad_token_id != 0:
        raise ValueError("P5-B4 text encoder currently reserves token ID 0 for padding")
    max_tokens = max(len(item["token_ids"]) for item in examples)
    frames = len(examples[0]["trajectory"])
    if max_tokens < 1 or frames < 1:
        raise ValueError("examples must contain tokens and frame targets")
    token_batch = torch.full((len(examples), max_tokens), pad_token_id, dtype=torch.long)
    trajectories = torch.zeros((len(examples), frames, 2), dtype=torch.float32)
    visibility = torch.zeros((len(examples), frames, 1), dtype=torch.float32)
    for index, item in enumerate(examples):
        ids, coords, mask = item["token_ids"], item["trajectory"], item["visibility"]
        if not ids or len(coords) != frames or len(mask) != frames:
            raise ValueError("inconsistent token or trajectory lengths")
        if any(len(point) != 2 for point in coords):
            raise ValueError("trajectory points must be x/y pairs")
        token_batch[index, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        trajectories[index] = torch.tensor(coords, dtype=torch.float32)
        visibility[index, :, 0] = torch.tensor(mask, dtype=torch.float32)
    return {
        "token_ids": token_batch,
        "trajectory_target": trajectories,
        "visibility_target": visibility,
    }
