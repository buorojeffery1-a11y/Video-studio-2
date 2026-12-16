#!/usr/bin/env python3
"""Read-only P5-B4A2 audit of independently captionable MOVi-A object tracks."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from audit_movi_p5b4a_trajectory_data import DIRECTIONAL, load_split

MOTION_TEXT = {
    "right": "moves right in the image",
    "left": "moves left in the image",
    "up": "moves upward in the image",
    "down": "moves downward in the image",
    "up_left": "moves diagonally up and left in the image",
    "up_right": "moves diagonally up and right in the image",
    "down_left": "moves diagonally down and left in the image",
    "down_right": "moves diagonally down and right in the image",
}


def track_caption(track: dict) -> str | None:
    """Describe only attributes and directional movement grounded in this track."""
    if track.get("motion_class") not in DIRECTIONAL:
        return None
    required = ("color", "shape", "material", "size")
    if any(not track.get(key) for key in required):
        return None
    noun = f"a {track['size']} {track['color']} {track['material']} {track['shape']}"
    return f"{noun} {MOTION_TEXT[track['motion_class']]}."


def summarize(rows: list[dict]) -> dict:
    class_counts: Counter = Counter()
    exclusion_counts: Counter = Counter()
    eligible_tracks = 0
    captioned_tracks = 0
    clips_with_caption = 0
    clips_with_multiple_captionable_tracks = 0
    records = []

    for row in rows:
        clip_captions = 0
        for track in row["objects"]:
            eligible = (
                track["visible_frame_count"] >= 6
                and track["adjacent_transition_count"] >= 5
                and track["max_missing_run"] == 0
            )
            if not eligible:
                exclusion_counts["track_not_eligible"] += 1
                continue
            eligible_tracks += 1
            motion = track["motion_class"]
            class_counts[motion] += 1
            caption = track_caption(track)
            if caption is None:
                exclusion_counts[motion if motion not in DIRECTIONAL else "missing_grounded_attributes"] += 1
                continue
            captioned_tracks += 1
            clip_captions += 1
            records.append({
                "split": row["split"],
                "clip_index": row["clip_index"],
                "object_id": track["object_id"],
                "caption": caption,
                "motion_class": motion,
                "visible_frame_count": track["visible_frame_count"],
                "centroid_path_normalized": track["centroid_path_normalized"],
            })
        if clip_captions:
            clips_with_caption += 1
        if clip_captions > 1:
            clips_with_multiple_captionable_tracks += 1

    return {
        "clips_audited": len(rows),
        "eligible_object_tracks": eligible_tracks,
        "captioned_object_tracks": captioned_tracks,
        "track_caption_coverage_fraction": captioned_tracks / eligible_tracks if eligible_tracks else 0.0,
        "clips_with_at_least_one_track_caption": clips_with_caption,
        "clips_with_multiple_track_captions": clips_with_multiple_captionable_tracks,
        "eligible_track_motion_class_counts": dict(sorted(class_counts.items())),
        "track_caption_exclusion_reasons": dict(sorted(exclusion_counts.items())),
        # Keep a compact human-readable sample and the complete machine-readable
        # track list so downstream adapters do not silently train on 12 examples.
        "caption_examples": records[:12],
        "track_examples": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-clips", type=int, default=256)
    parser.add_argument("--validation-clips", type=int, default=64)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if min(args.train_clips, args.validation_clips) < 2:
        parser.error("train and validation clip counts must each be at least 2")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train = load_split("train", args.train_clips)
    validation = load_split("validation", args.validation_clips)
    train_keys = {(r["split"], r["clip_index"]) for r in train}
    validation_keys = {(r["split"], r["clip_index"]) for r in validation}
    if not train_keys.isdisjoint(validation_keys):
        raise RuntimeError("train/official-validation clip isolation failed")

    report = {
        "phase": "P5-B4A2",
        "status": "READ_ONLY_TRACK_LEVEL_CAPTION_AUDIT_COMPLETE",
        "dataset": "movi_a/128x128",
        "train": summarize(train),
        "official_validation": summarize(validation),
        "caption_policy": "one independently grounded caption per eligible object track; no single-primary-object restriction",
        "safeguards": {
            "training_performed": False,
            "model_loaded_or_created": False,
            "optimizer_created": False,
            "checkpoint_written_or_modified": False,
            "checkpoint_promoted": False,
            "tfds_test_split_accessed": False,
            "splits_read": ["train", "validation"],
        },
        "limitations": [
            "MOVi-A is synthetic and does not establish real-world generalization.",
            "Object IDs are within-clip instance tracks, not persistent semantic identities.",
            "Centroid paths are image-plane measurements and are not camera-motion compensated.",
            "Captions describe object appearance and image-plane translation, not actions such as walking or running.",
            "Multiple objects in one clip are captioned independently; interactions are not described.",
            "A data audit does not demonstrate that a generator follows captions.",
        ],
    }
    (args.output_dir / "p5b4a2_track_level_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "# P5-B4A2 Track-Level Caption Audit",
        "",
        "- Status: read-only audit complete",
        "- Training performed: no",
        "- Model or optimizer created: no",
        "- Checkpoint changed or promoted: no",
        "- TFDS test split accessed: no",
    ]
    for split_name in ("train", "official_validation"):
        s = report[split_name]
        lines += [
            "",
            f"## {split_name.replace('_', ' ').title()}",
            "",
            f"- Clips audited: {s['clips_audited']}",
            f"- Eligible object tracks: {s['eligible_object_tracks']}",
            f"- Grounded track captions: {s['captioned_object_tracks']}",
            f"- Track-caption coverage: {s['track_caption_coverage_fraction']:.1%}",
            f"- Clips with at least one captionable track: {s['clips_with_at_least_one_track_caption']}",
            f"- Clips with multiple captionable tracks: {s['clips_with_multiple_track_captions']}",
            f"- Motion classes: {s['eligible_track_motion_class_counts']}",
            f"- Exclusions: {s['track_caption_exclusion_reasons']}",
        ]
    lines += ["", "## Caption examples", ""]
    for item in report["train"]["caption_examples"][:8]:
        lines.append(f"- Clip {item['clip_index']}, object {item['object_id']}: {item['caption']}")
    lines += ["", "## Limitations", ""]
    lines.extend(f"- {item}" for item in report["limitations"])
    (args.output_dir / "P5B4A2_TRACK_LEVEL_AUDIT_REPORT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: report[k] for k in ("phase", "status", "train", "official_validation", "safeguards")}, indent=2))


if __name__ == "__main__":
    main()
