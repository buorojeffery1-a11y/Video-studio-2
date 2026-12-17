#!/usr/bin/env python3
"""Read-only P5-B4 data-integrity audit for bounded real MOVi-A splits."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from audit_movi_p5b4a_trajectory_data import load_split

DIRECTIONS = {
    "left", "right", "up", "down",
    "up_left", "up_right", "down_left", "down_right",
}


def _max_missing_run(path: list) -> int:
    longest = current = 0
    for point in path:
        if point is None:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def audit_split(rows: list[dict], expected_split: str) -> dict:
    errors: list[str] = []
    seen_clips: set[int] = set()
    track_keys: set[tuple[int, int]] = set()
    total_tracks = visible_points = missing_points = 0
    motion_counts: dict[str, int] = {}

    for row in rows:
        clip = int(row["clip_index"])
        if row.get("split") != expected_split:
            errors.append(f"clip {clip}: split label mismatch")
        if clip in seen_clips:
            errors.append(f"clip {clip}: duplicate clip row")
        seen_clips.add(clip)

        frame_count = int(row["frame_count"])
        if frame_count <= 0:
            errors.append(f"clip {clip}: non-positive frame_count")
            continue

        local_ids: set[int] = set()
        for track in row.get("objects", []):
            total_tracks += 1
            object_id = int(track["object_id"])
            key = (clip, object_id)
            if object_id in local_ids or key in track_keys:
                errors.append(f"clip {clip}, object {object_id}: duplicate track")
            local_ids.add(object_id)
            track_keys.add(key)

            path = track.get("centroid_path_normalized")
            if not isinstance(path, list) or len(path) != frame_count:
                errors.append(f"clip {clip}, object {object_id}: trajectory length mismatch")
                continue

            observed = []
            for frame_index, point in enumerate(path):
                if point is None:
                    continue
                if not isinstance(point, (list, tuple)) or len(point) != 2:
                    errors.append(f"clip {clip}, object {object_id}, frame {frame_index}: invalid point")
                    continue
                try:
                    x, y = float(point[0]), float(point[1])
                except (TypeError, ValueError):
                    errors.append(f"clip {clip}, object {object_id}, frame {frame_index}: non-numeric point")
                    continue
                if not math.isfinite(x) or not math.isfinite(y):
                    errors.append(f"clip {clip}, object {object_id}, frame {frame_index}: non-finite coordinate")
                    continue
                if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                    errors.append(f"clip {clip}, object {object_id}, frame {frame_index}: coordinate outside [0,1]")
                    continue
                observed.append(frame_index)

            actual_visible = len(observed)
            actual_missing = frame_count - actual_visible
            visible_points += actual_visible
            missing_points += actual_missing

            if int(track.get("visible_frame_count", -1)) != actual_visible:
                errors.append(f"clip {clip}, object {object_id}: visible_frame_count mismatch")
            if int(track.get("missing_frame_count", -1)) != actual_missing:
                errors.append(f"clip {clip}, object {object_id}: missing_frame_count mismatch")
            if track.get("visible_frames") != observed:
                errors.append(f"clip {clip}, object {object_id}: visible_frames index mismatch")
            expected_fraction = actual_visible / frame_count
            fraction = float(track.get("visibility_fraction", float("nan")))
            if not math.isfinite(fraction) or abs(fraction - expected_fraction) > 1e-6:
                errors.append(f"clip {clip}, object {object_id}: visibility_fraction mismatch")
            if int(track.get("max_missing_run", -1)) != _max_missing_run(path):
                errors.append(f"clip {clip}, object {object_id}: max_missing_run mismatch")

            motion = track.get("motion_class")
            if motion not in DIRECTIONS and motion not in {
                "stationary", "ambiguous_or_complex", "insufficient_track",
                "ambiguous_visibility_gap",
            }:
                errors.append(f"clip {clip}, object {object_id}: unknown motion class")
            motion_counts[str(motion)] = motion_counts.get(str(motion), 0) + 1

    return {
        "split": expected_split,
        "clips_audited": len(rows),
        "unique_clips": len(seen_clips),
        "object_tracks_audited": total_tracks,
        "visible_trajectory_points": visible_points,
        "missing_trajectory_points": missing_points,
        "motion_class_counts": dict(sorted(motion_counts.items())),
        "error_count": len(errors),
        "errors": errors[:100],
    }


def build_report(train_rows: list[dict], validation_rows: list[dict]) -> dict:
    train = audit_split(train_rows, "train")
    validation = audit_split(validation_rows, "validation")
    train_ids = {int(row["clip_index"]) for row in train_rows}
    validation_ids = {int(row["clip_index"]) for row in validation_rows}
    overlap = sorted(train_ids & validation_ids)
    errors = train["error_count"] + validation["error_count"]
    if overlap:
        errors += 1
    return {
        "phase": "P5-B4-DATA-INTEGRITY",
        "status": "READ_ONLY_DATA_AUDIT_PASSED" if errors == 0 else "READ_ONLY_DATA_AUDIT_FOUND_ERRORS",
        "dataset": "movi_a/128x128",
        "train": train,
        "official_validation": validation,
        "split_clip_index_overlap": overlap,
        "safeguards": {
            "training_performed": False,
            "model_loaded_or_created": False,
            "optimizer_created": False,
            "checkpoint_written_or_modified": False,
            "tfds_test_split_accessed": False,
            "splits_read": ["train", "validation"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-clips", type=int, default=64)
    parser.add_argument("--validation-clips", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if min(args.train_clips, args.validation_clips) < 2:
        parser.error("train and validation clip counts must each be at least 2")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = build_report(
        load_split("train", args.train_clips),
        load_split("validation", args.validation_clips),
    )
    (args.output_dir / "p5b4_data_integrity_audit.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    lines = [
        "# P5-B4 Read-Only MOVi Data Integrity Audit",
        "",
        f"- Status: {report['status']}",
        "- Training performed: no",
        "- Checkpoint written or modified: no",
        "- TFDS test split accessed: no",
        f"- Train/validation clip overlap: {report['split_clip_index_overlap']}",
    ]
    for name in ("train", "official_validation"):
        section = report[name]
        lines += [
            "",
            f"## {name.replace('_', ' ').title()}",
            "",
            f"- Clips audited: {section['clips_audited']}",
            f"- Object tracks audited: {section['object_tracks_audited']}",
            f"- Visible trajectory points: {section['visible_trajectory_points']}",
            f"- Missing trajectory points: {section['missing_trajectory_points']}",
            f"- Integrity errors: {section['error_count']}",
            f"- Motion classes: {section['motion_class_counts']}",
        ]
        lines.extend(f"- ERROR: {item}" for item in section["errors"])
    (args.output_dir / "P5B4_DATA_INTEGRITY_AUDIT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(report, indent=2))
    if report["status"] != "READ_ONLY_DATA_AUDIT_PASSED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
