"""Export one read-only MOVi-C and MOVi-E validation clip for feature diagnostics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow_datasets as tfds

from research.p53_feature_visualizer import visualize_archive
from research.p53_geometry_validation import validate_archive

DATASETS = ("movi_c/128x128", "movi_e/128x128")
DATA_DIR = "gs://kubric-public/tfds"
FEATURES = ("video", "depth", "normal", "object_coordinates", "forward_flow", "backward_flow", "segmentations")


def _range(metadata: dict, key: str) -> list[float]:
    if key not in metadata:
        raise ValueError(f"sample metadata is missing {key}")
    values = np.asarray(metadata[key], dtype=np.float64).reshape(-1)
    if values.size != 2 or not np.isfinite(values).all() or values[0] > values[1]:
        raise ValueError(f"invalid per-clip metadata range {key}: {values.tolist()}")
    return [float(values[0]), float(values[1])]


def export_one(dataset_name: str, output_dir: Path, max_frames: int) -> dict:
    builder = tfds.builder(dataset_name, data_dir=DATA_DIR)
    if "validation" not in builder.info.splits:
        raise ValueError(f"{dataset_name} has no validation split")
    dataset = tfds.load(dataset_name, split="validation", data_dir=DATA_DIR,
                        download=False, shuffle_files=False)
    iterator = iter(tfds.as_numpy(dataset.take(1)))
    try:
        sample = next(iterator)
    except StopIteration as exc:
        raise RuntimeError(f"{dataset_name}: validation split returned no samples") from exc
    metadata = sample.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError(f"{dataset_name}: sample metadata is not a mapping")
    ranges = {
        "depth": _range(metadata, "depth_range"),
        "forward_flow": _range(metadata, "forward_flow_range"),
        "backward_flow": _range(metadata, "backward_flow_range"),
    }
    arrays = {}
    for key in FEATURES:
        if key not in sample:
            raise ValueError(f"{dataset_name}: sample is missing required feature {key}; available keys: {sorted(sample.keys())}")
        arrays[key] = np.asarray(sample[key])
    if arrays["video"].dtype != np.uint8:
        raise TypeError(f"{dataset_name}: video expected uint8, got {arrays['video'].dtype}")
    for key in ("depth", "normal", "object_coordinates", "forward_flow", "backward_flow"):
        if arrays[key].dtype != np.uint16:
            raise TypeError(f"{dataset_name}: {key} expected uint16, got {arrays[key].dtype}")
    if not np.issubdtype(arrays["segmentations"].dtype, np.integer):
        raise TypeError(f"{dataset_name}: segmentations must be integer, got {arrays['segmentations'].dtype}")

    clip_dir = output_dir / dataset_name.replace("/", "_")
    clip_dir.mkdir(parents=True, exist_ok=True)
    archive_path = clip_dir / "validation_sample.npz"
    np.savez_compressed(archive_path, **arrays)
    visual = visualize_archive(archive_path, clip_dir / "visualizations", ranges["depth"],
                               ranges["forward_flow"], ranges["backward_flow"], max_frames=max_frames)
    geometry = validate_archive(archive_path, ranges["depth"], ranges["forward_flow"], ranges["backward_flow"])
    (clip_dir / "geometry_validation.json").write_text(json.dumps(geometry, indent=2), encoding="utf-8")
    report = {
        "dataset": dataset_name, "split": "validation", "sample_count": 1,
        "source_shapes": {k: list(v.shape) for k, v in arrays.items()},
        "source_dtypes": {k: str(v.dtype) for k, v in arrays.items()},
        "per_clip_metadata_ranges": ranges, "visualization": visual,
        "geometry_validation": geometry,
        "training_performed": False, "model_loaded_or_created": False,
        "checkpoint_written": False, "test_split_accessed": False,
    }
    (clip_dir / "sample_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=6)
    args = parser.parse_args()
    if args.max_frames < 1:
        parser.error("--max-frames must be at least 1")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reports = [export_one(name, args.output_dir, args.max_frames) for name in DATASETS]
    summary = {
        "status": "PASS" if all(r["geometry_validation"]["status"] == "PASS_INTERNAL_CONSISTENCY" for r in reports) else "FAIL",
        "datasets": [r["dataset"] for r in reports], "clips_exported": len(reports),
        "split": "validation", "test_split_accessed": False,
        "training_performed": False, "model_loaded_or_created": False, "checkpoint_written": False,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
