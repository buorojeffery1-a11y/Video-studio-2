"""Read-only raw-feature preflight for MOVi-C/E. No decoding or model code."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow_datasets as tfds

DATASETS = ("movi_c/128x128", "movi_e/128x128")
SPLITS = ("train", "validation", "test")
IMAGE_FIELDS = ("video", "segmentations", "depth", "normal", "object_coordinates",
                "forward_flow", "backward_flow")


def _array(value: Any) -> np.ndarray | None:
    try:
        arr = np.asarray(value)
    except (TypeError, ValueError):
        return None
    if arr.dtype.kind not in "biuf":
        return None
    return arr


def summarize_array(value: Any) -> dict[str, Any]:
    arr = _array(value)
    if arr is None:
        return {"available": False, "reason": "not a homogeneous numeric array"}
    finite = np.isfinite(arr)
    result: dict[str, Any] = {
        "available": True,
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "finite": bool(finite.all()),
        "element_count": int(arr.size),
    }
    if arr.size and finite.any():
        vals = arr[finite].astype(np.float64, copy=False)
        result.update({
            "min": float(vals.min()),
            "max": float(vals.max()),
            "p01": float(np.percentile(vals, 1)),
            "p50": float(np.percentile(vals, 50)),
            "p99": float(np.percentile(vals, 99)),
        })
        if arr.ndim >= 1 and arr.shape[0] > 1:
            frame_means = []
            for frame in arr:
                f = np.asarray(frame)
                fm = np.isfinite(f)
                frame_means.append(float(f[fm].mean()) if fm.any() else None)
            valid_means = [x for x in frame_means if x is not None]
            result["first_axis_frame_mean_range"] = (
                [min(valid_means), max(valid_means)] if valid_means else None
            )
    return result


def validate_segmentation(segmentation: Any, object_count: int) -> dict[str, Any]:
    seg = np.asarray(segmentation)
    if seg.ndim == 4 and seg.shape[-1] == 1:
        seg = seg[..., 0]
    if seg.ndim != 3:
        raise ValueError(f"Expected segmentation [T,H,W] or [T,H,W,1], got {seg.shape}")
    if not np.issubdtype(seg.dtype, np.integer):
        raise ValueError(f"Segmentation IDs must be integer, got {seg.dtype}")
    if seg.size == 0:
        raise ValueError("Segmentation array is empty")
    ids = np.unique(seg).astype(np.int64)
    unexpected = ids[(ids < 0) | (ids > object_count)]
    per_frame = [np.unique(frame).astype(np.int64).tolist() for frame in seg]
    return {
        "shape": list(seg.shape),
        "dtype": str(seg.dtype),
        "ids_union": ids.tolist(),
        "background_id_present": bool(np.any(ids == 0)),
        "unexpected_ids": unexpected.tolist(),
        "visible_object_ids_per_frame": [
            [int(x) for x in frame_ids if x != 0] for frame_ids in per_frame
        ],
        "metadata_object_count": int(object_count),
        "mapping_rule_checked": "segmentation ID i+1 corresponds to metadata row i",
        "mapping_range_valid": bool(unexpected.size == 0),
    }


def _walk_numeric(prefix: str, value: Any, output: dict[str, Any]) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            _walk_numeric(f"{prefix}.{key}" if prefix else str(key), child, output)
    elif isinstance(value, (list, tuple)) and value and isinstance(value[0], (dict, list, tuple)):
        for index, child in enumerate(value):
            _walk_numeric(f"{prefix}[{index}]", child, output)
    else:
        arr = _array(value)
        if arr is not None:
            output[prefix] = summarize_array(arr)


def summarize_metadata_range(value: Any) -> dict[str, Any]:
    """Record a raw two-endpoint metadata range without decoding feature data."""
    arr = _array(value)
    if arr is None:
        return {"available": False, "valid": False, "reason": "missing or non-numeric range"}
    finite = bool(np.isfinite(arr).all())
    two_endpoints = arr.size == 2
    ordered = bool(arr.reshape(-1)[0] <= arr.reshape(-1)[1]) if two_endpoints and finite else False
    return {"available": True, "raw_value": arr.tolist(), "shape": list(arr.shape),
            "dtype": str(arr.dtype), "finite": finite, "two_endpoints": two_endpoints,
            "ordered_min_max": ordered, "valid": bool(finite and two_endpoints and ordered)}


def inspect_sample(sample: dict[str, Any]) -> dict[str, Any]:
    instances = sample.get("instances")
    if not isinstance(instances, dict) or "asset_id" not in instances:
        raise ValueError("Sample must contain instances.asset_id")
    asset_ids = np.asarray(instances["asset_id"]).reshape(-1)
    if asset_ids.size == 0:
        raise ValueError("Sample has no object metadata rows")
    if "segmentations" not in sample:
        raise ValueError("Sample has no segmentations field")
    seg = validate_segmentation(sample["segmentations"], len(asset_ids))
    arrays: dict[str, Any] = {}
    for key in IMAGE_FIELDS:
        if key in sample:
            arrays[key] = summarize_array(sample[key])
    nested: dict[str, Any] = {}
    _walk_numeric("", sample.get("camera", {}), nested)
    _walk_numeric("instances", instances, nested)
    frame_count = int(np.asarray(sample["segmentations"]).shape[0])
    metadata = sample.get("metadata", {})
    declared_frames = metadata.get("num_frames") if isinstance(metadata, dict) else None
    range_keys = ("depth_range", "forward_flow_range", "backward_flow_range")
    metadata_ranges = ({key: summarize_metadata_range(metadata.get(key)) for key in range_keys}
                       if isinstance(metadata, dict) else
                       {key: {"available": False, "valid": False, "reason": "metadata is not a mapping"}
                        for key in range_keys})
    return {
        "frame_count": frame_count,
        "object_count": int(asset_ids.size),
        "asset_id_count": int(asset_ids.size),
        "declared_frame_count": int(declared_frames) if declared_frames is not None else None,
        "frame_count_matches_metadata": (
            declared_frames is None or int(declared_frames) == frame_count
        ),
        "segmentation": seg,
        "metadata_ranges": metadata_ranges,
        "all_required_metadata_ranges_valid": all(x["valid"] for x in metadata_ranges.values()),
        "raw_fields": arrays,
        "camera_and_instance_numeric_fields": nested,
        "decoding_performed": False,
        "normalization_performed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-per-split", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.samples_per_split <= 4:
        parser.error("samples-per-split must be between 1 and 4")
    report: dict[str, Any] = {
        "status": "PASS",
        "task": "read-only MOVi-C/E raw-feature and metadata-range audit",
        "training_performed": False,
        "model_loaded_or_created": False,
        "optimizer_created": False,
        "checkpoint_written": False,
        "decoding_or_normalization_performed": False,
        "datasets": [],
    }
    for name in DATASETS:
        builder = tfds.builder(name, data_dir="gs://kubric-public/tfds")
        dataset_report: dict[str, Any] = {"dataset": name, "splits": {}}
        for split in SPLITS:
            if split not in builder.info.splits:
                dataset_report["splits"][split] = {"available": False}
                continue
            ds = tfds.load(
                name, split=split, data_dir="gs://kubric-public/tfds",
                download=False, shuffle_files=False,
            )
            rows = [inspect_sample(x) for x in tfds.as_numpy(ds.take(args.samples_per_split))]
            if not rows:
                raise RuntimeError(f"No records read from {name}:{split}")
            dataset_report["splits"][split] = {
                "available": True,
                "samples_inspected": len(rows),
                "object_count_min": min(x["object_count"] for x in rows),
                "object_count_max": max(x["object_count"] for x in rows),
                "all_segmentation_ranges_valid": all(
                    x["segmentation"]["mapping_range_valid"] for x in rows
                ),
                "all_frame_counts_match_metadata": all(
                    x["frame_count_matches_metadata"] for x in rows
                ),
                "samples": rows,
            }
        report["datasets"].append(dataset_report)
    report["status"] = (
        "PASS" if all(
            split.get("all_segmentation_ranges_valid", True)
            and split.get("all_frame_counts_match_metadata", True)
            and all(sample.get("all_required_metadata_ranges_valid", False)
                    for sample in split.get("samples", []))
            for ds in report["datasets"] for split in ds["splits"].values()
            if split.get("available")
        ) else "FAIL"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target = args.output_dir / "p53_raw_feature_preflight.json"
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
