#!/usr/bin/env python3
"""Read-only schema and compatibility audit for Kubric MOVi-C and MOVi-E."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow_datasets as tfds

DATA_DIR = "gs://kubric-public/tfds"


def scalar(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def walk(value: Any, prefix: str = ""):
    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            yield from walk(child, path)
    else:
        yield prefix, np.asarray(value)


def summarize_leaf(array: np.ndarray) -> dict[str, Any]:
    item: dict[str, Any] = {"shape": list(array.shape), "dtype": str(array.dtype)}
    if array.size and np.issubdtype(array.dtype, np.number):
        finite = np.isfinite(array)
        item["finite_fraction"] = float(finite.mean())
        if finite.any():
            vals = array[finite]
            item["min"] = float(vals.min())
            item["max"] = float(vals.max())
    if array.size and (array.dtype.kind in "iu" or array.dtype == np.bool_):
        unique = np.unique(array)
        item["unique_count"] = int(unique.size)
        item["unique_values_preview"] = [scalar(x) for x in unique[:32]]
    return item


def segmentation_stats(sample: dict[str, Any]) -> dict[str, Any]:
    seg = sample.get("segmentations", sample.get("segmentation"))
    if seg is None:
        return {"present": False}
    arr = np.asarray(seg)
    # Preserve original labels; count non-background IDs per frame.
    if arr.ndim >= 4 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    frames = arr if arr.ndim >= 3 else arr[None, ...]
    counts = []
    max_ids = []
    for frame in frames:
        ids = np.unique(frame)
        ids = ids[ids != 0]
        counts.append(int(ids.size))
        max_ids.append(int(ids.max()) if ids.size else 0)
    return {
        "present": True,
        "shape": list(np.asarray(seg).shape),
        "dtype": str(np.asarray(seg).dtype),
        "max_visible_objects_any_frame": max(counts, default=0),
        "mean_visible_objects_per_frame": float(np.mean(counts)) if counts else 0.0,
        "max_segmentation_id": max(max_ids, default=0),
        "ids_exceed_uint8": any(x > 255 for x in max_ids),
        "frames_checked": len(counts),
    }


def audit_dataset(name: str, clips: int, samples_per_split: int) -> dict[str, Any]:
    builder = tfds.builder(name, data_dir=DATA_DIR)
    split_names = list(builder.info.splits.keys())
    split_report: dict[str, Any] = {}
    for split_name in split_names:
        info = builder.info.splits[split_name]
        count = int(info.num_examples)
        take = min(samples_per_split, count)
        ds = tfds.load(
            name,
            split=f"{split_name}[:{take}]",
            data_dir=DATA_DIR,
            shuffle_files=False,
            download=False,
        )
        records = []
        for index, sample in enumerate(tfds.as_numpy(ds)):
            leaves = {path: summarize_leaf(arr) for path, arr in walk(sample)}
            seg_stats = segmentation_stats(sample)
            metadata = sample.get("metadata", {})
            meta_leaves = {}
            if isinstance(metadata, dict):
                for path, arr in walk(metadata, "metadata"):
                    a = np.asarray(arr)
                    if a.size <= 64:
                        meta_leaves[path] = scalar(a.tolist() if a.ndim else a.item())
                    else:
                        meta_leaves[path] = summarize_leaf(a)
            records.append({
                "sample_index": index,
                "fields": leaves,
                "segmentation": seg_stats,
                "metadata_values_or_summaries": meta_leaves,
            })
        split_report[split_name] = {
            "available_examples": count,
            "sampled_examples": len(records),
            "records": records,
        }
    return {
        "dataset": name,
        "dataset_version": str(builder.info.version),
        "description": builder.info.description[:1200],
        "features": str(builder.info.features),
        "splits": split_report,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default="movi_c/128x128,movi_e/128x128")
    parser.add_argument("--samples-per-split", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.samples_per_split <= 8:
        parser.error("--samples-per-split must be between 1 and 8")
    names = [x.strip() for x in args.datasets.split(",") if x.strip()]
    if not names:
        parser.error("at least one dataset is required")

    reports = []
    failures = []
    for name in names:
        try:
            reports.append(audit_dataset(name, 0, args.samples_per_split))
            print(f"AUDITED {name}", flush=True)
        except Exception as exc:  # record dataset-specific availability/schema failures
            failures.append({"dataset": name, "error": f"{type(exc).__name__}: {exc}"})
            print(f"FAILED {name}: {type(exc).__name__}: {exc}", flush=True)

    result = {
        "status": "PASS" if reports and not failures else ("PARTIAL" if reports else "FAIL"),
        "audit_type": "read_only_dataset_schema_audit",
        "training_performed": False,
        "model_loaded_or_created": False,
        "optimizer_created": False,
        "checkpoint_written": False,
        "data_source": DATA_DIR,
        "datasets_requested": names,
        "samples_per_split": args.samples_per_split,
        "datasets": reports,
        "dataset_failures": failures,
        "interpretation_limits": [
            "A schema audit does not demonstrate model understanding or generation quality.",
            "MOVi-C and MOVi-E are synthetic rendered datasets, not real-world video footage.",
            "Official test splits are inspected only for schema and are not training data.",
            "A 25-channel compatibility decision requires explicit preservation of all instance IDs and semantic fields; this audit does not silently truncate objects.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, default=scalar) + "\n")
    print(json.dumps({
        "status": result["status"],
        "datasets_audited": [x["dataset"] for x in reports],
        "dataset_failures": failures,
        "output": str(args.output),
    }, indent=2))
    if not reports:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
