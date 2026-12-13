#!/usr/bin/env python3
"""Read-only, variable-object MOVi-C/E scene adapter audit. No model code is imported."""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import numpy as np
import tensorflow_datasets as tfds

DATASETS = ("movi_c/128x128", "movi_e/128x128")
SPLITS = ("train", "validation", "test")
CORE = ("video", "segmentations", "depth", "normal", "object_coordinates",
        "forward_flow", "backward_flow")
OBJECT_FIELDS = ("asset_id", "category", "scale", "positions", "quaternions",
                 "velocities", "angular_velocities", "visibility", "is_dynamic",
                 "mass", "friction", "restitution", "image_positions", "bboxes_3d")

def scalar(v):
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray) and v.ndim == 0:
        return scalar(v.item())
    return v

def safe_array(v):
    try:
        return np.asarray(v)
    except (TypeError, ValueError):
        return np.asarray(v, dtype=object)

def json_value(v):
    """Convert nested/ragged source metadata to JSON without dropping values."""
    if isinstance(v, dict):
        return {str(k): json_value(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [json_value(x) for x in v]
    if isinstance(v, np.ndarray):
        if v.ndim == 0:
            return json_value(v.item())
        return json_value(v.tolist())
    if isinstance(v, np.generic):
        return json_value(v.item())
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    return str(v)

def assert_finite(value, path):
    """Iteratively reject non-finite numbers in nested/ragged values."""
    pending = [(value, path)]
    visited = set()
    while pending:
        current, current_path = pending.pop()
        if isinstance(current, dict):
            identity = id(current)
            if identity in visited:
                continue
            visited.add(identity)
            pending.extend((item, f"{current_path}.{key}") for key, item in current.items())
            continue
        if isinstance(current, (list, tuple)):
            identity = id(current)
            if identity in visited:
                continue
            visited.add(identity)
            pending.extend((item, f"{current_path}[{index}]") for index, item in enumerate(current))
            continue
        arr = safe_array(current)
        if arr.dtype.kind in "iuf":
            if not np.isfinite(arr).all():
                raise ValueError(f"non-finite numeric values in {current_path}")
        elif arr.dtype.kind == "O":
            identity = id(arr)
            if identity in visited:
                continue
            visited.add(identity)
            pending.extend((item, f"{current_path}[{index}]") for index, item in enumerate(arr.reshape(-1)))


def adapt_sample(sample):
    """Preserve every instance field, including nested/ragged values, without truncation."""
    if not isinstance(sample, dict) or "instances" not in sample:
        raise ValueError("sample must contain an instances dictionary")
    inst = sample["instances"]
    if not isinstance(inst, dict) or "asset_id" not in inst:
        raise ValueError("instances.asset_id is required")
    asset_ids = safe_array(inst["asset_id"]).reshape(-1)
    n = len(asset_ids)
    if n < 1:
        raise ValueError("clip has no object metadata")
    seg = np.asarray(sample["segmentations"])
    if seg.ndim == 4 and seg.shape[-1] == 1:
        seg = seg[..., 0]
    if seg.ndim != 3:
        raise ValueError(f"unexpected segmentation shape: {seg.shape}")
    if not np.issubdtype(seg.dtype, np.integer):
        raise ValueError("segmentation IDs must be integer")
    ids = np.unique(seg).astype(np.int64)
    if ids.min(initial=0) < 0 or ids.max(initial=0) > n:
        raise ValueError(f"segmentation ID outside background/instance range 0..{n}")
    if "video" not in sample or len(np.asarray(sample["video"])) != len(seg):
        raise ValueError("video and segmentation frame counts differ")

    object_rows = [{"instance_id": i + 1} for i in range(n)]
    instance_field_schema = {}
    unaligned_instance_metadata = {}
    arrays = {}
    for field, value in inst.items():
        arr = safe_array(value)
        assert_finite(value, f"instances.{field}")
        row_aligned = arr.ndim > 0 and arr.shape[0] == n
        if arr.dtype.kind in "biufSU":
            arrays[f"instances__{field}"] = arr
            storage = "npz" if row_aligned else "npz_unaligned_instance_metadata"
        else:
            storage = "json_object_table" if row_aligned else "json_unaligned_instance_metadata"
        instance_field_schema[field] = {
            "source_dtype": str(arr.dtype),
            "source_shape": list(arr.shape),
            "per_object_shape": list(arr.shape[1:]) if row_aligned and arr.dtype.kind != "O" else None,
            "row_aligned_to_asset_id": bool(row_aligned),
            "storage": storage,
        }
        if row_aligned:
            for i in range(n):
                object_rows[i][field] = json_value(arr[i])
        else:
            # Preserve source data as a whole; do not guess how it maps to object rows.
            unaligned_instance_metadata[field] = json_value(value)

    def walk(prefix, value):
        if isinstance(value, dict):
            for k, v in value.items():
                walk(f"{prefix}__{k}" if prefix else str(k), v)
            return
        a = safe_array(value)
        if a.dtype.kind in "biufSU":
            arrays[prefix] = a
        elif a.dtype.kind == "O":
            assert_finite(value, prefix)

    for k, v in sample.items():
        if k != "instances":
            walk(k, v)

    missing_core = [k for k in CORE if k not in sample]
    frame_count = int(len(seg))
    if "metadata" in sample:
        meta_frames = scalar(sample["metadata"].get("num_frames", frame_count))
        if meta_frames is not None and int(meta_frames) != frame_count:
            raise ValueError("metadata.num_frames does not match arrays")
        meta_objects = scalar(sample["metadata"].get("num_instances", n))
        if meta_objects is not None and int(meta_objects) != n:
            raise ValueError("metadata.num_instances does not match instances")

    finite_checks = {}
    for k, a in arrays.items():
        if a.dtype.kind in "iuf":
            finite_checks[k] = bool(np.isfinite(a).all())
            if not finite_checks[k]:
                raise ValueError(f"non-finite numeric values in {k}")
    summary = {
        "frames": frame_count, "object_count": n,
        "segmentation_ids": ids.tolist(),
        "unrepresented_object_rows": sorted(set(range(1, n + 1)) - set(ids.tolist())),
        "missing_core_fields": missing_core,
        "object_table": object_rows,
        "instance_field_schema": instance_field_schema,
        "unaligned_instance_metadata": unaligned_instance_metadata,
        "array_shapes": {k: list(v.shape) for k, v in arrays.items()},
        "numeric_arrays_all_finite": all(finite_checks.values()),
        "finite_array_count": len(finite_checks),
    }
    return arrays, summary

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--samples-per-split", type=int, default=2)
    a = p.parse_args()
    if not 1 <= a.samples_per_split <= 8:
        p.error("samples-per-split must be between 1 and 8")
    a.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "PASS", "task": "read-only variable-object MOVi-C/E adapter audit",
        "samples_per_split_requested": a.samples_per_split,
        "training_performed": False, "model_loaded_or_created": False,
        "optimizer_created": False, "checkpoint_written": False,
        "fixed_object_slot_limit": False,
        "notes": [
            "Every object metadata row is retained; no top-k object selection or truncation.",
            "Segmentation IDs are preserved as supplied and checked against background 0 plus instance IDs 1..N.",
            "Numeric dataset arrays are copied without decoding or rescaling their source encodings.",
            "Missing appearance labels are not synthesized; asset_id and category remain source metadata.",
            "This is synthetic Kubric data and does not establish real-world generalization."
        ], "datasets": []
    }
    for name in DATASETS:
        builder = tfds.builder(name, data_dir="gs://kubric-public/tfds")
        ds_report = {"dataset": name, "version": str(builder.info.version), "splits": {}}
        for split in SPLITS:
            if split not in builder.info.splits:
                ds_report["splits"][split] = {"available": False, "records": []}
                continue
            ds = tfds.load(name, split=split, data_dir="gs://kubric-public/tfds",
                           download=False, shuffle_files=False)
            records = []
            for idx, sample in enumerate(tfds.as_numpy(ds.take(a.samples_per_split))):
                arrays, summary = adapt_sample(sample)
                safe_name = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
                npz_path = a.output_dir / f"{safe_name}-{split}-{idx:02d}.npz"
                np.savez_compressed(npz_path, **arrays)
                summary["sample_index"] = idx
                summary["archive"] = npz_path.name
                records.append(summary)
            if not records:
                raise RuntimeError(f"No samples read from {name}:{split}")
            ds_report["splits"][split] = {
                "available": True, "sampled_examples": len(records),
                "records": records,
                "object_count_min": min(x["object_count"] for x in records),
                "object_count_max": max(x["object_count"] for x in records),
                "all_core_fields_present": all(not x["missing_core_fields"] for x in records),
                "all_numeric_arrays_finite": all(x["numeric_arrays_all_finite"] for x in records)
            }
        report["datasets"].append(ds_report)
    (a.output_dir / "variable_object_adapter_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)

if __name__ == "__main__":
    main()
