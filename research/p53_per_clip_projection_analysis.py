"""Validation-only per-clip analysis of camera-projection residuals.

Reuses the audited Phase 5.3.27 validation sweep and analyzes only its
unchanged focal multiplier (1.0). No projection or model code is modified.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from research.p53_focal_scale_diagnostic import DATASETS, audit_dataset

BASELINE_SCALE = "1.0"
METRICS = (
    "clipped_box_mae",
    "clipped_center_mae",
    "clipped_size_mae",
    "clipped_abs_height_error",
    "clipped_abs_width_error",
)


def average_ranks(values: list[float]) -> np.ndarray:
    """Return one-based average ranks, including for tied values."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or not np.isfinite(array).all():
        raise ValueError("rank inputs must be a finite one-dimensional sequence")
    order = np.argsort(array, kind="mergesort")
    ranks = np.empty(len(array), dtype=np.float64)
    start = 0
    while start < len(array):
        end = start + 1
        while end < len(array) and array[order[end]] == array[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    return ranks


def pearson_correlation(left: list[float], right: list[float]) -> float | None:
    if len(left) != len(right) or len(left) < 2:
        return None
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("correlation inputs must be finite")
    if np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def spearman_correlation(left: list[float], right: list[float]) -> float | None:
    if len(left) != len(right) or len(left) < 3:
        return None
    return pearson_correlation(
        average_ranks(left).tolist(), average_ranks(right).tolist()
    )


def clip_records(dataset_report: dict[str, Any]) -> list[dict[str, Any]]:
    records = []
    for clip in dataset_report["per_clip"]:
        baseline = clip["scales"][BASELINE_SCALE]
        records.append({
            "clip_index": int(clip["clip_index"]),
            "matched_pairs": int(clip["pairs"]),
            "outside_image_fraction": float(baseline["outside_image_fraction"]),
            **{metric: float(baseline[metric]["mean"]) for metric in METRICS},
            "signed_height_error": float(baseline["clipped_height_error"]["mean"]),
            "signed_width_error": float(baseline["clipped_width_error"]["mean"]),
        })
    return records


def group_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"clips": 0, "matched_pairs": 0}
    pair_count = sum(row["matched_pairs"] for row in records)
    result: dict[str, Any] = {
        "clips": len(records),
        "matched_pairs": pair_count,
        "mean_outside_image_fraction": float(np.mean(
            [row["outside_image_fraction"] for row in records]
        )),
    }
    for metric in METRICS:
        values = [row[metric] for row in records]
        result[f"unweighted_clip_mean_{metric}"] = float(np.mean(values))
        result[f"pair_weighted_{metric}"] = float(sum(
            row[metric] * row["matched_pairs"] for row in records
        ) / pair_count)
    return result


def analyze_dataset(dataset_report: dict[str, Any]) -> dict[str, Any]:
    records = clip_records(dataset_report)
    outside = [row["outside_image_fraction"] for row in records]
    median_outside = float(np.median(outside)) if outside else 0.0
    lower = [row for row in records if row["outside_image_fraction"] <= median_outside]
    upper = [row for row in records if row["outside_image_fraction"] > median_outside]

    relationships = {}
    for metric in METRICS:
        values = [row[metric] for row in records]
        relationships[f"outside_fraction_vs_{metric}"] = {
            "pearson_r": pearson_correlation(outside, values),
            "spearman_rho": spearman_correlation(outside, values),
        }

    return {
        "dataset": dataset_report["dataset"],
        "split": "validation",
        "clips_audited": len(records),
        "matched_pairs": sum(row["matched_pairs"] for row in records),
        "outside_fraction_median": median_outside,
        "lower_boundary_fraction_group": group_summary(lower),
        "higher_boundary_fraction_group": group_summary(upper),
        "clip_level_relationships": relationships,
        "clips_sorted_by_clipped_box_mae": sorted(
            records, key=lambda row: row["clipped_box_mae"], reverse=True
        ),
        "interpretation_limit": (
            "Only eight clips per dataset. Correlations and median-split contrasts "
            "are descriptive, not causal or statistically conclusive. The outside "
            "fraction is measured on matched object-frame pairs."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    reports = [audit_dataset(name) for name in DATASETS]
    result = {
        "phase": "5.3.28",
        "purpose": (
            "describe clip-to-clip projection residual variation against "
            "boundary-outside fraction using the unchanged baseline projection"
        ),
        "baseline_focal_multiplier": 1.0,
        "datasets": [analyze_dataset(report) for report in reports],
        "training_performed": False,
        "model_loaded_or_created": False,
        "optimizer_created": False,
        "checkpoint_written": False,
        "test_split_accessed": False,
        "shared_projection_modified": False,
        "interpretation": (
            "Validation-only descriptive analysis. No projection correction is "
            "proposed or applied; small clip counts prevent causal conclusions."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
