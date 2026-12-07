"""Batch visual-reference diagnostics for generated frame folders.

These scores are visual similarity proxies only. They do not identify people,
verify identity, or guarantee character consistency.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from buoron_core.reference_eval import compare_images

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def evaluate_directory(reference: str | Path, candidates_dir: str | Path):
    folder = Path(candidates_dir)
    if not folder.is_dir():
        raise NotADirectoryError(str(folder))
    candidates = sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not candidates:
        raise ValueError(f"No supported image files found in {folder}")

    rows = []
    for candidate in candidates:
        result = compare_images(reference, candidate)
        rows.append(result.to_dict())

    # Lower pixel error and hash distance are better; higher histogram
    # intersection is better. Keep the ranking explicitly diagnostic.
    rows.sort(
        key=lambda row: (
            row["normalized_pixel_error"],
            row["dhash_distance"],
            -row["color_histogram_intersection"],
            row["candidate"],
        )
    )
    return rows


def write_csv(rows, output: str | Path) -> None:
    if not rows:
        raise ValueError("No comparison rows to write")
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare generated frames with one visual reference image."
    )
    parser.add_argument("--reference", required=True, help="Reference image path")
    parser.add_argument("--candidates", required=True, help="Folder of candidate frames")
    parser.add_argument("--csv", default="buorin_reference_report.csv", help="CSV report path")
    args = parser.parse_args()

    rows = evaluate_directory(args.reference, args.candidates)
    write_csv(rows, args.csv)
    print(f"Compared {len(rows)} frame(s). Diagnostic report: {args.csv}")
    print("Best visual-proxy matches first; manually review every frame.")
    print("These metrics are not face recognition or identity verification.")


if __name__ == "__main__":
    main()
