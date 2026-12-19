#!/usr/bin/env python3
"""Prepare a leakage-safe P5-B4 prompt-repair dataset; never trains a model."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from buoron_core.p5b4_tokenizer import P5B4Tokenizer
from buoron_core.p5b6_caption_augmentation import (
    ALL_MOTION_LABELS,
    MOTION_PROMPTS,
    augment_training_captions,
)


def prepare(report: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Augment train captions, fit train-only vocabulary, and report real coverage."""
    augmented, augmentation_summary = augment_training_captions(report)
    if augmented["official_validation"] != report["official_validation"]:
        raise RuntimeError("official validation records changed during augmentation")
    tokenizer = P5B4Tokenizer.from_training_examples(
        augmented["train"]["track_examples"]
    )

    represented_labels = sorted(augmentation_summary["motion_label_counts"])
    prompt_coverage = {}
    for label in represented_labels:
        prompt = MOTION_PROMPTS[label]
        unknown = tokenizer.unknown_tokens(prompt)
        prompt_coverage[label] = {
            "prompt": prompt,
            "unknown_tokens": unknown,
            "unknown_token_count": len(unknown),
        }
        if unknown:
            raise RuntimeError(
                f"training-supported prompt has unknown tokens for {label}: {unknown}"
            )

    unsupported_labels = sorted(set(ALL_MOTION_LABELS) - set(represented_labels))
    result = {
        "status": "P5B4_PROMPT_REPAIR_DATA_PREPARED",
        "training_performed": False,
        "checkpoint_written": False,
        "augmentation": augmentation_summary,
        "tokenizer": tokenizer.to_dict(),
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "controlled_prompt_coverage": prompt_coverage,
        "unsupported_motion_labels": unsupported_labels,
        "validation_records_unchanged": True,
        "validation_used_for_vocabulary": False,
        "tfds_test_split_accessed": False,
        "limitations": [
            "This prepares data and a candidate tokenizer only; it does not train or validate a model.",
            "Prompt coverage is checked only for motion classes represented in training data.",
            "Missing movement classes are reported and are not fabricated from validation data.",
            "Zero unknown tokens does not prove semantic prompt understanding.",
            "A separate bounded P5-B4 candidate training run requires explicit approval.",
        ],
    }
    return augmented, result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-report", type=Path, required=True)
    parser.add_argument("--output-audit", type=Path, default=Path("artifacts/p5b4-prompt-repair-audit.json"))
    parser.add_argument("--output-report", type=Path, default=Path("artifacts/p5b4-prompt-repair-preparation.json"))
    args = parser.parse_args()

    raw = args.audit_report.read_bytes()
    source = json.loads(raw)
    augmented, result = prepare(source)
    result["source_audit_sha256"] = hashlib.sha256(raw).hexdigest()
    encoded = (json.dumps(augmented, indent=2, sort_keys=True) + "\n").encode()
    result["prepared_audit_sha256"] = hashlib.sha256(encoded).hexdigest()

    args.output_audit.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_audit.write_bytes(encoded)
    args.output_report.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
