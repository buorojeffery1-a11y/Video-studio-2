#!/usr/bin/env python3
"""Inference-only P5-B4 evaluation on the bounded MOVi-A official validation prefix.

This script never creates an optimizer, performs backward(), updates weights,
writes checkpoints, or opens the TFDS test split. A checkpoint must come from
a separately approved training experiment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from buoron_core.movi_a_frames import MOViAFrameLoader
from buoron_core.movi_track_dataset import build_track_examples_from_audit_report
from buoron_core.p5b4_metrics import masked_trajectory_mae, visibility_metrics
from buoron_core.p5b4_tokenizer import P5B4Tokenizer
from buoron_core.p5b4_training_data import P5B4VideoDataset, build_p5b4_dataloader
from buoron_core.text_to_motion import P5B4TextToMotion

CHECKPOINT_FORMAT = "p5b4-checkpoint-v1"
MODEL_CONFIG_KEYS = {"vocab_size", "pad_token_id", "frames", "image_size", "width", "heads"}
OPPOSITE_DIRECTION = {
    "moves right in the image": "moves left in the image",
    "moves left in the image": "moves right in the image",
    "moves upward in the image": "moves downward in the image",
    "moves downward in the image": "moves upward in the image",
    "moves diagonally up and left in the image": "moves diagonally down and right in the image",
    "moves diagonally up and right in the image": "moves diagonally down and left in the image",
    "moves diagonally down and left in the image": "moves diagonally up and right in the image",
    "moves diagonally down and right in the image": "moves diagonally up and left in the image",
}


def flip_direction_caption(caption: str) -> str:
    """Flip exactly one known grounded direction phrase; reject ambiguous captions."""
    matches = [phrase for phrase in OPPOSITE_DIRECTION if phrase in caption]
    if len(matches) != 1:
        raise ValueError("caption must contain exactly one supported direction phrase")
    phrase = matches[0]
    return caption.replace(phrase, OPPOSITE_DIRECTION[phrase], 1)


def validate_checkpoint_payload(payload: Any) -> tuple[dict, P5B4Tokenizer]:
    """Validate checkpoint metadata and reconstruct its frozen tokenizer."""
    if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError("unsupported or missing P5-B4 checkpoint format")
    config = payload.get("model_config")
    if not isinstance(config, dict) or set(config) != MODEL_CONFIG_KEYS:
        raise ValueError("checkpoint model_config must contain the exact required fields")
    if any(isinstance(v, bool) or not isinstance(v, int) for v in config.values()):
        raise ValueError("all model_config values must be integers")
    if config["vocab_size"] < 2 or config["frames"] != 8 or config["image_size"] != 32:
        raise ValueError("checkpoint dimensions do not match the bounded P5-B4 pilot")
    tokenizer = P5B4Tokenizer.from_dict(payload.get("tokenizer", {}))
    if tokenizer.vocab_size != config["vocab_size"]:
        raise ValueError("checkpoint tokenizer size does not match model_config")
    if config["pad_token_id"] != tokenizer.PAD_ID:
        raise ValueError("checkpoint padding ID does not match tokenizer")
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict) or not metadata.get("experiment_id") or not metadata.get("source_commit"):
        raise ValueError("checkpoint metadata needs experiment_id and source_commit")
    state = payload.get("model_state_dict")
    if not isinstance(state, dict) or not state:
        raise ValueError("checkpoint is missing model_state_dict")
    return config, tokenizer


def build_model_from_checkpoint(payload: dict) -> tuple[P5B4TextToMotion, P5B4Tokenizer]:
    """Build CPU model and load weights strictly; never initialize fallback weights."""
    config, tokenizer = validate_checkpoint_payload(payload)
    model = P5B4TextToMotion(**config).cpu()
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    return model, tokenizer


def bootstrap_mean_ci(values: list[float], *, seed: int, rounds: int = 1000) -> dict:
    if not values:
        return {"mean": None, "ci95_low": None, "ci95_high": None, "n": 0}
    rng = random.Random(seed)
    means = []
    for _ in range(rounds):
        sample = [values[rng.randrange(len(values))] for _ in values]
        means.append(sum(sample) / len(sample))
    means.sort()
    return {
        "mean": sum(values) / len(values),
        "ci95_low": means[int(0.025 * rounds)],
        "ci95_high": means[min(rounds - 1, int(0.975 * rounds))],
        "n": len(values),
    }


def _pad_token_rows(rows: list[list[int]]) -> torch.Tensor:
    if not rows or any(not row for row in rows):
        raise ValueError("token rows must be non-empty")
    result = torch.zeros((len(rows), max(map(len, rows))), dtype=torch.long)
    for index, row in enumerate(rows):
        result[index, :len(row)] = torch.tensor(row, dtype=torch.long)
    return result


def evaluate_model(
    model: P5B4TextToMotion,
    tokenizer: P5B4Tokenizer,
    examples: list[dict],
    frame_loader: MOViAFrameLoader,
    *,
    batch_size: int = 4,
    threshold: float = 0.5,
    seed: int = 17,
) -> dict:
    """Evaluate only supplied validation examples, preserving sequential order."""
    if not examples or any(item.get("split") != "validation" for item in examples):
        raise ValueError("evaluation accepts non-empty official validation examples only")
    dataset = P5B4VideoDataset(examples, frame_loader, "validation")
    loader = build_p5b4_dataloader(dataset, batch_size, weighted_training=False)
    original_maes: list[float] = []
    flipped_maes: list[float] = []
    baseline_maes: list[float] = []
    all_visibility_probabilities = []
    all_visibility_targets = []
    per_example = []
    cursor = 0

    model.eval()
    with torch.inference_mode():
        for batch in loader:
            current = examples[cursor:cursor + len(batch["token_ids"])]
            prediction = model(batch["token_ids"])
            original_batch_mae = []
            for index, item in enumerate(current):
                mask = batch["visibility_target"][index:index + 1]
                pred = prediction["trajectory"][index:index + 1]
                target = batch["trajectory_target"][index:index + 1]
                mae = masked_trajectory_mae(pred, target, mask)
                baseline = masked_trajectory_mae(torch.full_like(target, 0.5), target, mask)
                original_maes.append(mae)
                baseline_maes.append(baseline)
                original_batch_mae.append(mae)
                try:
                    flipped_caption = flip_direction_caption(item["caption"])
                    flipped_ids = tokenizer.encode(flipped_caption)
                    flipped_tokens = _pad_token_rows([flipped_ids])
                    flipped_prediction = model(flipped_tokens)
                    flipped_mae = masked_trajectory_mae(
                        flipped_prediction["trajectory"], target, mask
                    )
                    flipped_maes.append(flipped_mae)
                    flip_status = "evaluated"
                except ValueError as exc:
                    flipped_mae = None
                    flip_status = str(exc)
                per_example.append({
                    "clip_index": int(item["clip_index"]),
                    "object_id": int(item["object_id"]),
                    "caption": item["caption"],
                    "trajectory_mae": mae,
                    "center_baseline_mae": baseline,
                    "direction_flip_mae": flipped_mae,
                    "direction_flip_status": flip_status,
                })
            all_visibility_probabilities.append(prediction["visibility"].cpu())
            all_visibility_targets.append(batch["visibility_target"].cpu())
            cursor += len(current)

    if cursor != len(examples):
        raise RuntimeError("evaluation loader did not forward every validation example")
    visibility = visibility_metrics(
        torch.cat(all_visibility_probabilities, dim=0),
        torch.cat(all_visibility_targets, dim=0),
        threshold=threshold,
    )
    paired_deltas = [flip - original for flip, original in zip(flipped_maes, original_maes)]
    return {
        "examples_evaluated": len(examples),
        "visible_points_evaluated": int(sum(
            sum(bool(v) for v in item["visibility"]) for item in examples
        )),
        "trajectory_mae": bootstrap_mean_ci(original_maes, seed=seed),
        "center_baseline_mae": bootstrap_mean_ci(baseline_maes, seed=seed),
        "visibility": visibility,
        "direction_flip_minus_original_mae": bootstrap_mean_ci(paired_deltas, seed=seed),
        "direction_flip_evaluated": len(flipped_maes),
        "direction_flip_skipped": len(examples) - len(flipped_maes),
        "per_example": per_example,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--audit-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-clips", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--visibility-threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--data-dir", default="gs://kubric-public/tfds")
    args = parser.parse_args()

    if args.validation_clips != 16:
        parser.error("the P5-B4 pilot is fixed to the audited 16-clip validation prefix")
    if args.batch_size < 1 or not 0 <= args.visibility_threshold <= 1:
        parser.error("invalid batch size or visibility threshold")
    if not args.checkpoint.is_file() or not args.audit_report.is_file():
        parser.error("checkpoint and audit report must both exist")
    audit_bytes = args.audit_report.read_bytes()
    report = json.loads(audit_bytes)
    if "test" in report or "test_split" in report:
        parser.error("audit report must not contain a test split")
    safeguards = report.get("safeguards", {})
    if safeguards.get("tfds_test_split_accessed") is not False:
        parser.error("audit report does not confirm test-split isolation")

    # weights_only=True prevents arbitrary pickle execution from checkpoint files.
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model, tokenizer = build_model_from_checkpoint(payload)
    train_records = report.get("train", {}).get("track_examples")
    if not isinstance(train_records, list) or not train_records:
        parser.error("audit report is missing complete training track examples")
    tokenizer_from_train = P5B4Tokenizer.from_training_examples(train_records)
    if tokenizer_from_train.to_dict() != tokenizer.to_dict():
        parser.error("checkpoint tokenizer does not match the train-only audit vocabulary")

    all_examples = build_track_examples_from_audit_report(report, tokenizer, frame_count=8)
    validation_examples = [item for item in all_examples if item["split"] == "validation"]
    clip_ids = sorted({int(item["clip_index"]) for item in validation_examples})
    if not clip_ids or len(clip_ids) > args.validation_clips or any(
        index < 0 or index >= args.validation_clips for index in clip_ids
    ):
        parser.error("validation examples exceed the configured official prefix")
    if len(clip_ids) != args.validation_clips:
        parser.error("audit report must cover the complete 16-clip official validation prefix")

    frame_loader = MOViAFrameLoader(
        {"train": 1, "validation": args.validation_clips},
        frame_count=8, image_size=32, data_dir=args.data_dir, cache_size=16,
    )
    results = evaluate_model(
        model, tokenizer, validation_examples, frame_loader,
        batch_size=args.batch_size, threshold=args.visibility_threshold, seed=args.seed,
    )
    checkpoint_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    report_out = {
        "phase": "P5-B4C",
        "status": "INFERENCE_ONLY_EVALUATION_COMPLETE",
        "dataset": "movi_a/128x128",
        "split": "official_validation",
        "validation_clip_count": len(clip_ids),
        "validation_clip_indices": clip_ids,
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_metadata": payload["metadata"],
        "audit_report_sha256": hashlib.sha256(audit_bytes).hexdigest(),
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "model_config": payload["model_config"],
        "seed": args.seed,
        "software": {"torch": torch.__version__},
        "results": results,
        "safeguards": {
            "training_performed": False,
            "optimizer_created": False,
            "backward_pass_performed": False,
            "checkpoint_written_or_modified": False,
            "tfds_test_split_accessed": False,
            "splits_read": ["train (tokenizer vocabulary only)", "validation (evaluation only)"],
        },
        "limitations": [
            "MOVi-A is synthetic and does not establish real-world generalization.",
            "A 16-clip validation prefix is diagnostic, not a final benchmark.",
            "Direction-flip deltas measure sensitivity, not proof of causal language understanding.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report_out, indent=2) + "\n")
    print(json.dumps({
        "status": report_out["status"],
        "examples_evaluated": results["examples_evaluated"],
        "trajectory_mae": results["trajectory_mae"],
        "visibility_f1": results["visibility"]["f1"],
        "report": str(args.output),
        "safeguards": report_out["safeguards"],
    }, indent=2))


if __name__ == "__main__":
    main()
