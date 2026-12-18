#!/usr/bin/env python3
"""Guarded P5-B4 controlled training runner.

Default invocation is a data/model dry run. Optimizer steps and checkpoint
creation require the explicit --execute-training switch. The runner is
bounded to 64 MOVi-A train clips, 16 official validation clips, CPU, seed 17,
and at most 300 optimizer steps. It never requests the TFDS test split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from buoron_core.movi_a_frames import MOViAFrameLoader
from buoron_core.movi_track_dataset import build_track_examples_from_audit_report
from buoron_core.p5b4_metrics import masked_trajectory_mae, visibility_metrics
from buoron_core.p5b4_tokenizer import P5B4Tokenizer
from buoron_core.p5b4_training_data import P5B4VideoDataset, build_p5b4_dataloader
from buoron_core.text_to_motion import P5B4TextToMotion, masked_trajectory_loss

TRAIN_CLIPS = 64
VALIDATION_CLIPS = 16
MAX_STEPS = 300
BATCH_SIZE = 4
SEED = 17
MODEL_WIDTH = 64
MODEL_HEADS = 4
LEARNING_RATE = 1e-3


def set_deterministic_seed(seed: int = SEED) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_audit_and_examples(audit_path: Path):
    raw = audit_path.read_bytes()
    report = json.loads(raw)
    safeguards = report.get("safeguards", {})
    if safeguards.get("tfds_test_split_accessed") is not False:
        raise ValueError("audit report must explicitly confirm test-split isolation")
    if "test" in report or "test_split" in report:
        raise ValueError("audit report must not contain test-split data")
    train_records = report.get("train", {}).get("track_examples")
    validation_records = report.get("official_validation", {}).get("track_examples")
    if not isinstance(train_records, list) or not train_records:
        raise ValueError("audit report is missing training track examples")
    if not isinstance(validation_records, list) or not validation_records:
        raise ValueError("audit report is missing official validation track examples")
    if len(train_records) != report["train"].get("captioned_object_tracks"):
        raise ValueError("training track count does not match audit summary")
    if len(validation_records) != report["official_validation"].get("captioned_object_tracks"):
        raise ValueError("validation track count does not match audit summary")

    tokenizer = P5B4Tokenizer.from_training_examples(train_records)
    examples = build_track_examples_from_audit_report(report, tokenizer, frame_count=8)
    train = [item for item in examples if item["split"] == "train"]
    validation = [item for item in examples if item["split"] == "validation"]
    if not train or not validation:
        raise ValueError("both train and validation examples are required")
    train_clips = {int(item["clip_index"]) for item in train}
    validation_clips = {int(item["clip_index"]) for item in validation}
    if not train_clips or any(i < 0 or i >= TRAIN_CLIPS for i in train_clips):
        raise ValueError("training examples exceed the first 64 training clips")
    if validation_clips != set(range(VALIDATION_CLIPS)):
        raise ValueError("validation examples must cover exactly the first 16 official clips")
    return report, raw, tokenizer, train, validation


def make_model_config(tokenizer: P5B4Tokenizer) -> dict[str, int]:
    return {
        "vocab_size": tokenizer.vocab_size,
        "pad_token_id": tokenizer.PAD_ID,
        "frames": 8,
        "image_size": 32,
        "width": MODEL_WIDTH,
        "heads": MODEL_HEADS,
    }


def compute_training_loss(prediction: dict, batch: dict) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    trajectory = masked_trajectory_loss(
        prediction["trajectory"], batch["trajectory_target"], batch["visibility_target"]
    )
    visibility = F.binary_cross_entropy(
        prediction["visibility"].clamp(1e-6, 1.0 - 1e-6), batch["visibility_target"]
    )
    video = F.l1_loss(prediction["video"], batch["video_target"])
    total = trajectory + visibility + video
    parts = {"trajectory": trajectory, "visibility": visibility, "video": video}
    if not torch.isfinite(total):
        raise FloatingPointError("non-finite training loss; stopping immediately")
    return total, parts


def _make_data(report, tokenizer, data_dir: str):
    examples = build_track_examples_from_audit_report(report, tokenizer, frame_count=8)
    train = [item for item in examples if item["split"] == "train"]
    validation = [item for item in examples if item["split"] == "validation"]
    frame_loader = MOViAFrameLoader(
        {"train": TRAIN_CLIPS, "validation": VALIDATION_CLIPS},
        frame_count=8, image_size=32, data_dir=data_dir, cache_size=16,
    )
    train_dataset = P5B4VideoDataset(train, frame_loader, "train")
    validation_dataset = P5B4VideoDataset(validation, frame_loader, "validation")
    generator = torch.Generator().manual_seed(SEED)
    train_loader = build_p5b4_dataloader(
        train_dataset, BATCH_SIZE, weighted_training=True, generator=generator
    )
    validation_loader = build_p5b4_dataloader(
        validation_dataset, BATCH_SIZE, weighted_training=False
    )
    return train, validation, frame_loader, train_loader, validation_loader


def run_dry_run(audit_path: Path, data_dir: str) -> dict[str, Any]:
    """Load one batch from each allowed split and verify model/loss shapes only."""
    set_deterministic_seed(SEED)
    report, raw, tokenizer, train, validation = load_audit_and_examples(audit_path)
    _, _, _, train_loader, validation_loader = _make_data(report, tokenizer, data_dir)
    config = make_model_config(tokenizer)
    model = P5B4TextToMotion(**config).cpu()
    batches = {}
    with torch.inference_mode():
        for name, loader in (("train", train_loader), ("validation", validation_loader)):
            batch = next(iter(loader))
            prediction = model(batch["token_ids"])
            if prediction["trajectory"].shape != batch["trajectory_target"].shape:
                raise RuntimeError(f"{name} trajectory shape mismatch")
            if prediction["visibility"].shape != batch["visibility_target"].shape:
                raise RuntimeError(f"{name} visibility shape mismatch")
            if prediction["video"].shape != batch["video_target"].shape:
                raise RuntimeError(f"{name} video shape mismatch")
            batches[name] = {
                "batch_size": int(batch["token_ids"].shape[0]),
                "video_shape": list(batch["video_target"].shape),
                "trajectory_shape": list(batch["trajectory_target"].shape),
                "visibility_shape": list(batch["visibility_target"].shape),
            }
    return {
        "status": "DRY_RUN_PASSED",
        "training_performed": False,
        "optimizer_created": False,
        "checkpoint_written": False,
        "train_examples": len(train),
        "validation_examples": len(validation),
        "train_clip_limit": TRAIN_CLIPS,
        "validation_clip_count": VALIDATION_CLIPS,
        "max_optimizer_steps": MAX_STEPS,
        "seed": SEED,
        "model_config": config,
        "batches": batches,
        "audit_report_sha256": hashlib.sha256(raw).hexdigest(),
        "tfds_test_split_accessed": False,
    }


def _validate_epoch(model, loader) -> dict[str, float]:
    model.eval()
    totals = {"total": 0.0, "trajectory": 0.0, "visibility": 0.0, "video": 0.0}
    count = 0
    maes = []
    probabilities = []
    targets = []
    with torch.inference_mode():
        for batch in loader:
            prediction = model(batch["token_ids"])
            total, parts = compute_training_loss(prediction, batch)
            size = int(batch["token_ids"].shape[0])
            totals["total"] += float(total.item()) * size
            for key, value in parts.items():
                totals[key] += float(value.item()) * size
            count += size
            maes.append(masked_trajectory_mae(
                prediction["trajectory"], batch["trajectory_target"], batch["visibility_target"]
            ))
            probabilities.append(prediction["visibility"].cpu())
            targets.append(batch["visibility_target"].cpu())
    if count == 0:
        raise RuntimeError("validation loader produced no examples")
    vis = visibility_metrics(torch.cat(probabilities), torch.cat(targets))
    return {
        **{f"{key}_loss": value / count for key, value in totals.items()},
        "trajectory_mae": sum(maes) / len(maes),
        "visibility_precision": float(vis["precision"]),
        "visibility_recall": float(vis["recall"]),
        "visibility_f1": float(vis["f1"]),
        "validation_examples": count,
    }


def run_training(
    audit_path: Path,
    output_checkpoint: Path,
    output_report: Path,
    source_commit: str,
    data_dir: str,
) -> dict[str, Any]:
    """Execute only when the CLI's explicit training gate has been supplied."""
    if not source_commit.strip():
        raise ValueError("--source-commit is required for reproducibility")
    set_deterministic_seed(SEED)
    report, raw, tokenizer, train, validation = load_audit_and_examples(audit_path)
    _, _, _, train_loader, validation_loader = _make_data(report, tokenizer, data_dir)
    config = make_model_config(tokenizer)
    model = P5B4TextToMotion(**config).cpu()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    history = []
    validation_history = []
    iterator = iter(train_loader)

    for step in range(1, MAX_STEPS + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        prediction = model(batch["token_ids"])
        loss, parts = compute_training_loss(prediction, batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if step == 1 or step % 25 == 0 or step == MAX_STEPS:
            if not all(math.isfinite(float(value.item())) for value in parts.values()):
                raise FloatingPointError("non-finite component loss; stopping")
            history.append({
                "step": step,
                "total_loss": float(loss.item()),
                "trajectory_loss": float(parts["trajectory"].item()),
                "visibility_loss": float(parts["visibility"].item()),
                "video_loss": float(parts["video"].item()),
            })
            # Validation snapshots are inference-only and never feed optimizer updates.
            validation_snapshot = _validate_epoch(model, validation_loader)
            validation_history.append({"step": step, **validation_snapshot})

    if not validation_history:
        raise RuntimeError("training completed without a validation snapshot")
    validation_metrics = {
        key: value for key, value in validation_history[-1].items() if key != "step"
    }
    metadata = {
        "experiment_id": "p5b4-controlled-pilot-seed-17",
        "source_commit": source_commit,
        "seed": SEED,
        "optimizer_steps": MAX_STEPS,
        "train_clip_limit": TRAIN_CLIPS,
        "validation_clip_count": VALIDATION_CLIPS,
        "audit_report_sha256": hashlib.sha256(raw).hexdigest(),
        "training_examples": len(train),
        "validation_examples": len(validation),
    }
    payload = {
        "format": "p5b4-checkpoint-v1",
        "model_config": config,
        "tokenizer": tokenizer.to_dict(),
        "model_state_dict": model.state_dict(),
        "metadata": metadata,
    }
    output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_checkpoint)
    result = {
        "status": "TRAINING_COMPLETE_RESEARCH_ONLY",
        "training_history": history,
        "validation_history": validation_history,
        "validation": validation_metrics,
        "checkpoint": str(output_checkpoint),
        "metadata": metadata,
        "safeguards": {
            "training_performed": True,
            "optimizer_steps": MAX_STEPS,
            "tfds_test_split_accessed": False,
            "validation_used_for_optimizer_updates": False,
            "production_promotion": False,
        },
        "limitations": [
            "A single 64/16-clip pilot is diagnostic, not a general capability claim.",
            "Direction control must be checked separately with the inference-only evaluator.",
        ],
    }
    output_report.parent.mkdir(parents=True, exist_ok=True)
    output_report.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-report", type=Path, required=True)
    parser.add_argument("--data-dir", default="gs://kubric-public/tfds")
    parser.add_argument("--output-checkpoint", type=Path, default=Path("artifacts/p5b4-pilot.pt"))
    parser.add_argument("--output-report", type=Path, default=Path("artifacts/p5b4-training-report.json"))
    parser.add_argument("--source-commit", default="")
    parser.add_argument(
        "--execute-training", action="store_true",
        help="Explicitly enable the 300-step CPU training experiment; otherwise run a dry run.",
    )
    args = parser.parse_args()
    if args.execute_training:
        result = run_training(
            args.audit_report, args.output_checkpoint, args.output_report,
            args.source_commit, args.data_dir,
        )
    else:
        result = run_dry_run(args.audit_report, args.data_dir)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
