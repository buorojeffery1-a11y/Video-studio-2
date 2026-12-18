#!/usr/bin/env python3
"""Guarded P5-B6 appearance preparation and optional training.

Default invocation performs a CPU dry run only: it loads the P5-B4 pilot
checkpoint, builds one train and validation batch, runs P5-B6 inference, and
checks reconstruction losses. No optimizer is created and no checkpoint is
written. Training requires BOTH explicit command-line gates.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from buoron_core.movi_a_frames import MOViAFrameLoader
from buoron_core.movi_track_dataset import build_track_examples_from_audit_report
from buoron_core.p5b4_tokenizer import P5B4Tokenizer
from buoron_core.p5b4_training_data import P5B4VideoDataset, build_p5b4_dataloader
from buoron_core.p5b6_appearance import p5b6_reconstruction_loss
from buoron_core.p5b6_model import P5B6TextToVideo

SEED = 23
TRAIN_CLIP_LIMIT = 64
VALIDATION_CLIP_COUNT = 16
BATCH_SIZE = 2
MAX_STEPS = 100
LEARNING_RATE = 2e-4
APPROVAL_PHRASE = "I_APPROVE_P5B6_APPEARANCE_TRAINING"


def seed_everything() -> None:
    random.seed(SEED)
    torch.manual_seed(SEED)


def load_checkpoint(path: Path) -> tuple[dict, dict, str]:
    if not path.is_file():
        raise FileNotFoundError(f"P5-B4 checkpoint not found: {path}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict) or payload.get("format") != "p5b4-checkpoint-v1":
        raise ValueError("expected a p5b4-checkpoint-v1 pilot checkpoint")
    config = payload.get("model_config")
    state = payload.get("model_state_dict")
    tokenizer_data = payload.get("tokenizer")
    if not isinstance(config, dict) or not isinstance(state, dict) or not isinstance(tokenizer_data, dict):
        raise ValueError("checkpoint is missing model_config, model_state_dict, or tokenizer")
    tokenizer = P5B4Tokenizer.from_dict(tokenizer_data)
    if config.get("vocab_size") != tokenizer.vocab_size:
        raise ValueError("checkpoint vocabulary size does not match tokenizer")
    return payload, {"config": config, "state": state, "tokenizer": tokenizer}, digest


def load_data(audit_path: Path, data_dir: str, tokenizer: P5B4Tokenizer):
    raw = audit_path.read_bytes()
    report = json.loads(raw)
    safeguards = report.get("safeguards", {})
    if safeguards.get("tfds_test_split_accessed") is not False:
        raise ValueError("audit must explicitly confirm TFDS test split was not accessed")
    if "test" in report or "test_split" in report:
        raise ValueError("audit report must not include test-split content")
    train_records = report.get("train", {}).get("track_examples")
    validation_records = report.get("official_validation", {}).get("track_examples")
    if not isinstance(train_records, list) or not train_records:
        raise ValueError("audit report has no training track examples")
    if not isinstance(validation_records, list) or not validation_records:
        raise ValueError("audit report has no official validation track examples")
    if len(train_records) != report["train"].get("captioned_object_tracks"):
        raise ValueError("training track count does not match audit summary")
    if len(validation_records) != report["official_validation"].get("captioned_object_tracks"):
        raise ValueError("validation track count does not match audit summary")

    examples = build_track_examples_from_audit_report(report, tokenizer, frame_count=8)
    train = [item for item in examples if item["split"] == "train"]
    validation = [item for item in examples if item["split"] == "validation"]
    train_clips = {int(item["clip_index"]) for item in train}
    validation_clips = {int(item["clip_index"]) for item in validation}
    if not train or not train_clips or any(i < 0 or i >= TRAIN_CLIP_LIMIT for i in train_clips):
        raise ValueError("training data must stay within the first 64 MOVi-A train clips")
    if validation_clips != set(range(VALIDATION_CLIP_COUNT)):
        raise ValueError("validation must cover exactly the first 16 official validation clips")

    frame_loader = MOViAFrameLoader(
        {"train": TRAIN_CLIP_LIMIT, "validation": VALIDATION_CLIP_COUNT},
        frame_count=8, image_size=32, data_dir=data_dir, cache_size=16,
    )
    train_ds = P5B4VideoDataset(train, frame_loader, "train")
    validation_ds = P5B4VideoDataset(validation, frame_loader, "validation")
    generator = torch.Generator().manual_seed(SEED)
    train_loader = build_p5b4_dataloader(
        train_ds, BATCH_SIZE, weighted_training=True, generator=generator
    )
    validation_loader = build_p5b4_dataloader(
        validation_ds, BATCH_SIZE, weighted_training=False
    )
    return raw, train, validation, train_loader, validation_loader


def build_model(checkpoint_parts: dict) -> P5B6TextToVideo:
    config = dict(checkpoint_parts["config"])
    # The P5-B4 checkpoint was trained at 32px; retain that resolution for
    # target compatibility while the appearance decoder learns new RGB content.
    model = P5B6TextToVideo(backbone_config=config, image_size=32).cpu()
    model.load_p5b4_backbone(checkpoint_parts["state"], strict=True)
    return model


def evaluate_batch(model: P5B6TextToVideo, batch: dict) -> dict[str, float]:
    output = model(batch["token_ids"])
    prediction, target = output["video"], batch["video_target"]
    if prediction.shape != target.shape:
        raise RuntimeError(
            f"P5-B6 output {tuple(prediction.shape)} does not match target {tuple(target.shape)}"
        )
    total, parts = p5b6_reconstruction_loss(prediction, target)
    if not torch.isfinite(total):
        raise FloatingPointError("P5-B6 reconstruction loss is not finite")
    return {
        "total": float(total.item()),
        "pixel": float(parts["pixel"].item()),
        "temporal_difference": float(parts["temporal_difference"].item()),
        "spatial_gradient": float(parts["spatial_gradient"].item()),
    }


def run_dry_run(checkpoint_path: Path, audit_path: Path, data_dir: str) -> dict[str, Any]:
    seed_everything()
    _, parts, checkpoint_hash = load_checkpoint(checkpoint_path)
    audit_bytes, train, validation, train_loader, validation_loader = load_data(
        audit_path, data_dir, parts["tokenizer"]
    )
    model = build_model(parts).eval()
    batches = {}
    with torch.inference_mode():
        for split, loader in (("train", train_loader), ("validation", validation_loader)):
            batch = next(iter(loader))
            losses = evaluate_batch(model, batch)
            batches[split] = {
                "batch_size": int(batch["token_ids"].shape[0]),
                "target_shape": list(batch["video_target"].shape),
                "losses": losses,
            }
    return {
        "status": "P5B6_DRY_RUN_PASSED",
        "training_performed": False,
        "optimizer_created": False,
        "checkpoint_written": False,
        "checkpoint_sha256": checkpoint_hash,
        "audit_report_sha256": hashlib.sha256(audit_bytes).hexdigest(),
        "train_examples": len(train),
        "validation_examples": len(validation),
        "train_clip_limit": TRAIN_CLIP_LIMIT,
        "validation_clip_count": VALIDATION_CLIP_COUNT,
        "model_config": parts["config"],
        "appearance_image_size": 32,
        "batches": batches,
        "tfds_test_split_accessed": False,
        "limitations": [
            "A dry run validates data/model compatibility, not learned visual quality.",
            "The P5-B6 appearance decoder is newly initialized and has not been trained.",
        ],
    }


def run_training(checkpoint_path: Path, audit_path: Path, data_dir: str,
                 output_checkpoint: Path, output_report: Path) -> dict[str, Any]:
    seed_everything()
    _, parts, checkpoint_hash = load_checkpoint(checkpoint_path)
    audit_bytes, train, validation, train_loader, validation_loader = load_data(
        audit_path, data_dir, parts["tokenizer"]
    )
    model = build_model(parts)
    # Keep the already-trained text/motion backbone fixed during this first
    # appearance experiment; only the new decoder learns RGB reconstruction.
    for parameter in model.backbone.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.appearance.parameters(), lr=LEARNING_RATE)
    history = []
    iterator = iter(train_loader)

    for step in range(1, MAX_STEPS + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        output = model(batch["token_ids"])
        loss, parts_loss = p5b6_reconstruction_loss(output["video"], batch["video_target"])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite P5-B6 loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.appearance.parameters(), max_norm=1.0)
        optimizer.step()
        if step == 1 or step % 10 == 0 or step == MAX_STEPS:
            history.append({
                "step": step,
                "total": float(loss.item()),
                **{name: float(value.item()) for name, value in parts_loss.items()},
            })

    model.eval()
    validation_total = 0.0
    validation_count = 0
    with torch.inference_mode():
        for batch in validation_loader:
            output = model(batch["token_ids"])
            loss, _ = p5b6_reconstruction_loss(output["video"], batch["video_target"])
            count = int(batch["token_ids"].shape[0])
            validation_total += float(loss.item()) * count
            validation_count += count
    if validation_count == 0 or not math.isfinite(validation_total):
        raise RuntimeError("P5-B6 validation did not produce a finite result")

    output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format": "p5b6-appearance-checkpoint-v1",
        "backbone_format": "p5b4-checkpoint-v1",
        "backbone_config": parts["config"],
        "tokenizer": parts["tokenizer"].to_dict(),
        "p5b4_backbone_state_dict": model.backbone.state_dict(),
        "p5b6_appearance_state_dict": model.appearance.state_dict(),
        "metadata": {
            "seed": SEED, "optimizer_steps": MAX_STEPS,
            "source_p5b4_checkpoint_sha256": checkpoint_hash,
            "audit_report_sha256": hashlib.sha256(audit_bytes).hexdigest(),
            "train_examples": len(train), "validation_examples": len(validation),
        },
    }, output_checkpoint)
    result = {
        "status": "P5B6_RESEARCH_TRAINING_COMPLETE",
        "training_performed": True,
        "optimizer_steps": MAX_STEPS,
        "backbone_frozen": True,
        "validation_reconstruction_loss": validation_total / validation_count,
        "training_history": history,
        "checkpoint": str(output_checkpoint),
        "safeguards": {
            "train_clip_limit": TRAIN_CLIP_LIMIT,
            "validation_clip_count": VALIDATION_CLIP_COUNT,
            "tfds_test_split_accessed": False,
            "validation_used_for_optimizer_updates": False,
            "production_promotion": False,
        },
        "limitations": [
            "This small pilot cannot establish general text-to-video capability.",
            "Visual inspection and broader held-out evaluation remain required.",
        ],
    }
    output_report.parent.mkdir(parents=True, exist_ok=True)
    output_report.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p5b4-checkpoint", type=Path, required=True)
    parser.add_argument("--audit-report", type=Path, required=True)
    parser.add_argument("--data-dir", default="gs://kubric-public/tfds")
    parser.add_argument("--output-checkpoint", type=Path, default=Path("artifacts/p5b6-appearance-pilot.pt"))
    parser.add_argument("--output-report", type=Path, default=Path("artifacts/p5b6-appearance-report.json"))
    parser.add_argument("--execute-training", action="store_true")
    parser.add_argument("--approval", default="")
    args = parser.parse_args()

    if args.execute_training:
        if args.approval != APPROVAL_PHRASE:
            parser.error(
                "training is blocked unless --approval " + APPROVAL_PHRASE +
                " is supplied alongside --execute-training"
            )
        result = run_training(
            args.p5b4_checkpoint, args.audit_report, args.data_dir,
            args.output_checkpoint, args.output_report,
        )
    else:
        if args.approval:
            parser.error("--approval is only accepted with --execute-training")
        result = run_dry_run(args.p5b4_checkpoint, args.audit_report, args.data_dir)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
