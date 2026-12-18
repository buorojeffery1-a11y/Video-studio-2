#!/usr/bin/env python3
"""Read-only P5-B4 integration smoke using real MOVi-A train/validation clips."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from audit_movi_p5b4a_trajectory_data import load_split
from audit_movi_p5b4a2_track_level import summarize
from buoron_core.movi_a_frames import MOViAFrameLoader
from buoron_core.movi_track_dataset import build_track_examples_from_audit_report
from buoron_core.p5b4_tokenizer import P5B4Tokenizer
from buoron_core.p5b4_training_data import P5B4VideoDataset, build_p5b4_dataloader
from buoron_core.text_to_motion import P5B4TextToMotion
import torch


def select_distinct_clip_examples(examples, limit: int = 4) -> list[dict]:
    selected = []
    seen_clips = set()
    for item in examples:
        clip_index = int(item["clip_index"])
        if clip_index in seen_clips:
            continue
        selected.append(item)
        seen_clips.add(clip_index)
        if len(selected) >= limit:
            break
    return selected


def build_runner_audit_report(train_rows: list[dict], validation_rows: list[dict]) -> dict:
    """Build the complete train/validation-only report consumed by the dry-run runner."""
    train_keys = {(row["split"], row["clip_index"]) for row in train_rows}
    validation_keys = {(row["split"], row["clip_index"]) for row in validation_rows}
    if not train_keys or not validation_keys:
        raise ValueError("both train and official-validation rows are required")
    if not train_keys.isdisjoint(validation_keys):
        raise ValueError("train and official-validation clip keys overlap")
    if any(split != "train" for split, _ in train_keys):
        raise ValueError("training rows contain a non-training split")
    if any(split != "validation" for split, _ in validation_keys):
        raise ValueError("official-validation rows contain a different split")

    return {
        "dataset": "movi_a/128x128",
        "train": summarize(train_rows),
        "official_validation": summarize(validation_rows),
        "safeguards": {
            "training_performed": False,
            "model_loaded_or_created": False,
            "optimizer_created": False,
            "checkpoint_written_or_modified": False,
            "tfds_test_split_accessed": False,
            "splits_read": ["train", "validation"],
        },
    }


def check_batch(batch, model, split: str, selected_examples: list[dict]) -> dict:
    batch_size = int(batch["video_target"].shape[0])
    if batch["video_target"].shape != (batch_size, 8, 3, 32, 32):
        raise RuntimeError(f"{split}: unexpected video batch shape {tuple(batch['video_target'].shape)}")
    if batch["trajectory_target"].shape != (batch_size, 8, 2):
        raise RuntimeError(f"{split}: unexpected trajectory shape {tuple(batch['trajectory_target'].shape)}")
    if batch["visibility_target"].shape != (batch_size, 8, 1):
        raise RuntimeError(f"{split}: unexpected visibility shape {tuple(batch['visibility_target'].shape)}")
    with torch.inference_mode():
        prediction = model(batch["token_ids"])
    expected = {
        "video": batch["video_target"].shape,
        "trajectory": batch["trajectory_target"].shape,
        "visibility": batch["visibility_target"].shape,
    }
    for key, shape in expected.items():
        if prediction[key].shape != shape:
            raise RuntimeError(
                f"{split}: model {key} output {tuple(prediction[key].shape)} "
                f"does not match target {tuple(shape)}"
            )
        if not torch.isfinite(prediction[key]).all():
            raise RuntimeError(f"{split}: model produced non-finite {key} values")
    return {
        "split": split,
        "examples_forwarded": batch_size,
        "distinct_clips_forwarded": len({int(item["clip_index"]) for item in selected_examples}),
        "token_shape": list(batch["token_ids"].shape),
        "video_shape": list(batch["video_target"].shape),
        "trajectory_shape": list(batch["trajectory_target"].shape),
        "visibility_shape": list(batch["visibility_target"].shape),
        "model_forward": "passed",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-clips", type=int, default=64)
    parser.add_argument("--validation-clips", type=int, default=16)
    parser.add_argument(
        "--audit-report",
        type=Path,
        default=None,
        help="Optional path for the complete train/validation-only track report used by the guarded dry-run runner.",
    )
    args = parser.parse_args()
    if args.train_clips < 2 or args.validation_clips < 2:
        parser.error("both split prefixes must contain at least two clips")

    print("Loading only MOVi-A train and official validation prefixes.", flush=True)
    train_rows = load_split("train", args.train_clips)
    validation_rows = load_split("validation", args.validation_clips)
    report = build_runner_audit_report(train_rows, validation_rows)

    train_records = report["train"]["track_examples"]
    if not train_records:
        raise RuntimeError("sampled train prefix produced no captioned object tracks")
    if not report["official_validation"]["track_examples"]:
        raise RuntimeError("sampled official-validation prefix produced no captioned object tracks")

    if args.audit_report is not None:
        args.audit_report.parent.mkdir(parents=True, exist_ok=True)
        args.audit_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(
            json.dumps({
                "audit_report_written": str(args.audit_report),
                "train_captioned_tracks": len(train_records),
                "validation_captioned_tracks": len(report["official_validation"]["track_examples"]),
                "tfds_test_split_accessed": False,
            }),
            flush=True,
        )

    tokenizer = P5B4Tokenizer.from_training_examples(train_records)
    examples = build_track_examples_from_audit_report(report, tokenizer, frame_count=8)
    train_examples = [item for item in examples if item["split"] == "train"]
    validation_examples = [item for item in examples if item["split"] == "validation"]
    if not train_examples or not validation_examples:
        raise RuntimeError("track adapter produced an empty split")

    frame_loader = MOViAFrameLoader({
        "train": args.train_clips,
        "validation": args.validation_clips,
    }, frame_count=8, image_size=32, cache_size=4)

    selected_train = select_distinct_clip_examples(train_examples)
    selected_validation = select_distinct_clip_examples(validation_examples)
    if len(selected_train) < 2 or len(selected_validation) < 2:
        raise RuntimeError("each split needs at least two distinct clips for the multi-clip smoke")
    train_dataset = P5B4VideoDataset(selected_train, frame_loader, "train")
    validation_dataset = P5B4VideoDataset(selected_validation, frame_loader, "validation")
    train_batch = next(iter(build_p5b4_dataloader(
        train_dataset, batch_size=4, weighted_training=False
    )))
    validation_batch = next(iter(build_p5b4_dataloader(
        validation_dataset, batch_size=4, weighted_training=False
    )))

    model = P5B4TextToMotion(
        vocab_size=tokenizer.vocab_size,
        pad_token_id=tokenizer.PAD_ID,
        frames=8,
        image_size=32,
        width=16,
        heads=4,
    ).cpu().eval()

    checks = [
        check_batch(train_batch, model, "train", selected_train),
        check_batch(validation_batch, model, "official_validation", selected_validation),
    ]
    result = {
        "status": "READ_ONLY_REAL_MOVI_PIPELINE_SMOKE_PASSED",
        "dataset": "movi_a/128x128",
        "train_clips_read": len(train_rows),
        "official_validation_clips_read": len(validation_rows),
        "train_captioned_tracks": len(train_records),
        "official_validation_captioned_tracks": len(report["official_validation"]["track_examples"]),
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "train_model_examples_checked": len(train_batch["token_ids"]),
        "validation_model_examples_checked": len(validation_batch["token_ids"]),
        "validation_unknown_token_count": sum(
            len(tokenizer.unknown_tokens(example["caption"]))
            for example in validation_examples
        ),
        "validation_unknown_tokens": sorted({
            token
            for example in validation_examples
            for token in tokenizer.unknown_tokens(example["caption"])
        }),
        "checks": checks,
        "safeguards": {
            "training_performed": False,
            "optimizer_created": False,
            "checkpoint_written_or_modified": False,
            "tfds_test_split_accessed": False,
            "splits_read": ["train", "validation"],
        },
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
