import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import train_p5b4_controlled as runner
from scripts.train_p5b4_controlled import (
    BATCH_SIZE,
    MAX_STEPS,
    SEED,
    TRAIN_CLIPS,
    VALIDATION_CLIPS,
    compute_training_loss,
    make_model_config,
)
from buoron_core.p5b4_tokenizer import P5B4Tokenizer
from buoron_core.text_to_motion import P5B4TextToMotion


class _FakeFrameLoader:
    def __call__(self, split, clip_index):
        return torch.zeros((8, 3, 32, 32), dtype=torch.float32)


def _audit_record(split, clip_index):
    return {
        "split": split,
        "clip_index": clip_index,
        "object_id": clip_index + 1,
        "caption": "a red cube moves right in the image",
        "centroid_path_normalized": [
            [0.1 + (index * 0.01), 0.2] for index in range(8)
        ],
    }


class P5B4ControlledTrainingRunnerTests(unittest.TestCase):
    def test_experiment_bounds_are_fixed(self):
        self.assertEqual(TRAIN_CLIPS, 64)
        self.assertEqual(VALIDATION_CLIPS, 16)
        self.assertEqual(MAX_STEPS, 300)
        self.assertEqual(BATCH_SIZE, 4)
        self.assertEqual(SEED, 17)

    def test_model_config_matches_checkpoint_contract(self):
        tokenizer = P5B4Tokenizer.from_training_examples([
            {"split": "train", "caption": "a red cube moves right in the image"}
        ])
        config = make_model_config(tokenizer)
        self.assertEqual(
            set(config),
            {"vocab_size", "pad_token_id", "frames", "image_size", "width", "heads"},
        )
        model = P5B4TextToMotion(**config)
        self.assertEqual(model.frames, 8)

    def test_combined_loss_is_finite_and_differentiable(self):
        batch_size, frames, image_size = 2, 8, 32
        prediction = {
            "trajectory": torch.full((batch_size, frames, 2), 0.4, requires_grad=True),
            "visibility": torch.full((batch_size, frames, 1), 0.7, requires_grad=True),
            "video": torch.full((batch_size, frames, 3, image_size, image_size), 0.5, requires_grad=True),
        }
        batch = {
            "trajectory_target": torch.full((batch_size, frames, 2), 0.6),
            "visibility_target": torch.ones((batch_size, frames, 1)),
            "video_target": torch.zeros((batch_size, frames, 3, image_size, image_size)),
        }
        total, parts = compute_training_loss(prediction, batch)
        self.assertTrue(torch.isfinite(total))
        self.assertEqual(set(parts), {"trajectory", "visibility", "video"})
        total.backward()
        self.assertIsNotNone(prediction["trajectory"].grad)
        self.assertIsNotNone(prediction["visibility"].grad)
        self.assertIsNotNone(prediction["video"].grad)

    def test_dry_run_checks_both_splits_without_training_or_checkpoint(self):
        report = {
            "safeguards": {"tfds_test_split_accessed": False},
            "train": {
                "captioned_object_tracks": 1,
                "track_examples": [_audit_record("train", 0)],
            },
            "official_validation": {
                "captioned_object_tracks": 16,
                "track_examples": [
                    _audit_record("validation", index) for index in range(16)
                ],
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            audit_path = Path(directory) / "audit.json"
            audit_path.write_text(json.dumps(report))
            with patch.object(
                runner, "MOViAFrameLoader",
                side_effect=lambda *args, **kwargs: _FakeFrameLoader(),
            ):
                result = runner.run_dry_run(audit_path, "unused-in-test")
        self.assertEqual(result["status"], "DRY_RUN_PASSED")
        self.assertFalse(result["training_performed"])
        self.assertFalse(result["optimizer_created"])
        self.assertFalse(result["checkpoint_written"])
        self.assertFalse(result["tfds_test_split_accessed"])
        self.assertEqual(result["batches"]["train"]["video_shape"], [1, 8, 3, 32, 32])
        self.assertEqual(result["batches"]["validation"]["video_shape"], [4, 8, 3, 32, 32])


if __name__ == "__main__":
    unittest.main()
