import unittest
import torch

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


if __name__ == "__main__":
    unittest.main()
