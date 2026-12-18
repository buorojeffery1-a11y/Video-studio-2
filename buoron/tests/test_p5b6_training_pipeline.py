import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from buoron_core.p5b4_tokenizer import P5B4Tokenizer
from buoron_core.text_to_motion import P5B4TextToMotion
from buoron_core.p5b6_model import P5B6TextToVideo
from train_p5b6_appearance import build_model, evaluate_batch, load_checkpoint


class P5B6TrainingPipelineTests(unittest.TestCase):
    def test_checkpoint_loader_and_backbone_transfer(self):
        tokenizer = P5B4Tokenizer({"<pad>": 0, "<unk>": 1, "bird": 2})
        config = {
            "vocab_size": tokenizer.vocab_size, "pad_token_id": 0,
            "frames": 2, "image_size": 32, "width": 16, "heads": 4,
        }
        backbone = P5B4TextToMotion(**config)
        payload = {
            "format": "p5b4-checkpoint-v1",
            "model_config": config,
            "tokenizer": tokenizer.to_dict(),
            "model_state_dict": backbone.state_dict(),
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pilot.pt"
            torch.save(payload, path)
            _, parts, digest = load_checkpoint(path)
            self.assertEqual(parts["tokenizer"].vocab_size, tokenizer.vocab_size)
            self.assertEqual(len(digest), 64)
            model = build_model(parts)
            for key, value in backbone.state_dict().items():
                self.assertTrue(torch.equal(model.backbone.state_dict()[key], value))

    def test_batch_evaluation_checks_shape_and_losses(self):
        torch.manual_seed(4)
        model = P5B6TextToVideo(
            backbone_config={
                "vocab_size": 8, "pad_token_id": 0, "frames": 2,
                "image_size": 32, "width": 16, "heads": 4,
            },
            image_size=32,
        ).eval()
        batch = {
            "token_ids": torch.tensor([[2, 3], [4, 0]], dtype=torch.long),
            "video_target": torch.rand(2, 2, 3, 32, 32),
        }
        losses = evaluate_batch(model, batch)
        self.assertEqual(set(losses), {"total", "pixel", "temporal_difference", "spatial_gradient"})
        self.assertTrue(all(torch.isfinite(torch.tensor(value)) for value in losses.values()))

    def test_training_approval_phrase_is_specific(self):
        from train_p5b6_appearance import APPROVAL_PHRASE, MAX_STEPS
        self.assertEqual(APPROVAL_PHRASE, "I_APPROVE_P5B6_APPEARANCE_TRAINING")
        self.assertEqual(MAX_STEPS, 100)


if __name__ == "__main__":
    unittest.main()
