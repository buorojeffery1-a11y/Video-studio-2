import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from buoron_core.p5b6_appearance import (
    P5B6AppearanceDecoder, p5b6_reconstruction_loss, spatial_gradient_loss,
    temporal_consistency_loss, temporal_difference_loss,
)
from buoron_core.p5b6_model import P5B6TextToVideo


class P5B6AppearanceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)

    def test_decoder_shapes_ranges_and_gradient_flow(self):
        decoder = P5B6AppearanceDecoder(width=16, image_size=32)
        latent = torch.randn(2, 4, 16, requires_grad=True)
        controls = torch.rand(2, 4, 4, 32, 32)
        video = decoder(latent, controls)
        self.assertEqual(tuple(video.shape), (2, 4, 3, 32, 32))
        self.assertTrue(torch.isfinite(video).all())
        self.assertGreaterEqual(float(video.min()), 0.0)
        self.assertLessEqual(float(video.max()), 1.0)
        video.mean().backward()
        self.assertIsNotNone(latent.grad)
        self.assertIsNotNone(decoder.temporal_fusion[0].weight.grad)

    def test_temporal_loss_handles_single_frame_and_changes(self):
        still = torch.zeros(1, 1, 3, 8, 8)
        changing = torch.stack((torch.zeros(3, 8, 8), torch.ones(3, 8, 8))).unsqueeze(0)
        self.assertEqual(float(temporal_consistency_loss(still)), 0.0)
        self.assertGreater(float(temporal_consistency_loss(changing)), 0.0)

    def test_temporal_difference_loss_preserves_target_motion(self):
        target = torch.zeros(1, 3, 3, 8, 8)
        target[:, 1:] = 0.4
        self.assertAlmostEqual(float(temporal_difference_loss(target, target)), 0.0, places=7)
        self.assertGreater(float(temporal_difference_loss(torch.zeros_like(target), target)), 0.0)

    def test_spatial_gradient_loss_is_zero_for_identical_video(self):
        video = torch.rand(2, 3, 3, 16, 16)
        self.assertAlmostEqual(float(spatial_gradient_loss(video, video)), 0.0, places=7)

    def test_composite_reconstruction_loss_is_differentiable(self):
        prediction = torch.rand(2, 3, 3, 16, 16, requires_grad=True)
        target = torch.rand_like(prediction)
        total, parts = p5b6_reconstruction_loss(prediction, target)
        self.assertEqual(set(parts), {"pixel", "temporal_difference", "spatial_gradient"})
        self.assertTrue(torch.isfinite(total))
        total.backward()
        self.assertIsNotNone(prediction.grad)
        with self.assertRaises(ValueError):
            p5b6_reconstruction_loss(prediction, target, temporal_weight=-1)

    def test_full_model_uses_new_appearance_decoder(self):
        model = P5B6TextToVideo(
            backbone_config={"vocab_size": 32, "frames": 4, "image_size": 16, "width": 16, "heads": 4},
            image_size=32,
        ).eval()
        result = model(torch.tensor([[1, 2, 3], [4, 5, 0]]))
        self.assertEqual(tuple(result["video"].shape), (2, 4, 3, 32, 32))
        self.assertEqual(tuple(result["trajectory"].shape), (2, 4, 2))
        self.assertTrue(torch.isfinite(result["video"]).all())

    def test_rejects_invalid_dimensions(self):
        with self.assertRaises(ValueError):
            P5B6AppearanceDecoder(width=12, image_size=32)
        with self.assertRaises(ValueError):
            P5B6AppearanceDecoder(width=16, image_size=30)


if __name__ == "__main__":
    unittest.main()
