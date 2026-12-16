import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from buoron_core.text_to_motion import P5B4TextToMotion, masked_trajectory_loss


class P5B4DTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = P5B4TextToMotion(
            32, frames=4, image_size=16, width=16, heads=4
        ).eval()

    def test_output_shapes_ranges_and_gradients(self):
        out = self.model(torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]]))
        self.assertEqual(tuple(out["video"].shape), (2, 4, 3, 16, 16))
        self.assertEqual(tuple(out["trajectory"].shape), (2, 4, 2))
        self.assertEqual(tuple(out["visibility"].shape), (2, 4, 1))
        self.assertTrue(torch.isfinite(out["video"]).all())
        self.assertGreaterEqual(float(out["video"].min()), 0.0)
        self.assertLessEqual(float(out["video"].max()), 1.0)
        (out["video"].mean() + out["trajectory"].mean()).backward()
        self.assertIsNotNone(self.model.token_embedding.weight.grad)
        self.assertIsNotNone(self.model.temporal_mixer.weight.grad)

    def test_right_padding_amount_does_not_change_prediction(self):
        short = self.model(torch.tensor([[1, 2, 3, 0]]))
        long = self.model(torch.tensor([[1, 2, 3, 0, 0, 0, 0]]))
        self.assertTrue(torch.allclose(short["video"], long["video"], atol=1e-6))
        self.assertTrue(torch.allclose(
            short["trajectory"], long["trajectory"], atol=1e-6
        ))

    def test_rejects_bad_padding_and_dimensions(self):
        with self.assertRaises(ValueError):
            self.model(torch.tensor([[1, 0, 2, 0]]))
        with self.assertRaises(ValueError):
            self.model(torch.tensor([[0, 0, 0]]))
        with self.assertRaises(ValueError):
            P5B4TextToMotion(16, width=15, heads=3)
        with self.assertRaises(ValueError):
            P5B4TextToMotion(16, width=2, heads=1)

    def test_spatial_heatmap_tracks_predicted_position(self):
        vis = torch.ones(1, 1, 1)
        left = P5B4TextToMotion._spatial_condition(
            torch.tensor([[[0.2, 0.5]]]), vis, 16, 16
        )
        right = P5B4TextToMotion._spatial_condition(
            torch.tensor([[[0.8, 0.5]]]), vis, 16, 16
        )
        self.assertGreater(
            float(left[0, 0, 2, 8, 3]), float(left[0, 0, 2, 8, 12])
        )
        self.assertGreater(
            float(right[0, 0, 2, 8, 12]), float(right[0, 0, 2, 8, 3])
        )

    def test_temporal_mixer_connects_neighboring_frames(self):
        x = torch.randn(1, 16, 4, 4, 4, requires_grad=True)
        y = self.model.temporal_mixer(x)
        y[:, :, 1].sum().backward()
        self.assertGreater(float(x.grad[:, :, 0].abs().sum()), 0.0)
        self.assertGreater(float(x.grad[:, :, 2].abs().sum()), 0.0)

    def test_forward_does_not_accept_ground_truth_tracks(self):
        with self.assertRaises(TypeError):
            self.model(torch.tensor([[1, 2]]), torch.zeros(1, 4, 2))

    def test_masked_trajectory_loss(self):
        pred = torch.tensor([[[0.2, 0.3], [0.8, 0.9]]], requires_grad=True)
        target = torch.tensor([[[0.2, 0.3], [0.0, 0.0]]])
        loss = masked_trajectory_loss(pred, target, torch.tensor([[1, 0]]))
        self.assertAlmostEqual(float(loss), 0.0, places=7)
        loss.backward()
        self.assertIsNotNone(pred.grad)
        empty = masked_trajectory_loss(pred, target, torch.zeros(1, 2))
        self.assertEqual(float(empty), 0.0)


if __name__ == "__main__":
    unittest.main()
