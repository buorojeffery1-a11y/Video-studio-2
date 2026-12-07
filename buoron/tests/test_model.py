import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from buoron_core import BuoronTinyMotion


class BuoronTinyMotionTests(unittest.TestCase):
    def test_output_shapes_and_finite_values(self):
        model = BuoronTinyMotion().eval()
        image = torch.rand(2, 3, 64, 64)
        time = torch.tensor([[0.25], [1.0]])
        with torch.no_grad():
            frame, flow, visibility = model(image, time)
        self.assertEqual(tuple(frame.shape), (2, 3, 64, 64))
        self.assertEqual(tuple(flow.shape), (2, 2, 64, 64))
        self.assertEqual(tuple(visibility.shape), (2, 1, 64, 64))
        self.assertTrue(torch.isfinite(frame).all())
        self.assertTrue(torch.isfinite(flow).all())
        self.assertTrue(torch.isfinite(visibility).all())
        self.assertGreaterEqual(float(visibility.min()), 0.0)
        self.assertLessEqual(float(visibility.max()), 1.0)

    def test_zero_time_preserves_source(self):
        model = BuoronTinyMotion().eval()
        image = torch.rand(1, 3, 64, 64)
        with torch.no_grad():
            frame, flow, _ = model(image, torch.zeros(1, 1))
        self.assertTrue(torch.allclose(frame, image, atol=1e-5))
        self.assertTrue(torch.allclose(flow, torch.zeros_like(flow), atol=1e-7))


if __name__ == "__main__":
    unittest.main()
