import sys
import unittest
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from buoron_core import BuorinTinyMotionCompletion
from buoron_core.model import _bilinear_sample_border
import torch.nn.functional as F

class CompletionModelTests(unittest.TestCase):
    def test_output_shapes_finite_and_bounded(self):
        model=BuorinTinyMotionCompletion().eval()
        image=torch.rand(2,3,64,64)
        with torch.inference_mode():
            frame,flow,residual=model(image,torch.tensor([0.25,1.0]))
        self.assertEqual(tuple(frame.shape),(2,3,64,64))
        self.assertEqual(tuple(flow.shape),(2,2,64,64))
        self.assertEqual(tuple(residual.shape),(2,3,64,64))
        self.assertTrue(torch.isfinite(frame).all())
        self.assertTrue(torch.isfinite(flow).all())
        self.assertTrue(torch.isfinite(residual).all())
        self.assertGreaterEqual(float(frame.min()),0.0)
        self.assertLessEqual(float(frame.max()),1.0)
    def test_zero_time_preserves_source(self):
        model=BuorinTinyMotionCompletion().eval()
        image=torch.rand(1,3,64,64)
        with torch.inference_mode():
            frame,flow,residual=model(image,torch.zeros(1))
        self.assertTrue(torch.allclose(frame,image,atol=1e-6))
        self.assertTrue(torch.allclose(flow,torch.zeros_like(flow),atol=1e-7))
        self.assertTrue(torch.allclose(residual,torch.zeros_like(residual),atol=1e-7))
    def test_manual_sampler_matches_grid_sample_border(self):
        torch.manual_seed(17)
        image = torch.rand(2, 3, 19, 23)
        grid = torch.rand(2, 19, 23, 2) * 3.0 - 1.5  # include out-of-bounds coordinates
        actual = _bilinear_sample_border(image, grid)
        expected = F.grid_sample(image, grid, mode="bilinear", padding_mode="border", align_corners=True)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6, rtol=1e-6),
                        f"max error={(actual-expected).abs().max().item()}")

if __name__=="__main__": unittest.main()
