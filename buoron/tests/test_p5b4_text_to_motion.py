import sys, unittest
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from buoron_core.text_to_motion import P5B4TextToMotion, masked_trajectory_loss
class P5B4Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = P5B4TextToMotion(32, frames=8, image_size=32, width=32, heads=4)
    def test_shapes_ranges_and_padding(self):
        out = self.model(torch.tensor([[1,2,3,0],[4,5,0,0]]))
        self.assertEqual(tuple(out["video"].shape), (2,8,3,32,32))
        self.assertEqual(tuple(out["trajectory"].shape), (2,8,2))
        self.assertEqual(tuple(out["visibility"].shape), (2,8,1))
        self.assertTrue(torch.isfinite(out["video"]).all())
        self.assertGreaterEqual(float(out["video"].min()), 0.0)
        self.assertLessEqual(float(out["video"].max()), 1.0)
        self.assertGreaterEqual(float(out["trajectory"].min()), 0.0)
        self.assertLessEqual(float(out["trajectory"].max()), 1.0)
    def test_rejects_all_padding_and_wrong_dtype(self):
        with self.assertRaises(ValueError): self.model(torch.zeros((1,4), dtype=torch.long))
        with self.assertRaises(ValueError): self.model(torch.ones((1,4)))
    def test_gradients_reach_text_and_trajectory_heads(self):
        out = self.model(torch.tensor([[1,2,3,0]]))
        (out["video"].mean() + out["trajectory"].mean()).backward()
        self.assertIsNotNone(self.model.token_embedding.weight.grad)
        self.assertIsNotNone(self.model.cross_attention.in_proj_weight.grad)
        self.assertIsNotNone(self.model.trajectory_head[-1].weight.grad)
    def test_masked_loss_and_empty_mask(self):
        pred = torch.tensor([[[.2,.3],[.8,.9]]])
        target = torch.tensor([[[.2,.3],[0.,0.]]])
        self.assertAlmostEqual(float(masked_trajectory_loss(pred,target,torch.tensor([[1,0]]))),0.0,places=7)
        p = torch.rand(1,3,2,requires_grad=True)
        loss = masked_trajectory_loss(p,torch.rand(1,3,2),torch.zeros(1,3))
        self.assertEqual(float(loss),0.0); loss.backward(); self.assertIsNotNone(p.grad)
if __name__ == "__main__": unittest.main()