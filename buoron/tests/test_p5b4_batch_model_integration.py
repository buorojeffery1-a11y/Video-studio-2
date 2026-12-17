import unittest
import torch

from buoron_core.p5b4_training_data import P5B4VideoDataset, build_p5b4_dataloader
from buoron_core.text_to_motion import P5B4TextToMotion


def make_example(clip_index, object_id, caption):
    return {
        "split": "train",
        "clip_index": clip_index,
        "object_id": object_id,
        "caption": caption,
        "token_ids": [1, 2, 3, 4],
        "trajectory": [[0.1 + i * 0.02, 0.2] for i in range(8)],
        "visibility": [True] * 8,
    }


def fake_frames(split, clip_index):
    return torch.full((8, 3, 32, 32), 0.25 + clip_index * 0.1)


class P5B4BatchModelIntegrationTests(unittest.TestCase):
    def test_prepared_batch_matches_model_forward_outputs(self):
        examples = [
            make_example(0, 1, "a small blue metal sphere moves right in the image"),
            make_example(1, 2, "a large red rubber cube moves left in the image"),
        ]
        dataset = P5B4VideoDataset(examples, fake_frames, "train")
        loader = build_p5b4_dataloader(
            dataset, batch_size=2, weighted_training=False
        )
        batch = next(iter(loader))

        model = P5B4TextToMotion(
            vocab_size=16, pad_token_id=0, frames=8,
            image_size=32, width=16, heads=4,
        )
        model.eval()
        with torch.no_grad():
            prediction = model(batch["token_ids"])

        self.assertEqual(tuple(prediction["video"].shape), tuple(batch["video_target"].shape))
        self.assertEqual(tuple(prediction["trajectory"].shape), tuple(batch["trajectory_target"].shape))
        self.assertEqual(tuple(prediction["visibility"].shape), tuple(batch["visibility_target"].shape))
        self.assertTrue(torch.isfinite(prediction["video"]).all())
        self.assertTrue(torch.isfinite(prediction["trajectory"]).all())
        self.assertTrue(torch.isfinite(prediction["visibility"]).all())


if __name__ == "__main__":
    unittest.main()
