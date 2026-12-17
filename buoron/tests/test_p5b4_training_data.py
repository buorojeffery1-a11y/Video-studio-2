import unittest
import torch
from torch.utils.data import SequentialSampler, WeightedRandomSampler
from buoron_core.p5b4_training_data import P5B4VideoDataset, build_p5b4_dataloader


def row(split="train", clip=0, obj=1):
    return {
        "split": split, "clip_index": clip, "object_id": obj,
        "caption": "a blue sphere moves right in the image",
        "token_ids": [1, 2, 3],
        "trajectory": [[0.1, 0.2], [0.2, 0.2]],
        "visibility": [True, True],
    }


def loader(split, clip):
    return torch.full((2, 3, 8, 8), 0.5, dtype=torch.float32)


class P5B4TrainingDataTests(unittest.TestCase):
    def test_dataset_returns_frames_and_supervision(self):
        item = P5B4VideoDataset([row()], loader, "train")[0]
        self.assertEqual(tuple(item["video_target"].shape), (2, 3, 8, 8))
        self.assertEqual(tuple(item["trajectory_target"].shape), (2, 2))
        self.assertEqual(tuple(item["visibility_target"].shape), (2, 1))

    def test_dataloader_collates_video_and_padded_tokens(self):
        ds = P5B4VideoDataset([row(clip=0), row(clip=1)], loader, "train")
        batch = next(iter(build_p5b4_dataloader(ds, 2, weighted_training=False)))
        self.assertEqual(tuple(batch["token_ids"].shape), (2, 3))
        self.assertEqual(tuple(batch["video_target"].shape), (2, 2, 3, 8, 8))
        self.assertEqual(tuple(batch["trajectory_target"].shape), (2, 2, 2))

    def test_train_uses_weighted_sampler_when_enabled(self):
        ds = P5B4VideoDataset([row(clip=i) for i in range(3)], loader, "train")
        dl = build_p5b4_dataloader(ds, 2, generator=torch.Generator().manual_seed(7))
        self.assertIsInstance(dl.sampler, WeightedRandomSampler)

    def test_validation_is_always_sequential(self):
        ds = P5B4VideoDataset([row("validation")], loader, "validation")
        dl = build_p5b4_dataloader(ds, 1, weighted_training=True)
        self.assertIsInstance(dl.sampler, SequentialSampler)

    def test_rejects_mixed_split_examples(self):
        with self.assertRaises(ValueError):
            P5B4VideoDataset([row("train"), row("validation")], loader, "train")

    def test_rejects_bad_frame_values(self):
        def bad_loader(split, clip):
            return torch.full((2, 3, 8, 8), 1.5)
        with self.assertRaises(ValueError):
            P5B4VideoDataset([row()], bad_loader, "train")[0]

    def test_rejects_frame_count_mismatch(self):
        def short_loader(split, clip):
            return torch.zeros((1, 3, 8, 8))
        with self.assertRaises(ValueError):
            P5B4VideoDataset([row()], short_loader, "train")[0]

    def test_rejects_invalid_batch_size(self):
        ds = P5B4VideoDataset([row()], loader, "train")
        with self.assertRaises(ValueError):
            build_p5b4_dataloader(ds, 0)


if __name__ == "__main__":
    unittest.main()
