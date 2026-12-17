import unittest
import numpy as np
import torch

from buoron_core.movi_a_frames import MOViAFrameLoader


class FakeDataset:
    def __init__(self, rows):
        self.rows = rows
    def skip(self, count):
        return FakeDataset(self.rows[count:])
    def take(self, count):
        return FakeDataset(self.rows[:count])


class FakeTFDS:
    def __init__(self, rows):
        self.rows = rows
        self.calls = []
    def load(self, name, **kwargs):
        self.calls.append((name, kwargs))
        split = kwargs["split"].split("[")[0]
        return FakeDataset(self.rows[split])
    @staticmethod
    def as_numpy(dataset):
        return iter(dataset.rows)


def sample(value):
    video = np.full((12, 16, 16, 3), value, dtype=np.uint8)
    return {"video": video}


class P5B4MoviFrameLoaderTests(unittest.TestCase):
    def setUp(self):
        self.tfds = FakeTFDS({
            "train": [sample(10), sample(20), sample(30)],
            "validation": [sample(40), sample(50)],
        })
        self.loader = MOViAFrameLoader(
            {"train": 3, "validation": 2},
            frame_count=8,
            image_size=32,
            cache_size=2,
            tfds_module=self.tfds,
        )

    def test_returns_normalized_tchw_tensor(self):
        frames = self.loader("train", 1)
        self.assertEqual(tuple(frames.shape), (8, 3, 32, 32))
        self.assertEqual(frames.dtype, torch.float32)
        self.assertGreaterEqual(float(frames.min()), 0.0)
        self.assertLessEqual(float(frames.max()), 1.0)

    def test_loads_correct_tfds_prefix_and_split(self):
        self.loader("train", 0)
        self.loader("validation", 1)
        self.assertEqual(len(self.tfds.calls), 2)
        self.assertEqual(self.tfds.calls[0][0], "movi_a/128x128")
        self.assertEqual(self.tfds.calls[0][1]["split"], "train[:3]")
        self.assertEqual(self.tfds.calls[1][1]["split"], "validation[:2]")
        self.assertFalse(self.tfds.calls[0][1]["shuffle_files"])
        self.assertFalse(self.tfds.calls[0][1]["download"])

    def test_reuses_cached_clip(self):
        first = self.loader("train", 0)
        second = self.loader("train", 0)
        self.assertIs(first, second)
        self.assertEqual(len(self.tfds.calls), 1)

    def test_rejects_test_split_and_out_of_range_index(self):
        with self.assertRaises(ValueError):
            self.loader("test", 0)
        with self.assertRaises(IndexError):
            self.loader("train", 3)

    def test_rejects_invalid_clip_counts(self):
        with self.assertRaises(ValueError):
            MOViAFrameLoader({"train": 3}, tfds_module=self.tfds)


if __name__ == "__main__":
    unittest.main()
