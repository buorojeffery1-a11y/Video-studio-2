import collections
import unittest

import torch

from buoron_core.motion_balance import (
    MOTION_PHRASES,
    build_motion_weighted_sampler,
    compute_motion_sampling_weights,
    motion_class_from_caption,
)


def example(label, split="train"):
    return {
        "split": split,
        "caption": "a small red metal sphere " + MOTION_PHRASES[label] + ".",
    }


class P5B5MotionBalanceTests(unittest.TestCase):
    def test_all_eight_direction_phrases_are_recognized(self):
        for label in MOTION_PHRASES:
            with self.subTest(label=label):
                self.assertEqual(motion_class_from_caption(example(label)["caption"]), label)

    def test_weights_are_deterministic_and_mean_one(self):
        rows = [example("down") for _ in range(16)] + [example("left") for _ in range(4)] + [example("up")]
        first, counts = compute_motion_sampling_weights(rows)
        second, _ = compute_motion_sampling_weights(rows)
        self.assertEqual(first, second)
        self.assertAlmostEqual(sum(first) / len(first), 1.0)
        self.assertEqual(counts, {"left": 4, "up": 1, "down": 16})

    def test_explicit_trajectory_labels_support_augmented_multi_clause_captions(self):
        rows = [
            {"split": "train", "caption": "original description. The object moves right. The subject travels toward the right.", "motion_label": "right"},
            {"split": "train", "caption": "original description. The object remains nearly still. The subject stays in almost the same position.", "motion_label": "stationary"},
        ]
        weights, counts = compute_motion_sampling_weights(rows)
        self.assertEqual(len(weights), 2)
        self.assertEqual(counts, {"right": 1, "stationary": 1})

    def test_invalid_explicit_motion_label_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unsupported explicit motion label"):
            compute_motion_sampling_weights([{
                "split": "train", "caption": "moves right", "motion_label": "teleports"
            }])

    def test_rare_direction_gets_more_weight(self):
        rows = [example("down") for _ in range(25)] + [example("up")]
        weights, _ = compute_motion_sampling_weights(rows)
        self.assertGreater(weights[-1], weights[0])

    def test_cap_limits_weight_ratio(self):
        rows = [example("down") for _ in range(100)] + [example("up")]
        weights, _ = compute_motion_sampling_weights(rows, max_weight=2.0)
        self.assertLessEqual(weights[-1] / weights[0], 2.001)

    def test_validation_and_mixed_splits_are_rejected(self):
        with self.assertRaises(ValueError):
            compute_motion_sampling_weights([example("up", split="validation")])
        with self.assertRaises(ValueError):
            compute_motion_sampling_weights([example("down"), example("up", split="test")])

    def test_sampler_oversamples_rare_class_without_changing_dataset(self):
        rows = [example("down") for _ in range(100)] + [example("up")]
        generator = torch.Generator().manual_seed(123)
        sampler, counts = build_motion_weighted_sampler(
            rows, max_weight=4.0, num_samples=10000, generator=generator
        )
        self.assertEqual(len(rows), 101)
        self.assertEqual(len(sampler), 10000)
        self.assertEqual(counts, {"up": 1, "down": 100})
        sampled = list(sampler)
        self.assertEqual(len(sampled), 10000)
        self.assertTrue(all(0 <= index < len(rows) for index in sampled))
        sampled_classes = collections.Counter(rows[index]["caption"] for index in sampled)
        rare_caption = rows[-1]["caption"]
        rare_share = sampled_classes[rare_caption] / len(sampled)
        self.assertGreater(rare_share, 0.025)
        self.assertLess(rare_share, 0.055)

    def test_sampler_rejects_invalid_sample_count(self):
        rows = [example("right")]
        for value in (0, -1, 1.5, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                build_motion_weighted_sampler(rows, num_samples=value)

    def test_rejects_empty_or_ambiguous_caption(self):
        for rows in (
            [],
            [{"split": "train", "caption": ""}],
            [{"split": "train", "caption": "object moves left and moves right in the image"}],
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                compute_motion_sampling_weights(rows)

    def test_rejects_invalid_cap(self):
        with self.assertRaises(ValueError):
            compute_motion_sampling_weights([example("right")], max_weight=0.5)


if __name__ == "__main__":
    unittest.main()
