import unittest

from buoron_core.motion_balance import (
    MOTION_PHRASES,
    compute_motion_sampling_weights,
    motion_class_from_caption,
)


def example(label):
    return {"caption": "a small red metal sphere " + MOTION_PHRASES[label] + "."}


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

    def test_rare_direction_gets_more_weight(self):
        rows = [example("down") for _ in range(25)] + [example("up")]
        weights, _ = compute_motion_sampling_weights(rows)
        self.assertGreater(weights[-1], weights[0])

    def test_cap_limits_raw_weight_ratio(self):
        rows = [example("down") for _ in range(100)] + [example("up")]
        weights, _ = compute_motion_sampling_weights(rows, max_weight=2.0)
        self.assertLess(weights[-1] / weights[0], 2.01)

    def test_rejects_empty_or_ambiguous_caption(self):
        for rows in ([], [{"caption": ""}], [{"caption": "object moves left and moves right in the image"}]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                compute_motion_sampling_weights(rows)

    def test_rejects_invalid_cap(self):
        with self.assertRaises(ValueError):
            compute_motion_sampling_weights([example("right")], max_weight=0.5)


if __name__ == "__main__":
    unittest.main()
