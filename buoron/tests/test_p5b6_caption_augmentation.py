import copy
import unittest

from buoron_core.p5b6_caption_augmentation import (
    augment_training_captions,
    classify_track_motion,
)


class P5B6CaptionAugmentationTests(unittest.TestCase):
    def test_direction_labels(self):
        self.assertEqual(classify_track_motion([[0.8, 0.5], [0.2, 0.5]]), "left")
        self.assertEqual(classify_track_motion([[0.2, 0.5], [0.8, 0.5]]), "right")
        self.assertEqual(classify_track_motion([[0.5, 0.8], [0.5, 0.2]]), "up")
        self.assertEqual(classify_track_motion([[0.5, 0.2], [0.5, 0.8]]), "down")
        self.assertEqual(classify_track_motion([[0.2, 0.8], [0.8, 0.2]]), "up_right")
        self.assertEqual(classify_track_motion([[0.4, 0.4], [0.42, 0.43]]), "stationary")

    def test_augmentation_changes_train_only(self):
        report = {
            "safeguards": {"tfds_test_split_accessed": False},
            "train": {
                "captioned_object_tracks": 1,
                "track_examples": [{
                    "split": "train", "clip_index": 1, "object_id": 2,
                    "caption": "a blue sphere",
                    "centroid_path_normalized": [[0.1, 0.5], [0.4, 0.5]],
                }],
            },
            "official_validation": {
                "captioned_object_tracks": 1,
                "track_examples": [{
                    "split": "validation", "clip_index": 0, "object_id": 1,
                    "caption": "a red cube",
                    "centroid_path_normalized": [[0.8, 0.5], [0.2, 0.5]],
                }],
            },
        }
        validation_before = copy.deepcopy(report["official_validation"])
        augmented, summary = augment_training_captions(report)
        train_caption = augmented["train"]["track_examples"][0]["caption"]
        self.assertIn("a blue sphere", train_caption)
        self.assertIn("moves right", train_caption)
        self.assertEqual(augmented["official_validation"], validation_before)
        self.assertEqual(report["train"]["track_examples"][0]["caption"], "a blue sphere")
        self.assertEqual(summary["training_records_augmented"], 1)
        self.assertEqual(summary["validation_records_augmented"], 0)
        self.assertFalse(summary["tfds_test_split_accessed"])

    def test_rejects_validation_in_train_section(self):
        report = {
            "safeguards": {"tfds_test_split_accessed": False},
            "train": {"captioned_object_tracks": 1, "track_examples": [{
                "split": "validation", "caption": "bad",
                "centroid_path_normalized": [[0.1, 0.1], [0.9, 0.1]],
            }]},
            "official_validation": {"captioned_object_tracks": 0, "track_examples": []},
        }
        with self.assertRaises(ValueError):
            augment_training_captions(report)


if __name__ == "__main__":
    unittest.main()
