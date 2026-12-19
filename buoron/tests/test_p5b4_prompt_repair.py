import unittest

from buoron.scripts.prepare_p5b4_prompt_repair import prepare


def record(split, clip_index, caption, path):
    return {
        "split": split,
        "clip_index": clip_index,
        "object_id": 0,
        "caption": caption,
        "centroid_path_normalized": path,
    }


class P5B4PromptRepairPreparationTests(unittest.TestCase):
    def make_report(self):
        train = [
            record("train", 0, "A shape is visible", [[0.8, 0.5], [0.5, 0.5]]),
            record("train", 1, "A shape is visible", [[0.2, 0.5], [0.5, 0.5]]),
        ]
        validation = [
            record("validation", 0, "Validation only phrase", [[0.5, 0.5], [0.5, 0.5]])
        ]
        return {
            "safeguards": {"tfds_test_split_accessed": False},
            "train": {"captioned_object_tracks": len(train), "track_examples": train},
            "official_validation": {
                "captioned_object_tracks": len(validation),
                "track_examples": validation,
            },
        }

    def test_validation_is_unchanged_and_vocab_is_train_only(self):
        source = self.make_report()
        original_validation = [dict(item) for item in source["official_validation"]["track_examples"]]
        augmented, result = prepare(source)
        self.assertEqual(augmented["official_validation"]["track_examples"], original_validation)
        self.assertTrue(result["validation_records_unchanged"])
        self.assertFalse(result["validation_used_for_vocabulary"])
        self.assertNotIn("validation", str(result["tokenizer"]["vocabulary"]))
        self.assertTrue(all(item.get("motion_label") for item in augmented["train"]["track_examples"]))

    def test_source_report_is_not_mutated(self):
        source = self.make_report()
        original = source["train"]["track_examples"][0]["caption"]
        prepare(source)
        self.assertEqual(source["train"]["track_examples"][0]["caption"], original)


if __name__ == "__main__":
    unittest.main()
