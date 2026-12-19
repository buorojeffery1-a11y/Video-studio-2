import unittest

import torch

from buoron_core.movi_track_dataset import (
    _resample_track,
    build_track_examples,
    collate_track_examples,
    build_track_examples_from_audit_report,
)


class P5B4EMoviTrackDatasetTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{
            "split": "train",
            "clip_index": 12,
            "objects": [{
                "object_id": 3,
                "caption": "a small red metal sphere moves right in the image.",
                "centroid_path_normalized": [
                    [0.1, 0.5], [0.2, 0.5], [0.3, 0.5], [0.4, 0.5],
                ],
            }],
        }]

    def test_builds_one_example_per_captioned_track(self):
        examples = build_track_examples(
            self.rows, lambda text: [4, 8, 9], frame_count=4
        )
        self.assertEqual(len(examples), 1)
        item = examples[0]
        self.assertEqual(item["split"], "train")
        self.assertEqual(item["clip_index"], 12)
        self.assertEqual(item["object_id"], 3)
        self.assertEqual(item["token_ids"], [4, 8, 9])
        self.assertEqual(item["trajectory"][0], [0.1, 0.5])
        self.assertEqual(item["trajectory"][-1], [0.4, 0.5])
        self.assertTrue(all(item["visibility"]))

    def test_skips_uncaptioned_tracks_and_keeps_gap_mask(self):
        rows = [{
            "split": "train", "clip_index": 1,
            "objects": [
                {"object_id": 1, "caption": None, "centroid_path_normalized": [[0, 0]]},
                {"object_id": 2, "caption": "moves right", "centroid_path_normalized":
                    [[0.1, 0.2], None, [0.5, 0.6], [0.7, 0.8]]},
            ],
        }]
        result = build_track_examples(rows, lambda _: [2], frame_count=4)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["visibility"], [True, False, True, True])
        self.assertEqual(result[0]["trajectory"][1], [0.0, 0.0])

    def test_collate_right_pads_tokens_and_stacks_targets(self):
        examples = build_track_examples(
            self.rows, lambda text: [4, 8, 9], frame_count=4
        )
        examples.append({
            **examples[0], "token_ids": [5], "object_id": 4,
        })
        batch = collate_track_examples(examples)
        self.assertEqual(tuple(batch["token_ids"].shape), (2, 3))
        self.assertEqual(batch["token_ids"][1].tolist(), [5, 0, 0])
        self.assertEqual(tuple(batch["trajectory_target"].shape), (2, 4, 2))
        self.assertEqual(tuple(batch["visibility_target"].shape), (2, 4, 1))

    def test_rejects_invalid_coordinates_and_empty_tokens(self):
        with self.assertRaises(ValueError):
            _resample_track([[1.2, 0.5]], 2)
        with self.assertRaises(ValueError):
            build_track_examples(self.rows, lambda _: [], frame_count=4)
        with self.assertRaises(ValueError):
            collate_track_examples([])

    def test_empty_visibility_is_preserved_for_loss_masking(self):
        path, mask = _resample_track(
            [[0.1, 0.1], None, [0.3, 0.3], None], 4
        )
        self.assertEqual(mask, [True, False, True, False])
        self.assertEqual(path[1], [0.0, 0.0])

    def test_adapts_complete_audit_report_and_keeps_splits_separate(self):
        report = {
            "train": {"captioned_object_tracks": 2, "caption_examples": [{"caption": "sample only"}], "track_examples": [
                {"split": "train", "clip_index": 4, "object_id": 1, "caption": "red cube moves right", "centroid_path_normalized": [[0.1, 0.2], [0.2, 0.2], [0.3, 0.2]]},
                {"split": "train", "clip_index": 4, "object_id": 2, "caption": "blue sphere moves left", "centroid_path_normalized": [[0.9, 0.2], [0.8, 0.2], [0.7, 0.2]]},
            ]},
            "official_validation": {"captioned_object_tracks": 1, "caption_examples": [], "track_examples": [
                {"split": "validation", "clip_index": 4, "object_id": 3, "caption": "green cylinder moves down", "centroid_path_normalized": [[0.2, 0.1], [0.2, 0.2], [0.2, 0.3]]},
            ]},
        }
        examples = build_track_examples_from_audit_report(report, lambda text: [len(text)], frame_count=3)
        self.assertEqual([item["split"] for item in examples], ["train", "train", "validation"])
        self.assertEqual([item["object_id"] for item in examples], [1, 2, 3])
        self.assertEqual([item["token_ids"] for item in examples], [[len("red cube moves right")], [len("blue sphere moves left")], [len("green cylinder moves down")]])
        self.assertEqual(examples[0]["trajectory"][0], [0.1, 0.2])
        self.assertEqual(examples[1]["trajectory"][0], [0.9, 0.2])

    def test_report_adapter_preserves_trajectory_grounded_motion_label(self):
        report = {
            "train": {"captioned_object_tracks": 1, "track_examples": [{
                "split": "train", "clip_index": 2, "object_id": 5,
                "caption": "original. The object moves right. The subject travels right.",
                "motion_label": "right",
                "centroid_path_normalized": [[0.1, 0.2], [0.2, 0.2]],
            }]},
            "official_validation": {"captioned_object_tracks": 0, "track_examples": []},
        }
        examples = build_track_examples_from_audit_report(report, lambda _: [1])
        self.assertEqual(examples[0]["motion_label"], "right")

    def test_report_adapter_rejects_missing_complete_track_records(self):
        report = {"train": {"captioned_object_tracks": 0, "caption_examples": []}, "official_validation": {"captioned_object_tracks": 0, "track_examples": []}}
        with self.assertRaises(ValueError):
            build_track_examples_from_audit_report(report, lambda text: [1])

    def test_report_adapter_rejects_split_leakage(self):
        report = {
            "train": {"captioned_object_tracks": 1, "track_examples": [{"split": "validation", "clip_index": 1, "object_id": 1, "caption": "x", "centroid_path_normalized": [[0.1, 0.1], [0.2, 0.2]]}]},
            "official_validation": {"captioned_object_tracks": 0, "track_examples": []},
        }
        with self.assertRaises(ValueError):
            build_track_examples_from_audit_report(report, lambda text: [1])

    def test_report_adapter_rejects_record_count_mismatch(self):
        report = {
            "train": {"captioned_object_tracks": 2, "track_examples": []},
            "official_validation": {"captioned_object_tracks": 0, "track_examples": []},
        }
        with self.assertRaisesRegex(ValueError, "record count mismatch"):
            build_track_examples_from_audit_report(report, lambda text: [1])

    def test_report_adapter_rejects_duplicate_clip_object_tracks(self):
        record = {"split": "train", "clip_index": 1, "object_id": 7, "caption": "red cube moves right", "centroid_path_normalized": [[0.1, 0.1], [0.2, 0.2]]}
        report = {
            "train": {"captioned_object_tracks": 2, "track_examples": [record, dict(record)]},
            "official_validation": {"captioned_object_tracks": 0, "track_examples": []},
        }
        with self.assertRaisesRegex(ValueError, "duplicate clip/object track"):
            build_track_examples_from_audit_report(report, lambda text: [1])


if __name__ == "__main__":
    unittest.main()
