import unittest

from audit_movi_p5b4_data_integrity import audit_split, build_report


def track(object_id=1, path=None):
    path = path if path is not None else [[0.1, 0.2], None, [0.3, 0.4]]
    visible = [i for i, point in enumerate(path) if point is not None]
    return {
        "object_id": object_id,
        "centroid_path_normalized": path,
        "visible_frame_count": len(visible),
        "missing_frame_count": len(path) - len(visible),
        "visible_frames": visible,
        "visibility_fraction": len(visible) / len(path),
        "max_missing_run": 1 if None in path else 0,
        "motion_class": "right",
    }


def row(split="train", clip=0, objects=None):
    return {
        "split": split,
        "clip_index": clip,
        "frame_count": 3,
        "objects": objects if objects is not None else [track()],
    }


class P5B4DataIntegrityTests(unittest.TestCase):
    def test_valid_track_passes(self):
        result = audit_split([row()], "train")
        self.assertEqual(result["error_count"], 0)

    def test_out_of_range_coordinate_is_reported(self):
        result = audit_split([row(objects=[track(path=[[1.2, 0.2], None, [0.3, 0.4]])])], "train")
        self.assertGreater(result["error_count"], 0)
        self.assertTrue(any("outside [0,1]" in item for item in result["errors"]))

    def test_trajectory_length_mismatch_is_reported(self):
        result = audit_split([row(objects=[track(path=[[0.1, 0.2]])])], "train")
        self.assertTrue(any("trajectory length mismatch" in item for item in result["errors"]))

    def test_duplicate_object_track_is_reported(self):
        result = audit_split([row(objects=[track(1), track(1)])], "train")
        self.assertTrue(any("duplicate track" in item for item in result["errors"]))

    def test_same_numeric_clip_index_is_valid_across_splits(self):
        report = build_report([row("train", 0)], [row("validation", 0)])
        self.assertTrue(report["clip_indices_scoped_per_split"])
        self.assertEqual(report["status"], "READ_ONLY_DATA_AUDIT_PASSED")


if __name__ == "__main__":
    unittest.main()
