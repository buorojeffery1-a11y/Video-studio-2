import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "buoron"))
from scripts.p5d_object_attributes import (  # noqa: E402
    build_object_attribute_maps,
    permute_object_metadata,
)


VOCABS = {
    "material_label": ("metal", "rubber"),
    "shape_label": ("cube", "sphere", "cylinder"),
    "size_label": ("small", "large"),
}
INSTANCES = {
    "color": np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float32),
    "material_label": np.array(["metal", "rubber"]),
    "shape_label": np.array(["sphere", "cube"]),
    "size_label": np.array(["small", "large"]),
}


class ObjectAttributeMapTests(unittest.TestCase):
    def setUp(self):
        self.seg = np.array(
            [[0, 1, 1, 0], [0, 1, 1, 2], [2, 2, 0, 0]],
            dtype=np.int32,
        )

    def test_attributes_are_written_only_inside_matching_object_mask(self):
        maps = build_object_attribute_maps(self.seg, INSTANCES, VOCABS, [1, 2])
        self.assertEqual(maps.shape, (3, 4, 13))
        np.testing.assert_array_equal(maps[self.seg == 0], 0.0)
        np.testing.assert_array_equal(
            maps[self.seg == 1, :3],
            np.broadcast_to([0.0, 0.0, 1.0], (np.count_nonzero(self.seg == 1), 3)),
        )
        np.testing.assert_array_equal(
            maps[self.seg == 2, :3],
            np.broadcast_to([1.0, 0.0, 0.0], (np.count_nonzero(self.seg == 2), 3)),
        )
        self.assertTrue(np.all(maps[self.seg == 1, 3] == 1.0))   # metal
        self.assertTrue(np.all(maps[self.seg == 1, 7] == 1.0))   # sphere
        self.assertTrue(np.all(maps[self.seg == 1, 10] == 1.0))  # small
        self.assertTrue(np.all(maps[self.seg == 2, 4] == 1.0))   # rubber
        self.assertTrue(np.all(maps[self.seg == 2, 6] == 1.0))   # cube
        self.assertTrue(np.all(maps[self.seg == 2, 11] == 1.0))  # large

    def test_object_swap_changes_attributes_but_not_segmentation(self):
        swapped = permute_object_metadata(INSTANCES, [1, 2], [2, 1])
        before = build_object_attribute_maps(self.seg, INSTANCES, VOCABS, [1, 2])
        after = build_object_attribute_maps(self.seg, swapped, VOCABS, [1, 2])
        np.testing.assert_array_equal(after[self.seg == 1][0], before[self.seg == 2][0])
        np.testing.assert_array_equal(after[self.seg == 2][0], before[self.seg == 1][0])

    def test_unknown_categories_use_dedicated_unknown_channel(self):
        unknown = {key: np.array(value, copy=True) for key, value in INSTANCES.items()}
        unknown["material_label"][0] = "glass"
        maps = build_object_attribute_maps(self.seg, unknown, VOCABS, [1])
        self.assertTrue(np.all(maps[self.seg == 1, 5] == 1.0))

    def test_unselected_objects_and_background_are_zero(self):
        maps = build_object_attribute_maps(self.seg, INSTANCES, VOCABS, [1])
        np.testing.assert_array_equal(maps[self.seg == 2], 0.0)
        np.testing.assert_array_equal(maps[self.seg == 0], 0.0)

    def test_rejects_invalid_ids_and_duplicate_ids(self):
        with self.assertRaises(ValueError):
            build_object_attribute_maps(self.seg, INSTANCES, VOCABS, [0])
        with self.assertRaises(ValueError):
            build_object_attribute_maps(self.seg, INSTANCES, VOCABS, [1, 1])

    def test_rejects_mismatched_metadata_lengths(self):
        broken = dict(INSTANCES)
        broken["shape_label"] = np.array(["sphere"])
        with self.assertRaises(ValueError):
            build_object_attribute_maps(self.seg, broken, VOCABS, [1, 2])

    def test_rejects_malformed_rgb(self):
        broken = dict(INSTANCES)
        broken["color"] = np.array([[np.nan, 0, 1], [1, 0, 0]], dtype=np.float32)
        with self.assertRaises(ValueError):
            build_object_attribute_maps(self.seg, broken, VOCABS, [1, 2])

    def test_rejects_non_permutation_donor_order(self):
        with self.assertRaises(ValueError):
            permute_object_metadata(INSTANCES, [1, 2], [1, 1])


if __name__ == "__main__":
    unittest.main()
