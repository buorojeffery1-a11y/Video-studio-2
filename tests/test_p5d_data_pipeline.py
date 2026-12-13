import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "buoron"))
from scripts.p5d_data_pipeline import compose_p5d_clip, prepare_p5d_clip  # noqa: E402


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


class P5DDataPipelineTests(unittest.TestCase):
    def setUp(self):
        self.seg = np.array(
            [[0, 1, 1], [0, 1, 2], [2, 2, 0]],
            dtype=np.int32,
        )
        self.geometry = np.zeros((3, 3, 12), dtype=np.float32)
        self.geometry[..., 10] = 0.5
        self.geometry[..., 11] = 1.0

    def test_correct_mode_produces_25_channels_and_preserves_geometry(self):
        result = compose_p5d_clip(
            [self.geometry], [self.seg], INSTANCES, VOCABS, [1, 2]
        )[0]
        self.assertEqual(result.shape, (3, 3, 25))
        np.testing.assert_array_equal(result[..., :12], self.geometry)
        self.assertTrue(np.all(result[self.seg == 1, 12:15] == [0.0, 0.0, 1.0]))

    def test_swapped_mode_keeps_geometry_and_masks_but_swaps_descriptors(self):
        correct = compose_p5d_clip(
            [self.geometry], [self.seg], INSTANCES, VOCABS, [1, 2]
        )[0]
        swapped = compose_p5d_clip(
            [self.geometry], [self.seg], INSTANCES, VOCABS, [1, 2],
            attribute_mode="swapped", donor_order=[2, 1],
        )[0]
        np.testing.assert_array_equal(swapped[..., :12], correct[..., :12])
        np.testing.assert_array_equal(swapped[self.seg == 1, 12:][0], correct[self.seg == 2, 12:][0])
        np.testing.assert_array_equal(swapped[self.seg == 2, 12:][0], correct[self.seg == 1, 12:][0])

    def test_zero_mode_zeros_only_appearance_channels(self):
        result = compose_p5d_clip(
            [self.geometry], [self.seg], INSTANCES, VOCABS, [1, 2],
            attribute_mode="zero",
        )[0]
        np.testing.assert_array_equal(result[..., :12], self.geometry)
        np.testing.assert_array_equal(result[..., 12:], 0.0)

    def test_invalid_mode_and_missing_swap_order_rejected(self):
        with self.assertRaises(ValueError):
            compose_p5d_clip([self.geometry], [self.seg], INSTANCES, VOCABS, [1, 2], attribute_mode="unknown")
        with self.assertRaises(ValueError):
            compose_p5d_clip([self.geometry], [self.seg], INSTANCES, VOCABS, [1, 2], attribute_mode="swapped")

    def test_pipeline_adapter_preserves_original_dataset_return_shape(self):
        sample = {
            "segmentations": np.stack([self.seg, self.seg], axis=0),
            "instances": INSTANCES,
        }
        targets = [np.zeros((3, 3, 3), dtype=np.float32) for _ in range(2)]

        def original_prepare(_sample):
            return [self.geometry.copy(), self.geometry.copy()], targets, 2, 0

        prepared, returned_targets, count, truncated = prepare_p5d_clip(
            sample,
            original_prepare,
            lambda frame: frame,
            max_objects=10,
            vocabs=VOCABS,
        )
        self.assertEqual([frame.shape for frame in prepared], [(3, 3, 25)] * 2)
        self.assertIs(returned_targets, targets)
        self.assertEqual((count, truncated), (2, 0))

    def test_module_can_be_loaded_by_file_path(self):
        path = REPO / "buoron" / "scripts" / "p5d_data_pipeline.py"
        spec = importlib.util.spec_from_file_location("p5d_pipeline_dynamic_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertTrue(callable(module.prepare_p5d_clip))


if __name__ == "__main__":
    unittest.main()
