import tempfile
import unittest
from pathlib import Path

from PIL import Image

from buoron_core.reference_eval import compare_images


class ReferenceEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.same_a = self.root / "same_a.png"
        self.same_b = self.root / "same_b.png"
        self.different = self.root / "different.png"
        Image.new("RGB", (32, 32), (180, 40, 30)).save(self.same_a)
        Image.new("RGB", (32, 32), (180, 40, 30)).save(self.same_b)
        Image.new("RGB", (32, 32), (20, 180, 220)).save(self.different)

    def tearDown(self):
        self.temp.cleanup()

    def test_identical_images_have_zero_error_and_hash_distance(self):
        result = compare_images(self.same_a, self.same_b)
        self.assertEqual(result.normalized_pixel_error, 0.0)
        self.assertEqual(result.dhash_distance, 0)
        self.assertAlmostEqual(result.color_histogram_intersection, 1.0)

    def test_different_color_images_change_visual_metrics(self):
        result = compare_images(self.same_a, self.different)
        self.assertGreater(result.normalized_pixel_error, 0.1)
        self.assertLess(result.color_histogram_intersection, 0.5)

    def test_result_warns_metrics_are_not_identity_verification(self):
        result = compare_images(self.same_a, self.same_b)
        self.assertIn("not identity verification", result.interpretation)

    def test_missing_image_is_rejected(self):
        with self.assertRaises(FileNotFoundError):
            compare_images(self.root / "missing.png", self.same_b)


if __name__ == "__main__":
    unittest.main()
