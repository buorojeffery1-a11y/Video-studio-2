import tempfile
import unittest
from pathlib import Path

from PIL import Image

from buoron_core.reference_eval import compare_images
from scripts.evaluate_reference_frames import evaluate_directory, write_csv


class ReferenceEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.reference = self.root / "reference.png"
        Image.new("RGB", (32, 32), (180, 40, 30)).save(self.reference)

    def tearDown(self):
        self.temp.cleanup()

    def test_identical_images_have_zero_error_and_hash_distance(self):
        candidate = self.root / "same.png"
        Image.new("RGB", (32, 32), (180, 40, 30)).save(candidate)
        result = compare_images(self.reference, candidate)
        self.assertEqual(result.normalized_pixel_error, 0.0)
        self.assertEqual(result.dhash_distance, 0)
        self.assertAlmostEqual(result.color_histogram_intersection, 1.0)

    def test_different_color_images_change_visual_metrics(self):
        candidate = self.root / "different.png"
        Image.new("RGB", (32, 32), (20, 180, 220)).save(candidate)
        result = compare_images(self.reference, candidate)
        self.assertGreater(result.normalized_pixel_error, 0.1)
        self.assertLess(result.color_histogram_intersection, 0.5)

    def test_metrics_are_not_identity_verification(self):
        candidate = self.root / "same.png"
        Image.new("RGB", (32, 32), (180, 40, 30)).save(candidate)
        result = compare_images(self.reference, candidate)
        self.assertIn("not identity verification", result.interpretation)

    def test_missing_image_is_rejected(self):
        with self.assertRaises(FileNotFoundError):
            compare_images(self.root / "missing.png", self.reference)

    def test_batch_report_sorts_best_visual_proxy_first_and_writes_csv(self):
        frames = self.root / "frames"
        frames.mkdir()
        Image.new("RGB", (32, 32), (20, 180, 220)).save(frames / "frame_02.png")
        Image.new("RGB", (32, 32), (180, 40, 30)).save(frames / "frame_01.png")
        rows = evaluate_directory(self.reference, frames)
        self.assertEqual(len(rows), 2)
        self.assertEqual(Path(rows[0]["candidate"]).name, "frame_01.png")
        self.assertIn("not identity verification", rows[0]["interpretation"])
        report = self.root / "reports" / "scores.csv"
        write_csv(rows, report)
        self.assertTrue(report.is_file())
        self.assertIn("normalized_pixel_error", report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
