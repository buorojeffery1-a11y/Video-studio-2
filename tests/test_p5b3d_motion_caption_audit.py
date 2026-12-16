import unittest
from buoron.scripts.audit_movi_p5b3d_motion_text import classify_track, motion_phrase


class MotionCaptionTests(unittest.TestCase):
    def test_rightward_track(self):
        label, metrics = classify_track([(0.1, 0.5), (0.2, 0.5), (0.3, 0.5)])
        self.assertEqual(label, "right")
        self.assertGreater(metrics["net_displacement_normalized"], 0.04)

    def test_upward_track_uses_image_coordinates(self):
        label, _ = classify_track([(0.5, 0.8), (0.5, 0.6), (0.5, 0.4)])
        self.assertEqual(label, "up")

    def test_stationary_track(self):
        label, _ = classify_track([(0.4, 0.4), (0.402, 0.401), (0.401, 0.4)])
        self.assertEqual(label, "stationary")

    def test_single_observation_is_not_motion(self):
        label, _ = classify_track([(0.2, 0.2)])
        self.assertEqual(label, "insufficient_track")

    def test_complex_path_is_not_forced_to_direction(self):
        label, _ = classify_track([(0.1, 0.1), (0.4, 0.1), (0.1, 0.1)])
        self.assertEqual(label, "ambiguous_or_complex")

    def test_caption_wording_is_image_plane_only(self):
        self.assertIn("in the frame", motion_phrase("right"))


if __name__ == "__main__":
    unittest.main()
