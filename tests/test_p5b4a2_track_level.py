import unittest

from buoron.scripts.audit_movi_p5b4a2_track_level import track_caption


class TrackLevelCaptionTests(unittest.TestCase):
    def base(self):
        return {
            "motion_class": "right",
            "size": "large",
            "color": "yellow",
            "material": "rubber",
            "shape": "cube",
        }

    def test_grounded_directional_caption(self):
        self.assertEqual(
            track_caption(self.base()),
            "a large yellow rubber cube moves right in the image.",
        )

    def test_diagonal_caption(self):
        track = self.base()
        track["motion_class"] = "down_left"
        self.assertIn("moves diagonally down and left", track_caption(track))

    def test_ambiguous_motion_is_rejected(self):
        track = self.base()
        track["motion_class"] = "ambiguous_or_complex"
        self.assertIsNone(track_caption(track))

    def test_stationary_motion_is_not_a_direction_caption(self):
        track = self.base()
        track["motion_class"] = "stationary"
        self.assertIsNone(track_caption(track))

    def test_missing_appearance_attribute_is_rejected(self):
        track = self.base()
        del track["color"]
        self.assertIsNone(track_caption(track))


if __name__ == "__main__":
    unittest.main()
