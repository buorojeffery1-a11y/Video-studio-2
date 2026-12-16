import unittest

from buoron.scripts.audit_movi_p5b4a_trajectory_data import (
    classify_track,
    select_primary_object,
)


class P5B4ATrajectoryTests(unittest.TestCase):
    def test_rightward_motion(self):
        points = {i: (0.1 + i * 0.06, 0.4) for i in range(8)}
        label, metrics = classify_track(points, 8)
        self.assertEqual(label, "right")
        self.assertAlmostEqual(metrics["net_dx_normalized"], 0.42, places=6)
        self.assertEqual(metrics["adjacent_transition_count"], 7)

    def test_leftward_motion(self):
        points = {i: (0.8 - i * 0.06, 0.4) for i in range(8)}
        label, _ = classify_track(points, 8)
        self.assertEqual(label, "left")

    def test_downward_motion_uses_image_coordinates(self):
        points = {i: (0.4, 0.1 + i * 0.06) for i in range(8)}
        label, _ = classify_track(points, 8)
        self.assertEqual(label, "down")

    def test_stationary_track(self):
        points = {i: (0.5 + (0.001 if i % 2 else 0.0), 0.5) for i in range(8)}
        label, _ = classify_track(points, 8)
        self.assertEqual(label, "stationary")

    def test_visibility_gap_is_not_given_a_direction(self):
        points = {i: (0.1 + i * 0.06, 0.4) for i in range(8) if i != 3}
        label, metrics = classify_track(points, 8)
        self.assertEqual(label, "ambiguous_visibility_gap")
        self.assertEqual(metrics["max_missing_run"], 1)

    def test_primary_selection_is_deterministic(self):
        objects = [
            {"object_id": 3, "visible_frame_count": 8, "adjacent_transition_count": 7, "max_missing_run": 0},
            {"object_id": 2, "visible_frame_count": 8, "adjacent_transition_count": 7, "max_missing_run": 0},
            {"object_id": 1, "visible_frame_count": 7, "adjacent_transition_count": 6, "max_missing_run": 0},
        ]
        self.assertEqual(select_primary_object(objects)["object_id"], 2)

    def test_primary_selection_rejects_insufficient_track(self):
        objects = [
            {"object_id": 1, "visible_frame_count": 5, "adjacent_transition_count": 4, "max_missing_run": 0},
            {"object_id": 2, "visible_frame_count": 7, "adjacent_transition_count": 6, "max_missing_run": 2},
        ]
        self.assertIsNone(select_primary_object(objects))


if __name__ == "__main__":
    unittest.main()
