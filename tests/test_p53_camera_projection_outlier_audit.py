import numpy as np

from research.p53_camera_projection_outlier_audit import box_diagnostics


def test_box_diagnostics_reports_unclipped_in_frame_box():
    corners = np.array([
        [-0.5, -0.5, -5], [0.5, -0.5, -5], [-0.5, 0.5, -5], [0.5, 0.5, -5],
        [-0.5, -0.5, -6], [0.5, -0.5, -6], [-0.5, 0.5, -6], [0.5, 0.5, -6],
    ])
    result = box_diagnostics(corners, [0, 0, 0], [1, 0, 0, 0], 35, 32, 128, 128)
    assert result["valid"]
    assert result["clipped_bound_count"] == 0
    assert result["outside_corner_count"] == 0
    assert 0 < result["min_depth"] <= result["max_depth"]


def test_box_diagnostics_identifies_offscreen_corners_and_clipping():
    corners = np.array([
        [-10, -1, -5], [10, -1, -5], [-10, 1, -5], [10, 1, -5],
        [-10, -1, -6], [10, -1, -6], [-10, 1, -6], [10, 1, -6],
    ])
    result = box_diagnostics(corners, [0, 0, 0], [1, 0, 0, 0], 35, 32, 128, 128)
    assert result["valid"]
    assert result["outside_corner_count"] > 0
    assert result["clipped_bound_count"] > 0


def test_box_diagnostics_marks_box_crossing_camera_plane_invalid():
    corners = np.array([
        [-1, -1, -5], [1, -1, -5], [-1, 1, -5], [1, 1, -5],
        [-1, -1, 1], [1, -1, 1], [-1, 1, 1], [1, 1, 1],
    ])
    result = box_diagnostics(corners, [0, 0, 0], [1, 0, 0, 0], 35, 32, 128, 128)
    assert not result["valid"]
