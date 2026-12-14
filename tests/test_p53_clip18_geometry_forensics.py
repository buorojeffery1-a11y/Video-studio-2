import numpy as np
import pytest

from research.p53_clip18_geometry_forensics import (
    box_from_points,
    frame_geometry_record,
    quaternion_wxyz_matrix,
)


def test_identity_quaternion_matrix_is_identity():
    np.testing.assert_allclose(quaternion_wxyz_matrix(np.array([1., 0., 0., 0.])), np.eye(3))


def test_box_from_points_uses_yx_order():
    points = np.array([[0.2, 0.7], [0.1, 0.4], [0.8, 0.3]])
    np.testing.assert_allclose(box_from_points(points), [0.1, 0.3, 0.8, 0.7])


def test_frame_geometry_record_reports_valid_projection_and_error():
    corners = np.array([
        [-0.2, -0.2, -2.0], [0.2, -0.2, -2.0],
        [-0.2, 0.2, -2.0], [0.2, 0.2, -2.0],
        [-0.2, -0.2, -3.0], [0.2, -0.2, -3.0],
        [-0.2, 0.2, -3.0], [0.2, 0.2, -3.0],
    ])
    result = frame_geometry_record(
        corners, np.array([0.4, 0.4, 0.6, 0.6]),
        np.zeros(3), np.array([1., 0., 0., 0.]),
        35.0, 32.0, 128, 128,
    )
    assert result["all_corners_in_front"] is True
    assert result["front_facing_corner_count"] == 8
    assert result["projected_box_yxyx_raw"] is not None
    assert result["clipped_box_mae"] is not None


def test_frame_geometry_record_marks_behind_camera_corners():
    corners = np.array([
        [-0.2, -0.2, 2.0], [0.2, -0.2, 2.0],
        [-0.2, 0.2, -2.0], [0.2, 0.2, -2.0],
    ])
    result = frame_geometry_record(
        corners, None, np.zeros(3), np.array([1., 0., 0., 0.]),
        35.0, 32.0, 128, 128,
    )
    assert result["all_corners_in_front"] is False
    assert result["projected_box_yxyx_raw"] is None
    assert result["clipped_box_mae"] is None


def test_invalid_quaternion_is_rejected():
    with pytest.raises(ValueError):
        quaternion_wxyz_matrix(np.zeros(4))
