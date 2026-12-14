import numpy as np
import pytest

from research.p53_camera_projection_candidate import (
    project_world_points_candidate, projected_box_candidate, quat_wxyz_to_matrix,
)
from research.p53_geometry_projection_validation import project_world_points


def test_identity_quaternion_is_identity_matrix():
    np.testing.assert_allclose(quat_wxyz_to_matrix([1, 0, 0, 0]), np.eye(3))


def test_candidate_uses_positive_screen_x_relative_to_legacy_projection():
    point = np.array([[1.0, 0.0, -5.0]])
    candidate, candidate_valid = project_world_points_candidate(
        point, [0, 0, 0], [1, 0, 0, 0], 35, 32, 128, 128
    )
    legacy, legacy_valid = project_world_points(
        point, [0, 0, 0], [1, 0, 0, 0], 35, 32, 128, 128
    )
    assert bool(candidate_valid[0]) and bool(legacy_valid[0])
    assert candidate[0, 1] > 0.5
    assert legacy[0, 1] < 0.5
    np.testing.assert_allclose(candidate[0, 1] + legacy[0, 1], 1.0)


def test_candidate_keeps_vertical_screen_axis_sign():
    point = np.array([[0.0, 1.0, -5.0]])
    projected, valid = project_world_points_candidate(
        point, [0, 0, 0], [1, 0, 0, 0], 35, 32, 128, 128
    )
    assert bool(valid[0])
    assert projected[0, 0] < 0.5


def test_candidate_box_is_normalized_yxyx():
    corners = np.array([
        [-1, -1, -5], [1, -1, -5], [-1, 1, -5], [1, 1, -5],
        [-1, -1, -6], [1, -1, -6], [-1, 1, -6], [1, 1, -6],
    ], dtype=float)
    box = projected_box_candidate(corners, [0, 0, 0], [1, 0, 0, 0], 35, 32, 128, 128)
    assert box is not None
    assert box.shape == (4,)
    assert np.all((box >= 0) & (box <= 1))
    assert box[0] < box[2] and box[1] < box[3]


def test_candidate_rejects_points_behind_camera():
    _, valid = project_world_points_candidate(
        np.array([[0.0, 0.0, 5.0]]), [0, 0, 0], [1, 0, 0, 0], 35, 32, 128, 128
    )
    assert not bool(valid[0])


def test_zero_quaternion_is_rejected():
    with pytest.raises(ValueError):
        quat_wxyz_to_matrix([0, 0, 0, 0])


def test_invalid_camera_position_is_rejected():
    with pytest.raises(ValueError):
        project_world_points_candidate(
            np.array([[0.0, 0.0, -5.0]]), [0, 0], [1, 0, 0, 0], 35, 32, 128, 128
        )
