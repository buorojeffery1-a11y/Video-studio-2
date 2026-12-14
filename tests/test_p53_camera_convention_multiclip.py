import numpy as np
import pytest

from research.p53_camera_convention_multiclip import (
    convention_key, project_box, quat_matrix
)


def test_identity_quaternion_matrix_wxyz():
    np.testing.assert_allclose(quat_matrix([1, 0, 0, 0], "wxyz"), np.eye(3))


def test_identity_quaternion_matrix_xyzw():
    np.testing.assert_allclose(quat_matrix([0, 0, 0, 1], "xyzw"), np.eye(3))


def test_projection_returns_normalized_box():
    corners = np.array([
        [-1, -1, -5], [1, -1, -5], [-1, 1, -5], [1, 1, -5],
        [-1, -1, -6], [1, -1, -6], [-1, 1, -6], [1, 1, -6],
    ], dtype=float)
    box = project_box(corners, [0, 0, 0], [1, 0, 0, 0],
                      35, 32, 128, 128, "wxyz", False, -1, 1, -1)
    assert box is not None
    assert box.shape == (4,)
    assert np.all(np.isfinite(box))


def test_projection_rejects_points_behind_camera():
    corners = np.ones((8, 3), dtype=float)
    assert project_box(corners, [0, 0, 0], [1, 0, 0, 0],
                       35, 32, 128, 128, "wxyz", False, -1, 1, -1) is None


def test_convention_key_normalizes_types():
    assert convention_key("wxyz", 0, -1, 1, -1) == ("wxyz", False, -1, 1, -1)


def test_zero_quaternion_is_rejected():
    with pytest.raises(ValueError):
        quat_matrix([0, 0, 0, 0], "wxyz")
