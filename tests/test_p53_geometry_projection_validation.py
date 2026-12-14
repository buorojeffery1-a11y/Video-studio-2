import numpy as np
import pytest
from research.p53_geometry_projection_validation import (
    quat_wxyz_to_matrix, project_world_points, segmentation_bbox
)

def test_identity_camera_projects_center_ray_to_image_center():
    xy, valid = project_world_points(np.array([0., 0., -5.]), np.zeros(3),
        np.array([1., 0., 0., 0.]), 35., 32., 128, 128)
    assert bool(valid)
    np.testing.assert_allclose(xy, [0.5, 0.5], atol=1e-7)

def test_camera_positive_x_axis_points_left_in_image():
    xy, valid = project_world_points(np.array([1., 0., -5.]), np.zeros(3),
        np.array([1., 0., 0., 0.]), 35., 32., 128, 128)
    assert bool(valid)
    assert xy[1] < 0.5

def test_camera_positive_y_axis_points_up_in_image():
    xy, valid = project_world_points(np.array([0., 1., -5.]), np.zeros(3),
        np.array([1., 0., 0., 0.]), 35., 32., 128, 128)
    assert bool(valid)
    assert xy[0] < 0.5

def test_points_behind_camera_are_invalid():
    _, valid = project_world_points(np.array([0., 0., 5.]), np.zeros(3),
        np.array([1., 0., 0., 0.]), 35., 32., 128, 128)
    assert not bool(valid)

def test_quaternion_is_normalized_before_rotation():
    a = quat_wxyz_to_matrix(np.array([1., 0., 0., 0.]))
    b = quat_wxyz_to_matrix(np.array([2., 0., 0., 0.]))
    np.testing.assert_allclose(a, b)

def test_invalid_quaternion_rejected():
    with pytest.raises(ValueError):
        quat_wxyz_to_matrix(np.zeros(4))

def test_segmentation_bbox_uses_normalized_pixel_edges():
    mask = np.zeros((10, 20), dtype=bool)
    mask[2:5, 4:9] = True
    np.testing.assert_allclose(segmentation_bbox(mask), [0.2, 0.2, 0.5, 0.45])

def test_empty_segmentation_returns_none():
    assert segmentation_bbox(np.zeros((4, 4), dtype=bool)) is None
