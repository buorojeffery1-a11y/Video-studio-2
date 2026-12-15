import numpy as np
import pytest
from research.p53_pixel_center_principal_point import shifted_intrinsics, projected_box

def test_half_pixel_shift_scales_by_image_dimensions():
    K = np.array([[2.0, 0.0, -0.5], [0.0, -2.0, -0.5], [0.0, 0.0, -1.0]])
    out = shifted_intrinsics(K, 100, 200, dx_pixels=0.5, dy_pixels=-0.5)
    assert out[0, 2] == pytest.approx(-0.5025)
    assert out[1, 2] == pytest.approx(-0.495)
    assert np.array_equal(K, np.array([[2.0, 0.0, -0.5], [0.0, -2.0, -0.5], [0.0, 0.0, -1.0]]))

def test_zero_offset_preserves_intrinsics():
    K = np.array([[3.0, 0.0, -0.5], [0.0, -3.0, -0.5], [0.0, 0.0, -1.0]])
    assert np.array_equal(shifted_intrinsics(K, 128, 128), K)

def test_invalid_dimensions_and_matrix_are_rejected():
    with pytest.raises(ValueError):
        shifted_intrinsics(np.eye(2), 128, 128)
    with pytest.raises(ValueError):
        shifted_intrinsics(np.eye(3), 0, 128)

def test_projected_box_returns_yxyx_order():
    points = np.array([[-0.2, -0.1, -2.0], [0.2, 0.1, -2.0]])
    T = np.eye(4)
    K = np.array([[1.0, 0.0, -0.5], [0.0, -1.0, -0.5], [0.0, 0.0, -1.0]])
    box = projected_box(points, T, K)
    assert box.shape == (4,)
    assert box[0] <= box[2] and box[1] <= box[3]
