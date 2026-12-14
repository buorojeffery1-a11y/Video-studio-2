import numpy as np
from research.p53_geometry_projection_validation import project_world_points
from research.p53_native_bbox_projection_comparison import projected_bounds

def test_projected_bounds_returns_ymin_xmin_ymax_xmax():
    corners = np.array([[-1., -1., -5.], [1., 1., -5.]])
    result = projected_bounds(corners, np.zeros(3), np.array([1.,0.,0.,0.]),
                              35., 32., 128, 128)
    assert result is not None
    assert result.shape == (4,)
    assert result[0] < result[2]
    assert result[1] < result[3]

def test_projected_bounds_rejects_any_corner_behind_camera():
    corners = np.array([[0.,0.,-5.], [0.,0.,2.]])
    result = projected_bounds(corners, np.zeros(3), np.array([1.,0.,0.,0.]),
                              35., 32., 128, 128)
    assert result is None
