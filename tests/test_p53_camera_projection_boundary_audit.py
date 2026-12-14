import numpy as np
from research.p53_camera_projection_boundary_audit import compare_boxes, box_from_projected


def test_clipping_reduces_error_for_box_crossing_right_edge():
    result = compare_boxes(np.array([0.2, 0.8, 0.7, 1.4]),
                           np.array([0.2, 0.8, 0.7, 1.0]))
    assert result["outside_image"] is True
    assert result["native_touches_border"] is True
    assert result["clipped_mae"] < result["raw_mae"]


def test_in_frame_box_has_identical_raw_and_clipped_error():
    result = compare_boxes(np.array([0.1, 0.2, 0.7, 0.9]),
                           np.array([0.1, 0.2, 0.7, 0.9]))
    assert result["outside_image"] is False
    assert result["raw_mae"] == result["clipped_mae"] == 0.0


def test_outside_projection_clipping_error_matches_remaining_boundary_offset():
    result = compare_boxes(np.array([-0.2, 0.1, 0.8, 0.9]),
                           np.array([0.2, 0.1, 0.8, 0.9]))
    assert result["outside_image"] is True
    assert result["clipped_mae"] == 0.05
    assert result["clipped_mae"] < result["raw_mae"]


def test_box_from_projected_uses_ymin_xmin_ymax_xmax_order():
    points = np.array([[0.2, 0.8], [0.1, 0.3], [0.9, 0.7]])
    np.testing.assert_allclose(box_from_projected(points), [0.1, 0.3, 0.9, 0.8])
