import numpy as np
from research.p53_clip18_axis_order_audit import center_xy, l2

def test_native_box_center_xy():
    assert np.allclose(center_xy([0.2,0.1,0.6,0.5]),[0.3,0.4])

def test_projector_yx_is_reversed_for_native_xy():
    native=np.array([0.65,0.18]); projected_yx=np.array([0.18,0.65])
    assert l2(projected_yx,native)>0.6
    assert l2(projected_yx[::-1],native)<1e-12

def test_invalid_shape_returns_none():
    assert l2([1.0],[1.0,2.0]) is None
