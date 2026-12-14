import numpy as np
import pytest

from research.p53_clip18_center_alignment import center_xy, finite_l2


def test_center_xy_uses_yxyx_order():
    assert np.allclose(center_xy(np.array([0.2, 0.1, 0.6, 0.9])), [0.5, 0.4])


def test_finite_l2():
    assert finite_l2([0, 0], [3, 4]) == 5.0


def test_finite_l2_rejects_nonfinite():
    assert finite_l2([0, 0], [np.nan, 1]) is None


def test_center_xy_rejects_wrong_shape():
    with pytest.raises(ValueError):
        center_xy(np.array([1, 2, 3]))
