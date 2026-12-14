import numpy as np

from research.p53_box_dimension_residual_audit import dimension_metrics


def test_dimension_metrics_separates_width_and_height():
    native = np.array([0.2, 0.3, 0.6, 0.7])
    raw = np.array([0.1, 0.2, 0.7, 0.8])
    metrics = dimension_metrics(raw, native)
    assert np.isclose(metrics["raw_abs_height_error"], 0.2)
    assert np.isclose(metrics["raw_abs_width_error"], 0.2)
    assert np.isclose(metrics["clipped_abs_height_error"], 0.2)
    assert np.isclose(metrics["clipped_abs_width_error"], 0.2)


def test_clipping_reduces_only_dimensions_affected_by_image_boundary():
    native = np.array([0.1, 0.2, 0.9, 0.8])
    raw = np.array([-0.1, 0.2, 0.9, 0.8])
    metrics = dimension_metrics(raw, native)
    assert np.isclose(metrics["raw_abs_height_error"], 0.2)
    assert np.isclose(metrics["clipped_abs_height_error"], 0.0)
    assert np.isclose(metrics["raw_abs_width_error"], 0.0)
    assert np.isclose(metrics["clipped_abs_width_error"], 0.0)
    assert metrics["clipped_boundary_count"] == 1
    assert metrics["raw_outside_image"] == 1


def test_signed_bias_does_not_replace_absolute_error():
    native = np.array([0.2, 0.3, 0.6, 0.7])
    too_tall = dimension_metrics(np.array([0.1, 0.3, 0.7, 0.7]), native)
    too_short = dimension_metrics(np.array([0.3, 0.3, 0.5, 0.7]), native)
    assert np.isclose(too_tall["clipped_height_error"], 0.2)
    assert np.isclose(too_short["clipped_height_error"], -0.2)
    assert np.isclose(too_tall["clipped_abs_height_error"], 0.2)
    assert np.isclose(too_short["clipped_abs_height_error"], 0.2)
