import numpy as np

from research.p53_multi_clip_box_residual_audit import box_metrics, project_box


def test_box_metrics_separates_center_and_size_error():
    native = np.array([0.2, 0.3, 0.6, 0.7])
    predicted = np.array([0.3, 0.4, 0.7, 0.8])
    metrics = box_metrics(predicted, native)
    assert np.isclose(metrics["center_mae"], 0.1)
    assert np.isclose(metrics["size_mae"], 0.0)
    assert np.isclose(metrics["box_mae"], 0.1)


def test_box_metrics_detects_size_error_without_center_error():
    native = np.array([0.2, 0.3, 0.6, 0.7])
    predicted = np.array([0.1, 0.2, 0.7, 0.8])
    metrics = box_metrics(predicted, native)
    assert np.isclose(metrics["center_mae"], 0.0)
    assert np.isclose(metrics["size_mae"], 0.2)


def test_project_box_returns_raw_and_clipped_yxyx():
    # Camera looks along -Z; every corner must be in front of it (negative Z).
    corners = np.array([
        [-1, -1, -4], [1, -1, -4], [-1, 1, -4], [1, 1, -4],
        [-1, -1, -2], [1, -1, -2], [-1, 1, -2], [1, 1, -2],
    ], dtype=np.float64)
    result = project_box(
        corners, np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]),
        50.0, 36.0, 128, 128
    )
    assert result is not None
    raw, clipped = result
    assert raw.shape == (4,)
    assert clipped.shape == (4,)
    assert np.all(clipped >= 0.0) and np.all(clipped <= 1.0)
    assert np.all(clipped[[0, 1]] <= clipped[[2, 3]])
