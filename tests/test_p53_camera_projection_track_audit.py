import pytest
from research.p53_camera_projection_track_audit import track_summary, box_from_points
import numpy as np


def test_track_summary_finds_worst_consecutive_run():
    rows = [
        {"frame_index": 0, "clipped_mae": 0.1},
        {"frame_index": 1, "clipped_mae": 0.2},
        {"frame_index": 2, "clipped_mae": 0.3},
        {"frame_index": 4, "clipped_mae": 0.9},
        {"frame_index": 5, "clipped_mae": 0.8},
        {"frame_index": 6, "clipped_mae": 0.7},
    ]
    result = track_summary(rows)
    assert result["frames_observed"] == 6
    assert result["best_consecutive_run"]["start_frame"] == 4
    assert result["best_consecutive_run"]["mean_clipped_mae"] == pytest.approx(0.8)


def test_track_summary_does_not_bridge_missing_frames():
    rows = [
        {"frame_index": 0, "clipped_mae": 0.9},
        {"frame_index": 2, "clipped_mae": 0.8},
        {"frame_index": 4, "clipped_mae": 0.7},
    ]
    assert track_summary(rows)["best_consecutive_run"]["length"] == 0


def test_box_from_points():
    points = np.array([[0.1, 0.8], [0.7, 0.2], [0.4, 0.5]])
    np.testing.assert_allclose(box_from_points(points), [0.1, 0.2, 0.7, 0.8])
