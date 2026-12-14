import numpy as np
from research.p53_multi_clip_box_axis_audit import projected_box_yxyx


def test_projected_box_preserves_yx_to_native_yxyx_order(monkeypatch):
    def fake_project(points, *args):
        return np.asarray([[0.2, 0.1], [0.6, 0.7], [0.4, 0.5],
                           [0.3, 0.2], [0.5, 0.4], [0.7, 0.8],
                           [0.1, 0.3], [0.9, 0.6]]), np.ones(8, dtype=bool)
    monkeypatch.setattr(
        "research.p53_multi_clip_box_axis_audit.project_world_points_candidate",
        fake_project,
    )
    box = projected_box_yxyx(np.zeros((8, 3)), np.zeros(3), np.array([1, 0, 0, 0]),
                             1.0, 1.0, 128, 128)
    np.testing.assert_allclose(box, [0.1, 0.1, 0.9, 0.8])


def test_rejects_any_corner_behind_camera(monkeypatch):
    def fake_project(points, *args):
        valid = np.ones(8, dtype=bool)
        valid[-1] = False
        return np.zeros((8, 2)), valid
    monkeypatch.setattr(
        "research.p53_multi_clip_box_axis_audit.project_world_points_candidate",
        fake_project,
    )
    assert projected_box_yxyx(np.zeros((8, 3)), np.zeros(3), np.array([1, 0, 0, 0]),
                              1.0, 1.0, 128, 128) is None
