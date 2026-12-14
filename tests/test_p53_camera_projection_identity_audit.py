import numpy as np

from research.p53_camera_projection_identity_audit import (
    build_frame_map,
    rank_geometry_matches,
)


def test_build_frame_map_preserves_sparse_native_frame_indices():
    result = build_frame_map(
        np.array([[0.1, 0.2, 0.3, 0.4], [0.2, 0.3, 0.4, 0.5]]),
        np.array([2, 7]),
    )
    assert sorted(result) == [2, 7]
    np.testing.assert_allclose(result[7], [0.2, 0.3, 0.4, 0.5])


def test_rank_geometry_matches_uses_lowest_finite_cost_and_skips_missing():
    costs = np.array([[0.4, np.nan], [0.1, 0.3], [0.2, 0.2]])
    ranked = rank_geometry_matches(costs, 0)
    assert [x["geometry_index"] for x in ranked] == [1, 2, 0]
    assert ranked[0]["mean_clipped_mae"] == 0.1
    assert rank_geometry_matches(costs, 1) == [
        {"geometry_index": 2, "mean_clipped_mae": 0.2},
        {"geometry_index": 1, "mean_clipped_mae": 0.3},
    ]


def test_rank_geometry_matches_empty_column():
    assert rank_geometry_matches(np.full((3, 2), np.nan), 1) == []
