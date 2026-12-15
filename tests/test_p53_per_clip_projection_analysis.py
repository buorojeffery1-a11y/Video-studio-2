import pytest

from research.p53_per_clip_projection_analysis import (
    analyze_dataset,
    average_ranks,
    pearson_correlation,
    spearman_correlation,
)


def test_average_ranks_handles_ties():
    assert average_ranks([10, 20, 20, 40]).tolist() == [1.0, 2.5, 2.5, 4.0]


def test_spearman_perfect_monotonic_relationships():
    assert spearman_correlation([1, 2, 3, 4], [2, 4, 6, 8]) == pytest.approx(1.0)
    assert spearman_correlation([1, 2, 3, 4], [8, 6, 4, 2]) == pytest.approx(-1.0)


def test_correlations_return_none_for_constant_or_too_short_inputs():
    assert pearson_correlation([1, 1, 1], [2, 3, 4]) is None
    assert spearman_correlation([1, 2], [2, 3]) is None


def test_analysis_splits_clips_by_boundary_fraction_and_preserves_safety():
    metrics = {
        "clipped_box_mae": {"mean": 0.1},
        "clipped_center_mae": {"mean": 0.05},
        "clipped_size_mae": {"mean": 0.08},
        "clipped_abs_height_error": {"mean": 0.07},
        "clipped_abs_width_error": {"mean": 0.09},
        "clipped_height_error": {"mean": 0.02},
        "clipped_width_error": {"mean": 0.03},
        "outside_image_fraction": 0.0,
    }
    clips = []
    for index, outside in enumerate([0.0, 0.1, 0.2, 0.3]):
        row = dict(metrics)
        row["outside_image_fraction"] = outside
        row["clipped_box_mae"] = {"mean": 0.1 + outside}
        clips.append({"clip_index": index, "pairs": 10, "scales": {"1.0": row}})
    result = analyze_dataset({
        "dataset": "synthetic-test",
        "per_clip": clips,
    })
    assert result["clips_audited"] == 4
    assert result["lower_boundary_fraction_group"]["clips"] == 2
    assert result["higher_boundary_fraction_group"]["clips"] == 2
    assert result["clip_level_relationships"]["outside_fraction_vs_clipped_box_mae"]["spearman_rho"] == pytest.approx(1.0)
