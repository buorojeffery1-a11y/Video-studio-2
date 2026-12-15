import pytest

from research.p53_boundary_exposure_analysis import boundary_exposure, analyze_records


def test_boundary_exposure_categories():
    assert boundary_exposure([0.1, 0.1, 0.9, 0.9])["severity"] == "fully_inside"
    assert boundary_exposure([-0.01, 0.1, 0.9, 0.9])["severity"] == "minor"
    assert boundary_exposure([-0.2, 0.1, 0.9, 0.9])["severity"] == "moderate"
    assert boundary_exposure([-0.6, 0.1, 0.9, 0.9])["severity"] == "severe"


def test_boundary_exposure_reports_area_and_edges():
    result = boundary_exposure([-0.1, 0.2, 0.9, 0.8])
    assert result["edge_crossings"] == 1
    assert result["outside_area_fraction"] == pytest.approx(0.1 / 1.0)


@pytest.mark.parametrize("box", [[0, 0, 0, 1], [0, 1, 1, 1], [0, 0, 1], [0, 0, 1, float("nan")]])
def test_boundary_exposure_rejects_invalid_boxes(box):
    with pytest.raises(ValueError):
        boundary_exposure(box)


def test_analyze_records_separates_severity_and_clipping_effect():
    records = [
        {"severity": "fully_inside", "outside_area_fraction": 0.0, "edge_crossings": 0,
         "raw_box_mae": 0.1, "clipped_box_mae": 0.1, "clipping_delta_box_mae": 0.0,
         "raw_center_mae": 0.02, "clipped_center_mae": 0.02, "raw_size_mae": 0.2,
         "clipped_size_mae": 0.2, "raw_abs_height_error": 0.1,
         "clipped_abs_height_error": 0.1, "raw_abs_width_error": 0.1,
         "clipped_abs_width_error": 0.1},
        {"severity": "severe", "outside_area_fraction": 0.5, "edge_crossings": 1,
         "raw_box_mae": 0.2, "clipped_box_mae": 0.05, "clipping_delta_box_mae": -0.15,
         "raw_center_mae": 0.03, "clipped_center_mae": 0.02, "raw_size_mae": 0.3,
         "clipped_size_mae": 0.1, "raw_abs_height_error": 0.2,
         "clipped_abs_height_error": 0.05, "raw_abs_width_error": 0.2,
         "clipped_abs_width_error": 0.05},
    ]
    result = analyze_records(records)
    assert result["matched_pairs"] == 2
    assert result["severity_groups"]["fully_inside"]["pairs"] == 1
    assert result["severity_groups"]["severe"]["clipping_improved_box_mae_pairs"] == 1
    assert result["severity_groups"]["severe"]["mean_clipping_delta_box_mae"] == pytest.approx(-0.15)
