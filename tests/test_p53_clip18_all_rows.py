import pytest

from research.p53_clip18_all_rows import summarize_candidate_rows


def test_ranks_rows_by_mean_and_counts_frame_wins():
    frames = [
        {"frame": 0, "native_annotation_present": True,
         "candidate_rows": {"0": {"clipped_box_mae": 0.2}, "1": {"clipped_box_mae": 0.1}}},
        {"frame": 1, "native_annotation_present": True,
         "candidate_rows": {"0": {"clipped_box_mae": 0.1}, "1": {"clipped_box_mae": 0.3}}},
        {"frame": 2, "native_annotation_present": False,
         "candidate_rows": {"0": {"clipped_box_mae": None}, "1": {"clipped_box_mae": None}}},
    ]
    result = summarize_candidate_rows(frames, 2)
    ranked = result["candidate_rows_ranked"]
    assert ranked[0]["geometry_row"] == 0
    assert ranked[0]["mean_clipped_mae"] == pytest.approx(0.15)
    assert ranked[0]["frame_win_count"] == 1
    assert ranked[1]["frame_win_count"] == 1
    assert result["annotated_frame_count"] == 2


def test_ties_resolve_to_lower_row_index():
    frames = [{"frame": 0, "native_annotation_present": True,
               "candidate_rows": {"0": {"clipped_box_mae": 0.1},
                                  "1": {"clipped_box_mae": 0.1}}}]
    result = summarize_candidate_rows(frames, 2)
    assert result["candidate_rows_ranked"][0]["frame_win_count"] == 1
    assert result["candidate_rows_ranked"][1]["frame_win_count"] == 0


def test_no_annotation_produces_no_mean():
    frames = [{"frame": 0, "native_annotation_present": False,
               "candidate_rows": {"0": {"clipped_box_mae": None}}}]
    result = summarize_candidate_rows(frames, 1)
    assert result["candidate_rows_ranked"][0]["mean_clipped_mae"] is None
    assert result["candidate_rows_ranked"][0]["frame_win_count"] == 0
