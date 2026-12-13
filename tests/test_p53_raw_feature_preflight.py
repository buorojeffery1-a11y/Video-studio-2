import numpy as np
import pytest

from research.p53_raw_feature_preflight import (
    inspect_sample, summarize_array, validate_segmentation,
)


def sample():
    seg = np.zeros((3, 4, 4), dtype=np.uint16)
    seg[:, 1:3, 1:3] = 1
    seg[1:, 0:2, 0:2] = 2
    return {
        "video": np.zeros((3, 4, 4, 3), dtype=np.uint8),
        "segmentations": seg,
        "depth": np.arange(48, dtype=np.uint16).reshape(3, 4, 4, 1),
        "instances": {
            "asset_id": np.array([b"asset-a", b"asset-b"]),
            "positions": np.zeros((2, 3, 3), dtype=np.float32),
        },
        "camera": {"positions": np.zeros((3, 3), dtype=np.float32)},
        "metadata": {"num_frames": 3},
    }


def test_summary_preserves_raw_dtype_shape_and_range():
    result = summarize_array(np.array([0, 10, 20], dtype=np.uint16))
    assert result["dtype"] == "uint16"
    assert result["shape"] == [3]
    assert result["min"] == 0
    assert result["max"] == 20


def test_segmentation_ids_checked_without_renumbering():
    result = validate_segmentation(sample()["segmentations"], 2)
    assert result["ids_union"] == [0, 1, 2]
    assert result["mapping_range_valid"] is True
    assert result["visible_object_ids_per_frame"] == [[1], [1, 2], [1, 2]]


def test_unexpected_segmentation_id_fails_range_check():
    seg = np.array([[[0, 3]]], dtype=np.uint16)
    result = validate_segmentation(seg, 2)
    assert result["unexpected_ids"] == [3]
    assert result["mapping_range_valid"] is False


def test_inspection_does_not_decode_or_normalize():
    result = inspect_sample(sample())
    assert result["decoding_performed"] is False
    assert result["normalization_performed"] is False
    assert result["object_count"] == 2
    assert result["frame_count_matches_metadata"] is True


def test_nonfinite_values_are_reported_not_hidden():
    result = summarize_array(np.array([1.0, np.nan], dtype=np.float32))
    assert result["finite"] is False


def test_bad_segmentation_shape_rejected():
    with pytest.raises(ValueError):
        validate_segmentation(np.zeros((4, 4), dtype=np.uint8), 1)
