import numpy as np
import pytest
from research.p53_native_bbox_feature_inspection import describe_ragged_feature


def test_variable_length_boxes_and_frames_are_inspected_per_object():
    boxes = [np.array([[.1, .2, .5, .6], [.2, .3, .7, .8]]), np.array([[0., 0., 1., 1.]])]
    result = describe_ragged_feature(boxes, 24, "bboxes")
    assert result["object_count"] == 2
    assert result["per_object_lengths"] == [2, 1]
    assert result["all_values_finite"] is True


def test_bbox_frames_preserve_variable_lengths():
    frames = [np.array([[0], [3], [8]]), np.array([[2]])]
    result = describe_ragged_feature(frames, 24, "bbox_frames")
    assert result["per_object_lengths"] == [3, 1]
    assert result["first_three_nonempty_objects_sample"] == [[0, 3, 8], [2]]


def test_rejects_frame_outside_video():
    with pytest.raises(ValueError, match="out-of-range"):
        describe_ragged_feature([np.array([[24]])], 24, "bbox_frames")


def test_rejects_wrong_box_width():
    with pytest.raises(ValueError, match="unexpected shape"):
        describe_ragged_feature([np.array([[.1, .2, .3]])], 24, "bboxes")


def test_rejects_nonfinite_boxes():
    result = describe_ragged_feature([np.array([[np.nan, 0., 1., 1.]])], 24, "bboxes")
    assert result["all_values_finite"] is False
