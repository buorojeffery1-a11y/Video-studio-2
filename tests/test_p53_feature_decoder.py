import numpy as np
import pytest

from research.p53_feature_decoder import (
    decode_depth,
    decode_flow,
    decode_normals,
    decode_object_coordinates,
)


def test_depth_uses_clip_metadata_range():
    raw = np.array([0, 32768, 65535], dtype=np.uint16)
    decoded = decode_depth(raw, [1.0, 11.0])
    assert decoded.dtype == np.float32
    assert decoded[0] == pytest.approx(1.0)
    assert decoded[-1] == pytest.approx(11.0)
    assert decoded[1] == pytest.approx(1.0 + 10.0 * 32768 / 65535)


def test_flow_preserves_delta_row_delta_column_channel_order():
    raw = np.array([[[0, 65535], [32768, 16384]]], dtype=np.uint16)
    decoded = decode_flow(raw, [-4.0, 4.0])
    assert decoded.shape == raw.shape
    assert decoded[0, 0, 0] == pytest.approx(-4.0)
    assert decoded[0, 0, 1] == pytest.approx(4.0)
    assert decoded[0, 1, 0] > decoded[0, 1, 1]


def test_normals_decode_to_signed_unit_interval():
    raw = np.array([[[0, 32768, 65535]]], dtype=np.uint16)
    decoded = decode_normals(raw)
    assert decoded.dtype == np.float32
    assert decoded[0, 0, 0] == pytest.approx(-1.0)
    assert decoded[0, 0, 1] == pytest.approx(2 * 32768 / 65535 - 1, abs=1e-9)
    assert decoded[0, 0, 2] == pytest.approx(1.0)


def test_object_coordinates_decode_to_zero_one_interval():
    raw = np.array([[[0, 32768, 65535]]], dtype=np.uint16)
    decoded = decode_object_coordinates(raw)
    assert decoded.dtype == np.float32
    assert decoded[0, 0, 0] == pytest.approx(0.0)
    assert decoded[0, 0, 1] == pytest.approx(32768 / 65535, abs=1e-7)
    assert decoded[0, 0, 2] == pytest.approx(1.0)


@pytest.mark.parametrize("bad_range", [
    [1.0], [2.0, 1.0], [float("nan"), 2.0],
    [0.0, float("inf")], [0.0, 1.0, 2.0],
])
def test_invalid_metadata_ranges_are_rejected(bad_range):
    with pytest.raises(ValueError):
        decode_depth(np.array([0], dtype=np.uint16), bad_range)


def test_non_uint16_input_is_rejected():
    with pytest.raises(TypeError):
        decode_depth(np.array([0.5], dtype=np.float32), [0.0, 1.0])


def test_flow_with_wrong_channel_count_is_rejected():
    with pytest.raises(ValueError):
        decode_flow(np.zeros((2, 4, 3), dtype=np.uint16), [-1.0, 1.0])
