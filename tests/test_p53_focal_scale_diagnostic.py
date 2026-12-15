import pytest

from research.p53_focal_scale_diagnostic import scaled_focal_length


def test_scaled_focal_length_applies_multiplier():
    assert scaled_focal_length(35.0, 0.8) == pytest.approx(28.0)


@pytest.mark.parametrize("focal,multiplier", [
    (0.0, 1.0), (-1.0, 1.0), (float("nan"), 1.0),
    (35.0, 0.0), (35.0, -0.2), (35.0, float("inf")),
])
def test_scaled_focal_length_rejects_invalid_values(focal, multiplier):
    with pytest.raises(ValueError):
        scaled_focal_length(focal, multiplier)
