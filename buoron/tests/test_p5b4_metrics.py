import pytest
import torch

from buoron_core.p5b4_metrics import masked_trajectory_mae, visibility_metrics


def test_masked_trajectory_mae_ignores_invisible_points():
    prediction = torch.tensor([[[0.2, 0.4], [0.9, 0.9]]])
    target = torch.tensor([[[0.0, 0.2], [0.0, 0.0]]])
    mask = torch.tensor([[1, 0]])
    assert masked_trajectory_mae(prediction, target, mask) == pytest.approx(0.2)


def test_masked_trajectory_mae_accepts_trailing_singleton_mask():
    prediction = torch.tensor([[[0.5, 0.5]]])
    target = torch.tensor([[[0.0, 1.0]]])
    mask = torch.tensor([[[1]]])
    assert masked_trajectory_mae(prediction, target, mask) == pytest.approx(0.5)


def test_masked_trajectory_mae_rejects_empty_visible_targets():
    values = torch.zeros((1, 2, 2))
    with pytest.raises(ValueError, match="no visible"):
        masked_trajectory_mae(values, values, torch.zeros((1, 2)))


def test_visibility_metrics_reports_threshold_and_counts():
    probabilities = torch.tensor([0.9, 0.8, 0.2, 0.1])
    targets = torch.tensor([1, 0, 1, 0])
    result = visibility_metrics(probabilities, targets, threshold=0.5)
    assert result["true_positive"] == 1
    assert result["false_positive"] == 1
    assert result["false_negative"] == 1
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(0.5)
    assert result["f1"] == pytest.approx(0.5)
    assert result["threshold"] == 0.5


def test_visibility_metrics_rejects_invalid_threshold_and_nonbinary_targets():
    probabilities = torch.tensor([0.5])
    with pytest.raises(ValueError, match="threshold"):
        visibility_metrics(probabilities, torch.tensor([1]), threshold=1.1)
    with pytest.raises(ValueError, match="binary"):
        visibility_metrics(probabilities, torch.tensor([2]))
