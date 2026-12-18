"""Inference-only metrics for P5-B4 trajectory and visibility evaluation.

These helpers do not load data, create optimizers, or modify model weights.
"""
from __future__ import annotations

import torch


def masked_trajectory_mae(
    prediction: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
) -> float:
    """Mean absolute x/y error over visible target points only."""
    if prediction.shape != target.shape or prediction.ndim != 3 or prediction.shape[-1] != 2:
        raise ValueError("prediction and target must match [B,T,2]")
    if valid_mask.shape == prediction.shape[:2] + (1,):
        valid_mask = valid_mask.squeeze(-1)
    if valid_mask.shape != prediction.shape[:2]:
        raise ValueError("valid_mask must be [B,T] or [B,T,1]")
    if not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
        raise ValueError("trajectory tensors must be finite")
    mask = valid_mask.to(device=prediction.device, dtype=torch.bool)
    count = int(mask.sum().item())
    if count == 0:
        raise ValueError("no visible target points to evaluate")
    return float((prediction - target).abs()[mask].mean().item())


def visibility_metrics(
    probabilities: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    """Compute binary visibility precision/recall/F1 with explicit threshold."""
    if probabilities.shape != targets.shape:
        raise ValueError("probabilities and targets must have matching shapes")
    if probabilities.numel() == 0:
        raise ValueError("visibility tensors must not be empty")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0,1]")
    if not torch.isfinite(probabilities).all() or not torch.isfinite(targets).all():
        raise ValueError("visibility tensors must be finite")
    if (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("visibility probabilities must be in [0,1]")
    if ((targets != 0) & (targets != 1)).any():
        raise ValueError("visibility targets must be binary")
    predicted = probabilities >= threshold
    actual = targets.to(dtype=torch.bool)
    tp = int((predicted & actual).sum().item())
    fp = int((predicted & ~actual).sum().item())
    fn = int((~predicted & actual).sum().item())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": float(threshold),
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "samples": int(targets.numel()),
    }
