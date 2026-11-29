"""Explicitly parameterized binary segmentation losses."""

from __future__ import annotations

import torch
import torch.nn.functional as F

SUPPORTED_LOSSES = ("cross_entropy", "bce", "dice", "focal", "tversky", "bce_dice")


def segmentation_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    name: str = "cross_entropy",
    focal_alpha: float = 0.25,
    focal_gamma: float = 2.0,
    tversky_alpha: float = 0.5,
    tversky_beta: float = 0.5,
    smooth: float = 1.0,
) -> torch.Tensor:
    """Calculate a scalar binary segmentation loss for B×2×H×W logits."""
    if logits.ndim != 4 or logits.shape[1] != 2:
        raise ValueError("Expected binary segmentation logits shaped B×2×H×W.")
    if target.shape != (logits.shape[0], logits.shape[2], logits.shape[3]):
        raise ValueError("Target must be B×H×W and match the logits spatial dimensions.")
    if name not in SUPPORTED_LOSSES:
        raise ValueError(f"Unsupported loss {name!r}; choose one of {SUPPORTED_LOSSES}.")
    if not 0 <= focal_alpha <= 1 or focal_gamma < 0:
        raise ValueError("Focal alpha must be in [0, 1] and gamma non-negative.")
    if tversky_alpha < 0 or tversky_beta < 0 or smooth <= 0:
        raise ValueError("Tversky weights must be non-negative and smooth positive.")
    if torch.any((target != 0) & (target != 1)):
        raise ValueError("Target masks must contain only binary classes 0 and 1.")
    target = target.to(dtype=torch.long)
    ce = F.cross_entropy(logits, target)
    if name == "cross_entropy":
        return ce
    foreground_logit = logits[:, 1] - logits[:, 0]
    foreground = torch.sigmoid(foreground_logit)
    binary_target = target.to(dtype=foreground.dtype)
    bce_map = F.binary_cross_entropy_with_logits(foreground_logit, binary_target, reduction="none")
    bce = bce_map.mean()
    reduce_axes = (1, 2)
    true_positive = (foreground * binary_target).sum(dim=reduce_axes)
    false_positive = (foreground * (1 - binary_target)).sum(dim=reduce_axes)
    false_negative = ((1 - foreground) * binary_target).sum(dim=reduce_axes)
    dice = 1 - ((2 * true_positive + smooth) / (2 * true_positive + false_positive + false_negative + smooth)).mean()
    if name == "bce":
        return bce
    if name == "dice":
        return dice
    if name == "bce_dice":
        return (bce + dice) / 2
    if name == "focal":
        probability_correct = torch.exp(-bce_map)
        alpha_factor = torch.where(binary_target > 0, focal_alpha, 1 - focal_alpha)
        return (alpha_factor * (1 - probability_correct).pow(focal_gamma) * bce_map).mean()
    tversky = (true_positive + smooth) / (true_positive + tversky_alpha * false_positive + tversky_beta * false_negative + smooth)
    return 1 - tversky.mean()
