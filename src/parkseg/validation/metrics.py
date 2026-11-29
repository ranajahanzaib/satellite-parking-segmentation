"""Binary segmentation metrics with explicit undefined and empty-mask rules."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import auc, average_precision_score, precision_recall_curve


def binary_metrics(prediction: np.ndarray, target: np.ndarray, threshold: float = 0.5) -> dict[str, float | None]:
    """Compute foreground and background pixel metrics from probabilities.

    IoU, Dice/F1, precision and recall are undefined when their denominators
    are empty. Average precision and PR-AUC are undefined for negative-only
    targets; specificity is undefined for positive-only targets. Pixel
    accuracy remains defined for every non-empty image.
    """
    scores = np.asarray(prediction, dtype=np.float64)
    raw_target = np.asarray(target)
    truth = raw_target.astype(bool)
    if scores.shape != truth.shape:
        raise ValueError(f"prediction and target shapes differ: {scores.shape} != {truth.shape}")
    if scores.size == 0:
        raise ValueError("prediction and target must contain at least one pixel.")
    if not np.all(np.isfinite(scores)) or np.any((scores < 0) | (scores > 1)):
        raise ValueError("prediction probabilities must be finite values in [0, 1].")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1].")
    pred = scores >= threshold
    tp = int(np.logical_and(pred, truth).sum())
    fp = int(np.logical_and(pred, ~truth).sum())
    fn = int(np.logical_and(~pred, truth).sum())
    tn = int(np.logical_and(~pred, ~truth).sum())
    union = tp + fp + fn
    positive_count = tp + fn
    negative_count = tn + fp
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / positive_count if positive_count else None
    specificity = tn / negative_count if negative_count else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    iou = tp / union if union else None
    background_union = tn + fp + fn
    background_iou = tn / background_union if background_union else None
    defined_ious = [value for value in (iou, background_iou) if value is not None]
    if positive_count:
        curve_precision, curve_recall, _ = precision_recall_curve(truth.ravel(), scores.ravel())
        pr_auc = float(auc(curve_recall, curve_precision))
        average_precision = float(average_precision_score(truth.ravel(), scores.ravel()))
    else:
        pr_auc = average_precision = None
    defined_recall = [value for value in (recall, specificity) if value is not None]
    return {
        "tp": float(tp), "fp": float(fp), "fn": float(fn), "tn": float(tn),
        "iou": iou, "foreground_iou": iou, "background_iou": background_iou,
        "mean_iou": float(np.mean(defined_ious)) if defined_ious else None,
        "dice": f1, "f1": f1, "precision": precision, "recall": recall,
        "specificity": specificity,
        "balanced_accuracy": float(np.mean(defined_recall)) if defined_recall else None,
        "pixel_accuracy": (tp + tn) / scores.size,
        "average_precision": average_precision,
        "pr_auc": pr_auc,
        "target_positive_pixels": positive_count,
        "target_negative_pixels": negative_count,
    }
