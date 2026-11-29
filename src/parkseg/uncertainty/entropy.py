"""Pixel-level entropy for calibrated probability maps."""

import numpy as np


def normalized_predictive_entropy(probabilities: np.ndarray, *, class_axis: int = 0) -> np.ndarray:
    """Return per-pixel Shannon entropy normalized to [0, 1]."""
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim < 2:
        raise ValueError("Expected a class axis and at least one spatial dimension.")
    classes = values.shape[class_axis]
    if classes < 2:
        raise ValueError("At least two class probabilities are required.")
    if np.any(values < 0) or not np.all(np.isfinite(values)):
        raise ValueError("Probabilities must be finite and non-negative.")
    totals = values.sum(axis=class_axis, keepdims=True)
    if np.any(totals <= 0):
        raise ValueError("Each pixel must have positive total probability.")
    values = values / totals
    entropy = -(values * np.log(np.clip(values, 1e-12, 1))).sum(axis=class_axis)
    return (entropy / np.log(classes)).astype(np.float32)
