"""Pixel-space boundary metrics for binary segmentation masks."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def binary_boundary_metrics(prediction: np.ndarray, target: np.ndarray, *, tolerance_pixels: int = 1) -> dict[str, float | int | None]:
    """Compare 4-connected mask boundaries with an explicit pixel tolerance.

    Physical distances are intentionally omitted because image resolution and
    CRS are not available for all ParkSeg12k samples.
    """
    predicted = np.asarray(prediction).astype(bool)
    truth = np.asarray(target).astype(bool)
    if predicted.shape != truth.shape or predicted.ndim != 2:
        raise ValueError("Prediction and target must be same-sized 2D masks.")
    if tolerance_pixels < 0:
        raise ValueError("tolerance_pixels must be non-negative.")
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    predicted_edge = predicted & ~ndimage.binary_erosion(predicted, structure=cross, border_value=0)
    truth_edge = truth & ~ndimage.binary_erosion(truth, structure=cross, border_value=0)
    pred_count, truth_count = int(predicted_edge.sum()), int(truth_edge.sum())
    if pred_count == 0 and truth_count == 0:
        return {"boundary_iou": None, "boundary_precision": None, "boundary_recall": None, "boundary_f1": None, "average_symmetric_surface_distance_pixels": None, "hausdorff_distance_pixels": None, "predicted_boundary_pixels": 0, "target_boundary_pixels": 0, "tolerance_pixels": tolerance_pixels}
    pred_distance = ndimage.distance_transform_edt(~predicted_edge) if pred_count else np.full(predicted.shape, np.inf)
    truth_distance = ndimage.distance_transform_edt(~truth_edge) if truth_count else np.full(truth.shape, np.inf)
    precision = float(np.mean(truth_distance[predicted_edge] <= tolerance_pixels)) if pred_count else None
    recall = float(np.mean(pred_distance[truth_edge] <= tolerance_pixels)) if truth_count else None
    f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else 0.0 if precision is not None and recall is not None else None
    pred_band = ndimage.binary_dilation(predicted_edge, iterations=tolerance_pixels) if tolerance_pixels else predicted_edge
    truth_band = ndimage.binary_dilation(truth_edge, iterations=tolerance_pixels) if tolerance_pixels else truth_edge
    band_union = int(np.logical_or(pred_band, truth_band).sum())
    boundary_iou = float(np.logical_and(pred_band, truth_band).sum() / band_union) if band_union else None
    if pred_count and truth_count:
        predicted_to_truth = truth_distance[predicted_edge]
        truth_to_predicted = pred_distance[truth_edge]
        assd = float((predicted_to_truth.mean() + truth_to_predicted.mean()) / 2)
        distances = np.concatenate((predicted_to_truth, truth_to_predicted))
        hausdorff = float(distances.max())
    else:
        assd = hausdorff = None
    return {"boundary_iou": boundary_iou, "boundary_precision": precision, "boundary_recall": recall, "boundary_f1": f1, "average_symmetric_surface_distance_pixels": assd, "hausdorff_distance_pixels": hausdorff, "predicted_boundary_pixels": pred_count, "target_boundary_pixels": truth_count, "tolerance_pixels": tolerance_pixels}
