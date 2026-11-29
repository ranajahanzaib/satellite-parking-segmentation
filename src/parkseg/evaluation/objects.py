"""Connected-component object metrics (not native instance segmentation)."""

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment


def object_size_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    small_object_max_pixels: int = 64,
    match_iou_threshold: float = 0.5,
) -> dict[str, object]:
    """Match connected components one-to-one by maximum IoU.

    Object area is measured in pixels. A target is detected only when its
    one-to-one matched prediction reaches ``match_iou_threshold``.
    """
    pred = np.asarray(prediction).astype(bool)
    truth = np.asarray(target).astype(bool)
    if pred.shape != truth.shape or pred.ndim != 2:
        raise ValueError("Prediction and target must be same-sized 2D masks.")
    if small_object_max_pixels < 1:
        raise ValueError("small_object_max_pixels must be positive.")
    if not 0 < match_iou_threshold <= 1:
        raise ValueError("match_iou_threshold must be in (0, 1].")
    pred_labels, pred_count = ndimage.label(pred)
    target_labels, target_count = ndimage.label(truth)
    pred_sizes = np.bincount(pred_labels.ravel(), minlength=pred_count + 1)
    target_sizes = np.bincount(target_labels.ravel(), minlength=target_count + 1)
    intersections = np.zeros((target_count, pred_count), dtype=np.int64)
    overlap_mask = np.logical_and(pred, truth)
    if overlap_mask.any():
        pairs, counts = np.unique(np.stack((target_labels[overlap_mask] - 1, pred_labels[overlap_mask] - 1), axis=1), axis=0, return_counts=True)
        for (target_id, pred_id), count in zip(pairs, counts):
            intersections[target_id, pred_id] = count
    if intersections.size:
        target_areas = target_sizes[1:, None]
        pred_areas = pred_sizes[None, 1:]
        unions = target_areas + pred_areas - intersections
        ious = intersections / np.maximum(unions, 1)
        target_matches, pred_matches = linear_sum_assignment(-ious)
        matches = [(int(t), int(p), float(ious[t, p])) for t, p in zip(target_matches, pred_matches) if ious[t, p] >= match_iou_threshold]
    else:
        ious = np.zeros((target_count, pred_count), dtype=np.float64)
        matches = []
    matched_targets = {target_id for target_id, _, _ in matches}
    target_per_prediction = np.count_nonzero(intersections, axis=0) if pred_count else np.array([], dtype=np.int64)
    prediction_per_target = np.count_nonzero(intersections, axis=1) if target_count else np.array([], dtype=np.int64)
    tp = len(matches)
    fp = pred_count - tp
    fn = target_count - tp
    precision = tp / pred_count if pred_count else None
    recall = tp / target_count if target_count else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    small_targets = [index for index in range(target_count) if target_sizes[index + 1] <= small_object_max_pixels]
    large_targets = [index for index in range(target_count) if target_sizes[index + 1] > small_object_max_pixels]

    def size_bin(indices: list[int]) -> dict[str, int | float | None]:
        hits = sum(index in matched_targets for index in indices)
        misses = len(indices) - hits
        return {"target_objects": len(indices), "detected_objects": hits, "missed_objects": misses, "recall": hits / len(indices) if indices else None}

    return {
        "matching_rule": "maximum one-to-one connected-component IoU",
        "match_iou_threshold": match_iou_threshold,
        "component_connectivity": 4,
        "area_unit": "pixels",
        "target_components": target_count,
        "predicted_components": pred_count,
        "matched_objects": tp,
        "unmatched_prediction_components": fp,
        "missed_target_components": fn,
        "object_precision": precision,
        "object_recall": recall,
        "object_f1": f1,
        "mean_matched_iou": float(np.mean([iou for _, _, iou in matches])) if matches else None,
        "mean_absolute_matched_area_error_pixels": float(np.mean([abs(int(target_sizes[target_id + 1]) - int(pred_sizes[pred_id + 1])) for target_id, pred_id, _ in matches])) if matches else None,
        "fragmented_target_components": int(np.count_nonzero(prediction_per_target > 1)),
        "merged_prediction_components": int(np.count_nonzero(target_per_prediction > 1)),
        "by_target_size": {"small": size_bin(small_targets), "large": size_bin(large_targets)},
    }
