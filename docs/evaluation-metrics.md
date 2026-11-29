# Evaluation metrics

`parkseg.validation.metrics.binary_metrics` reports foreground and background IoU, mean IoU, Dice/F1, precision, recall, specificity, balanced accuracy, pixel accuracy, average precision and PR-AUC from per-pixel probabilities.

Undefined denominators return `null`: foreground IoU/Dice are undefined when both prediction and target are empty; precision is undefined with no predicted positives; recall is undefined with no target positives; specificity is undefined for positive-only targets. Average precision and PR-AUC are undefined for negative-only targets. Pixel accuracy remains defined for every non-empty image. Probabilities must be finite and in `[0, 1]`; the threshold is recorded with each run.

Per-image metric aggregation excludes undefined values and averages the remaining images without weighting. Boundary metrics are available as standalone pixel-space utilities but are not included in experiment reports. Confidence intervals, geographic macro/micro summaries and calibration metrics remain unavailable. Development holdout runs are not official-split or city-held-out evaluations.
