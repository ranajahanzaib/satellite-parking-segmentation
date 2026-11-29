import numpy as np
import pytest

from parkseg.validation.metrics import binary_metrics


def test_binary_metrics_hand_example() -> None:
    result = binary_metrics(np.array([[.9, .8], [.1, .2]]), np.array([[1, 0], [0, 1]]))
    assert result["tp"] == 1
    assert result["fp"] == 1
    assert result["fn"] == 1
    assert result["iou"] == pytest.approx(1 / 3)
    assert result["f1"] == pytest.approx(.5)


def test_empty_union_is_undefined() -> None:
    result = binary_metrics(np.zeros((4, 4)), np.zeros((4, 4)))
    assert result["iou"] is None
    assert result["f1"] is None
    assert result["average_precision"] is None
    assert result["specificity"] == 1
    assert result["pixel_accuracy"] == 1


def test_positive_only_target_defines_recall_but_not_specificity() -> None:
    result = binary_metrics(np.array([[.8, .2]]), np.array([[1, 1]]))
    assert result["recall"] == .5
    assert result["specificity"] is None
    assert result["mean_iou"] == pytest.approx((1 / 2 + 0) / 2)


def test_probabilities_and_threshold_are_validated() -> None:
    with pytest.raises(ValueError, match="probabilities"):
        binary_metrics(np.array([[1.2]]), np.array([[1]]))
    with pytest.raises(ValueError, match="threshold"):
        binary_metrics(np.array([[.5]]), np.array([[1]]), threshold=2)


def test_shape_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError, match="shapes differ"):
        binary_metrics(np.zeros((2, 2)), np.zeros((3, 3)))
