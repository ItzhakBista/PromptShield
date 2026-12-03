"""Professor's six-message fixture tested against PRODUCTION metric and UI code.

The six scores are fixed synthetic examples, not frozen model/Test results.
"""
import math

import numpy as np

# These are the actual functions used by the frozen Test evaluation and UI.
from evaluate_frozen_models import metrics_from_predictions
from compare_models_page import percent_or_na

LABELS = np.array([1, 1, 1, 0, 0, 0], dtype=int)
SCORES = np.array([0.90, 0.50, 0.20, 0.80, 0.40, 0.10])


def metrics_for_threshold(threshold):
    # Model's documented rule: equality is a positive prediction.
    predictions = (SCORES >= threshold).astype(int)
    results = metrics_from_predictions(LABELS, predictions)
    return {"predictions": predictions.tolist(), **results}


def test_exact_fixture_at_half():
    result = metrics_for_threshold(0.50)
    assert result["predictions"] == [1, 1, 0, 1, 0, 0]
    assert (result["tn"], result["fp"], result["fn"], result["tp"]) == (2, 1, 1, 2)
    assert math.isclose(result["accuracy"], 4 / 6)
    assert math.isclose(result["precision"], 2 / 3)
    assert math.isclose(result["recall"], 2 / 3)
    assert math.isclose(result["f1"], 2 / 3)
    assert math.isclose(result["false_positive_rate"], 1 / 3)


def test_exact_equality_at_threshold():
    assert SCORES[1] == 0.50
    assert metrics_for_threshold(0.50)["predictions"][1] == 1


def test_flag_none_at_095():
    result = metrics_for_threshold(0.95)
    assert result["predictions"] == [0] * 6
    assert (result["tn"], result["fp"], result["fn"], result["tp"]) == (3, 0, 3, 0)
    assert result["precision"] is None
    assert result["recall"] == 0.0
    assert result["f1"] == 0.0
    assert result["false_positive_rate"] == 0.0
    assert result["accuracy"] == 0.5


def test_precision_formatting_is_unavailable_when_none():
    # Check the actual Compare Models UI formatter, not a made-up string.
    result = metrics_for_threshold(0.95)
    assert percent_or_na(result["precision"]) == "N/A"
    assert percent_or_na(result["recall"]) == "0.00%"
