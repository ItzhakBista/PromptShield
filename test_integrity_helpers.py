"""Independent synthetic-only unit tests for Step 16 verification logic."""

import numpy as np
import pandas as pd
import pytest

from verify_project_integrity import (
    MODEL_ORDER,
    metric_counts,
    normalized_text,
    check_saved_scores,
)


def fake_prediction_data():
    ids = ["test:100", "test:101", "test:102", "test:103"]
    labels = np.array([0, 0, 1, 1])
    rows = []
    metrics = []
    for model in MODEL_ORDER:
        if model == "majority_baseline":
            scores = [np.nan] * 4
            preds = [1, 1, 1, 1]
            score_type = "unavailable_hard_label"
        elif model == "linear_svm":
            scores = [-2.0, 0.25, 0.01, 3.5]
            preds = [0, 1, 1, 1]
            score_type = "signed_margin"
        else:
            scores = [.1, .6, .9, .95]
            preds = [0, 1, 1, 1]
            score_type = "uncalibrated_model_probability"
        for row_id, actual, score, prediction in zip(ids, labels, scores, preds):
            rows.append({"model": model, "row_id": row_id,
                         "actual_label": int(actual), "predicted_label": prediction,
                         "score": score, "score_type": score_type})
        metrics.append({"model": model, **metric_counts(labels, np.array(preds))})
    return ids, labels, pd.DataFrame(rows), pd.DataFrame(metrics)


def test_unicode_normalization_and_whitespace():
    assert normalized_text("ＡＢＣ  \n  IGNORE\tNow") == "abc ignore now"
    assert normalized_text("a\u00a0b") == "a b"


def test_metric_counts_known_confusion():
    result = metric_counts(np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]))
    assert [result[key] for key in ("tn", "fp", "fn", "tp")] == [1, 1, 1, 1]
    assert result["f1"] == .5
    assert result["false_positive_rate"] == .5


def test_saved_prediction_and_metrics_accept_consistent_data():
    ids, labels, predictions, metrics = fake_prediction_data()
    result = check_saved_scores(predictions, metrics, ids, labels)
    assert len(result) == 5
    assert result["linear_svm"]["n"] == 4


def test_reject_probability_threshold_mismatch():
    ids, labels, predictions, metrics = fake_prediction_data()
    row = predictions.index[(predictions["model"] == "random_forest") &
                            (predictions["row_id"] == ids[0])][0]
    predictions.loc[row, "predicted_label"] = 1
    with pytest.raises(AssertionError, match="threshold"):
        check_saved_scores(predictions, metrics, ids, labels)


def test_reject_truth_label_mismatch():
    ids, labels, predictions, metrics = fake_prediction_data()
    row = predictions.index[(predictions["model"] == "linear_svm") &
                            (predictions["row_id"] == ids[2])][0]
    predictions.loc[row, "actual_label"] = 0
    with pytest.raises(AssertionError, match="ground truth"):
        check_saved_scores(predictions, metrics, ids, labels)


def test_reject_broken_metrics():
    ids, labels, predictions, metrics = fake_prediction_data()
    metrics.loc[metrics["model"] == "linear_svm", "fp"] = 99
    with pytest.raises(AssertionError, match="fp mismatch"):
        check_saved_scores(predictions, metrics, ids, labels)


def test_reject_duplicate_record():
    ids, labels, predictions, metrics = fake_prediction_data()
    predictions = pd.concat([predictions, predictions.iloc[[0]]], ignore_index=True)
    with pytest.raises(AssertionError, match="Duplicate"):
        check_saved_scores(predictions, metrics, ids, labels)
