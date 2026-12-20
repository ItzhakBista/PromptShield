"""Executable checks for the read-only Compare Models reporting layer.

Run: python -m pytest -q test_compare_models_core.py
Uses synthetic statistics only; does not touch the user's frozen Test split.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import json

import pandas as pd
import pytest

from compare_models_core import (
    MODEL_ORDER, LEARNED_MODELS, confusion_table, load_compare_artifacts,
)


def _rates(tn, fp, fn, tp):
    n = tn + fp + fn + tp
    return {
        "n": n,
        "support_benign_0": tn + fp,
        "support_attack_1": tp + fn,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": (tp + tn) / n,
        "precision": tp / (tp + fp),
        "recall": tp / (tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "false_positive_rate": fp / (fp + tn),
    }


def _write_fixture(root: Path):
    (root / "outputs" / "evaluation").mkdir(parents=True)
    validation = []
    test = []
    pr = []
    # Uniform class support and n=100; SVM wins Validation but not necessarily Test.
    counts = [(0, 40, 0, 60), (34, 6, 5, 55), (35, 5, 5, 55),
              (36, 4, 4, 56), (33, 7, 2, 58)]
    val_f1 = [0.75, 0.90, 0.92, 0.96, 0.95]
    for i, model in enumerate(MODEL_ORDER):
        tn, fp, fn, tp = counts[i]
        measures = _rates(tn, fp, fn, tp)
        validation.append({
            "model": model, "f1": val_f1[i],
            "false_positive_rate": measures["false_positive_rate"],
            "fixed_tie_order": i,
        })
        test.append({
            "model": model, "split": "test", "is_frozen_default": model == "linear_svm",
            "configuration": f"config-{i}",
            "validation_f1": val_f1[i],
            "validation_false_positive_rate": measures["false_positive_rate"],
            "average_precision": float("nan") if i == 0 else 0.92 + i * 0.01,
            "score_type": "signed_margin" if model == "linear_svm" else
            "unavailable_hard_label" if i == 0 else "uncalibrated_model_probability",
            "prediction_time_batch_median_ms": 1.3 + i,
            "prediction_time_per_message_median_ms": (1.3 + i) / 100,
            "timing_note": "hard_label_numpy_shortcut" if i == 0 else "full_pipeline_vectorize_and_score",
            **measures,
        })
        if model in LEARNED_MODELS:
            for p, r, t in [(0.6, 1.0, 0.2), (0.8, 0.5, 0.6), (1.0, 0.0, None)]:
                pr.append({"model": model, "precision": p, "recall": r, "threshold": t})

    manifest = {
        "chosen_using": "validation_only", "test_was_not_used_for_selection": True,
        "fixed_model_order": list(MODEL_ORDER), "default_model": "linear_svm",
        "default_configuration": "C=10.0",
        "models": [
            {"model": model, "pipeline_sha256": hashlib.sha256(model.encode()).hexdigest()
             if model in LEARNED_MODELS else None}
            for model in MODEL_ORDER
        ],
    }
    (root / "selection_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    pd.DataFrame(validation).to_csv(root / "validation_results.csv", index=False)
    pd.DataFrame(test).to_csv(root / "metrics.csv", index=False)
    pd.DataFrame(pr).to_csv(root / "outputs" / "evaluation" / "precision_recall_curves.csv", index=False)


def test_round_trip_and_axes(tmp_path):
    _write_fixture(tmp_path)
    bundle = load_compare_artifacts(tmp_path)
    assert len(bundle["test"]) == 5
    assert set(bundle["pr"]["model"]) == set(LEARNED_MODELS)
    matrix = confusion_table(bundle["test"].loc[
        bundle["test"]["model"] == "linear_svm"
    ].iloc[0])
    assert matrix["Predicted Benign (0)"].tolist() == [36, 4]
    assert matrix["Predicted Attack (1)"].tolist() == [4, 56]


def test_detect_changed_default(tmp_path):
    _write_fixture(tmp_path)
    path = tmp_path / "selection_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["default_model"] = "random_forest"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="default"):
        load_compare_artifacts(tmp_path)


def test_detect_incorrect_confusion_metric(tmp_path):
    _write_fixture(tmp_path)
    path = tmp_path / "metrics.csv"
    frame = pd.read_csv(path)
    frame.loc[frame["model"] == "linear_svm", "f1"] = 0.123
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="f1"):
        load_compare_artifacts(tmp_path)


def test_missing_curve_fails_explicitly(tmp_path):
    _write_fixture(tmp_path)
    path = tmp_path / "outputs" / "evaluation" / "precision_recall_curves.csv"
    frame = pd.read_csv(path)
    frame = frame.loc[frame["model"] != "linear_svm"]
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="PR curves"):
        load_compare_artifacts(tmp_path)
