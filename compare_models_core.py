"""PromptShield Compare Models: validated, read-only evaluation artifacts.

This module has no Streamlit dependency and intentionally never loads model
pipelines or the dataset. Test was already evaluated in a separate frozen run.
"""
from __future__ import annotations

from pathlib import Path
import json
import math

import pandas as pd

MODEL_ORDER = (
    "majority_baseline",
    "multinomial_naive_bayes",
    "l1_logistic_regression",
    "linear_svm",
    "random_forest",
)
MODEL_TITLES = {
    "majority_baseline": "Majority Baseline",
    "multinomial_naive_bayes": "Multinomial Naive Bayes",
    "l1_logistic_regression": "L1 Logistic Regression",
    "linear_svm": "Linear SVM",
    "random_forest": "Random Forest",
}
LEARNED_MODELS = tuple(m for m in MODEL_ORDER if m != "majority_baseline")
METRIC_COLUMNS = (
    "model", "split", "n", "support_benign_0", "support_attack_1",
    "tn", "fp", "fn", "tp", "accuracy", "precision", "recall", "f1",
    "false_positive_rate", "average_precision", "score_type",
    "prediction_time_batch_median_ms", "prediction_time_per_message_median_ms",
    "timing_note", "is_frozen_default", "configuration", "validation_f1",
    "validation_false_positive_rate",
)
PR_COLUMNS = ("model", "precision", "recall", "threshold")
CLASS_LABEL_CONTEXT = {
    "positive_label": 1,
    "positive_label_meaning": "attack-labelled",
    "negative_label": 0,
    "negative_label_meaning": "benign-labelled",
}
PR_CONTEXT = {"split": "test", **CLASS_LABEL_CONTEXT}


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...], name: str) -> None:
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing columns: {', '.join(sorted(missing))}")


def validate_pr_export_context(pr: pd.DataFrame, manifest: dict) -> None:
    """Check portable PR metadata against the frozen model registry."""
    _require_columns(pr, (*PR_CONTEXT, "pipeline_sha256"), "precision_recall_curves.csv")
    for column, expected in PR_CONTEXT.items():
        if not pr[column].eq(expected).all():
            raise ValueError(f"Invalid PR export context: {column}")
    versions = {
        entry["model"]: entry["pipeline_sha256"]
        for entry in manifest["models"] if entry["model"] in LEARNED_MODELS
    }
    if not pr["pipeline_sha256"].eq(pr["model"].map(versions)).all():
        raise ValueError("PR export model versions do not match selection_manifest.json")


def _exactly_five(frame: pd.DataFrame, name: str) -> None:
    models = frame["model"].tolist()
    if len(models) != len(MODEL_ORDER) or set(models) != set(MODEL_ORDER):
        raise ValueError(f"{name} must contain one row for each of the five methods")
    if frame["model"].duplicated().any():
        raise ValueError(f"{name} contains duplicate model names")


def _compare_float(name: str, recorded: float, expected: float | None) -> None:
    if expected is None:
        if not pd.isna(recorded):
            raise ValueError(f"{name} must be unavailable (N/A)")
    elif pd.isna(recorded) or not math.isclose(
        float(recorded), float(expected), rel_tol=1e-8, abs_tol=1e-9
    ):
        raise ValueError(f"{name}: exported {recorded!r} != recomputed {expected!r}")


def _safe_div(a: int, b: int) -> float | None:
    return a / b if b else None


def _validate_test_metrics(test: pd.DataFrame) -> None:
    _require_columns(test, METRIC_COLUMNS, "metrics.csv")
    _exactly_five(test, "metrics.csv")
    if set(test["split"].tolist()) != {"test"}:
        raise ValueError("metrics.csv must be Test-only")
    if test["n"].nunique() != 1 or test["n"].iloc[0] <= 0:
        raise ValueError("All methods must have the same positive Test sample count")
    if test["support_benign_0"].nunique() != 1 or test["support_attack_1"].nunique() != 1:
        raise ValueError("All methods must have identical Test class support")

    for row in test.itertuples(index=False):
        n, tn, fp, fn, tp = (int(getattr(row, key)) for key in ("n", "tn", "fp", "fn", "tp"))
        benign = int(row.support_benign_0)
        attack = int(row.support_attack_1)
        if min(tn, fp, fn, tp) < 0 or min(benign, attack) < 0:
            raise ValueError(f"{row.model}: negative confusion/support counts")
        if tn + fp != benign or fn + tp != attack or benign + attack != n:
            raise ValueError(f"{row.model}: confusion counts do not match class support")
        calculated = {
            "accuracy": _safe_div(tp + tn, n),
            "precision": _safe_div(tp, tp + fp),
            "recall": _safe_div(tp, tp + fn),
            "f1": _safe_div(2 * tp, 2 * tp + fp + fn),
            "false_positive_rate": _safe_div(fp, fp + tn),
        }
        for name, expected in calculated.items():
            _compare_float(f"{row.model}.{name}", getattr(row, name), expected)
        if row.model == "majority_baseline":
            if not pd.isna(row.average_precision):
                raise ValueError("Majority Baseline must not have Average Precision")
        else:
            if not (0 <= float(row.average_precision) <= 1):
                raise ValueError(f"{row.model}: invalid Average Precision")
        for key in ("prediction_time_batch_median_ms", "prediction_time_per_message_median_ms"):
            if not math.isfinite(float(getattr(row, key))) or float(getattr(row, key)) < 0:
                raise ValueError(f"{row.model}: invalid prediction timing")


def load_compare_artifacts(root: Path) -> dict:
    """Read and cross-check saved artifacts, without reading Test rows or refitting.

    Returns source DataFrames untouched so CSV downloads remain faithful to files.
    """
    paths = {
        "manifest": root / "selection_manifest.json",
        "validation": root / "validation_results.csv",
        "test": root / "metrics.csv",
        "pr": root / "outputs" / "evaluation" / "precision_recall_curves.csv",
    }
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name} artifact: {path}")
    with paths["manifest"].open("r", encoding="utf-8") as source:
        manifest = json.load(source)
    if manifest.get("chosen_using") != "validation_only" or \
       manifest.get("test_was_not_used_for_selection") is not True or \
       manifest.get("fixed_model_order") != list(MODEL_ORDER):
        raise ValueError("Selection manifest does not certify frozen Validation-only selection")
    default = manifest.get("default_model")
    if default not in MODEL_ORDER:
        raise ValueError("Invalid frozen default model")

    validation = pd.read_csv(paths["validation"])
    test = pd.read_csv(paths["test"])
    pr = pd.read_csv(paths["pr"])

    _require_columns(validation, ("model", "f1", "false_positive_rate", "fixed_tie_order"), "validation_results.csv")
    _exactly_five(validation, "validation_results.csv")
    _validate_test_metrics(test)
    _require_columns(pr, PR_COLUMNS, "precision_recall_curves.csv")
    if pr.empty or set(pr["model"]) != set(LEARNED_MODELS):
        raise ValueError("PR curves must exist for four learned models, not the baseline")
    if pr[["precision", "recall"]].isna().any().any():
        raise ValueError("PR curve contains missing precision/recall coordinates")
    if not pr["precision"].between(0, 1).all() or not pr["recall"].between(0, 1).all():
        raise ValueError("PR curve values must lie between zero and one")
    for model in LEARNED_MODELS:
        if len(pr.loc[pr["model"] == model]) < 2:
            raise ValueError(f"Too few PR points for {model}")

    ranked_validation = validation.sort_values(
        ["f1", "false_positive_rate", "fixed_tie_order"],
        ascending=[False, True, True], kind="mergesort"
    )
    if ranked_validation.iloc[0]["model"] != default:
        raise ValueError("Frozen default does not match Validation ranking")
    for model in MODEL_ORDER:
        val_row = validation.loc[validation["model"] == model].iloc[0]
        test_row = test.loc[test["model"] == model].iloc[0]
        _compare_float(f"{model}.validation_f1", test_row["validation_f1"], val_row["f1"])
        _compare_float(
            f"{model}.validation_fpr",
            test_row["validation_false_positive_rate"],
            val_row["false_positive_rate"],
        )
        is_default = str(test_row["is_frozen_default"]).strip().lower() == "true"
        if is_default != (model == default):
            raise ValueError(f"{model}: frozen-default marker differs from manifest")
        if model == "linear_svm" and test_row["score_type"] != "signed_margin":
            raise ValueError("SVM score type must be signed_margin")
        if model == "majority_baseline" and test_row["score_type"] == "signed_margin":
            raise ValueError("Majority baseline cannot have a margin score")

    return {
        "manifest": manifest,
        "validation": validation,
        "test": test,
        "pr": pr,
        "paths": paths,
    }


def confusion_table(row: pd.Series) -> pd.DataFrame:
    """Rows=recorded labels and columns=predictions, as specified by assignment."""
    return pd.DataFrame({
        "Recorded label": ["Benign (0)", "Attack (1)"],
        "Predicted Benign (0)": [int(row["tn"]), int(row["fn"])],
        "Predicted Attack (1)": [int(row["fp"]), int(row["tp"])],
    })


def frozen_model_export_context(manifest: dict, model: str, *, split: str) -> dict[str, str | int | None]:
    """Identify the split and fitted pipeline for a stand-alone CSV."""
    entry = next((item for item in manifest.get("models", []) if item["model"] == model), {})
    return {
        "split": split,
        "model": model,
        "pipeline_sha256": entry.get("pipeline_sha256"),
        **CLASS_LABEL_CONTEXT,
    }
