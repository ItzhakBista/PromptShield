"""Read-only artifact validation for PromptShield Inspect Model Behaviour.

Does not load estimators, inspect raw Train/Test dataset rows, fit models,
or write any output.  All numbers come from saved, frozen experiment files.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from compare_models_core import load_compare_artifacts


def _csv(path: Path, columns: set[str], *, preserve_feature_names: bool = False) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    # TF-IDF may legitimately produce terms like "null", "nan", and "NA".
    # pandas normally interprets these literal word tokens as missing values.
    # Disable default NA coercion only for CSVs containing learned feature names.
    frame = pd.read_csv(path, keep_default_na=not preserve_feature_names)
    missing = columns - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
    if frame.empty:
        raise ValueError(f"{path.name}: empty CSV")
    return frame


def _json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as stream:
        result = json.load(stream)
    if not isinstance(result, dict):
        raise ValueError(f"{path.name}: expected a JSON object")
    return result


def _close(a: float, b: float) -> bool:
    return math.isclose(float(a), float(b), rel_tol=1e-7, abs_tol=1e-9)


def _check_fraction(frame: pd.DataFrame, columns: list[str], name: str) -> None:
    for field in columns:
        values = pd.to_numeric(frame[field], errors="raise")
        finite = values.dropna()
        if not np.isfinite(finite).all() or not finite.between(0, 1).all():
            raise ValueError(f"{name}.{field}: expected valid fractions [0,1]")


def load_behaviour_artifacts(root: Path) -> dict:
    """Validate and return saved analyses; Test is read only from prior exports."""
    root = Path(root)
    compare = load_compare_artifacts(root)
    manifest = compare["manifest"]
    chosen = manifest["default_model"]
    exp = root / "outputs" / "experiments"
    evaluation = root / "outputs" / "evaluation"
    eda = root / "outputs" / "eda"
    models = root / "outputs" / "models"

    threshold = _csv(exp / "logistic_threshold_sweep.csv", {
        "rule", "threshold", "threshold_label", "n", "alerts", "tn", "fp", "fn", "tp",
        "precision", "recall", "f1", "false_positive_rate",
    })
    threshold_meta = _json(exp / "logistic_threshold_sweep_metadata.json")
    if threshold_meta.get("split") != "validation" or threshold_meta.get("frozen_default_model") != chosen:
        raise ValueError("Threshold experiment is not the expected Validation-only study")
    numeric = threshold.loc[threshold["rule"] == "numeric_threshold"].copy()
    none = threshold.loc[threshold["rule"] == "flag_none"].copy()
    if len(numeric) != 21 or len(none) != 1:
        raise ValueError("Threshold sweep must contain 21 numeric rules and one flag-none rule")
    numeric = numeric.sort_values("threshold").reset_index(drop=True)
    if not np.allclose(numeric["threshold"], np.linspace(0.0, 1.0, 21), rtol=0, atol=1e-9):
        raise ValueError("Unexpected numeric threshold grid")
    if not np.all(np.diff(numeric["alerts"].astype(int)) <= 0):
        raise ValueError("Raising threshold unexpectedly increases alert count")
    for row in threshold.itertuples(index=False):
        if int(row.tp) + int(row.fp) != int(row.alerts):
            raise ValueError("Threshold alerts disagree with TP+FP")
        if sum(int(getattr(row, name)) for name in ("tn", "fp", "fn", "tp")) != int(row.n):
            raise ValueError("Threshold confusion counts do not total n")
    if int(none.iloc[0]["alerts"]) != 0 or int(none.iloc[0]["tp"]) != 0 or int(none.iloc[0]["fp"]) != 0:
        raise ValueError("flag none must issue zero alerts")
    frozen_log = compare["validation"].loc[
        compare["validation"]["model"] == "l1_logistic_regression"
    ].iloc[0]
    preset = numeric.loc[np.isclose(numeric["threshold"], 0.5)]
    if len(preset) != 1 or not _close(preset.iloc[0]["f1"], frozen_log["f1"]):
        raise ValueError("Preset 0.50 does not reproduce frozen Logistic Validation F1")
    if not _close(preset.iloc[0]["false_positive_rate"], frozen_log["false_positive_rate"]):
        raise ValueError("Preset 0.50 does not reproduce frozen Logistic Validation FPR")
    _check_fraction(numeric, ["precision", "recall", "f1", "false_positive_rate"], "threshold")

    sparsity = _csv(exp / "logistic_l1_sparsity.csv", {
        "C", "vocabulary_size", "nonzero_coefficients", "f1", "false_positive_rate", "nonzero_percent",
    }).sort_values("C").reset_index(drop=True)
    if len(sparsity) < 5 or (sparsity["C"] <= 0).any() or sparsity["C"].duplicated().any():
        raise ValueError("Sparsity needs >=5 distinct positive C values")
    if (sparsity["nonzero_coefficients"] < 0).any() or (
        sparsity["nonzero_coefficients"] > sparsity["vocabulary_size"]
    ).any():
        raise ValueError("Invalid active coefficient counts")
    if sparsity["vocabulary_size"].nunique() != 1:
        raise ValueError("Sparsity candidates must have identical vocabulary size")
    expected_percentage = 100 * sparsity["nonzero_coefficients"] / sparsity["vocabulary_size"]
    if not np.allclose(sparsity["nonzero_percent"], expected_percentage, atol=1e-6):
        raise ValueError("Sparsity percentages do not match recorded coefficients")
    _check_fraction(sparsity, ["f1", "false_positive_rate"], "sparsity")

    coefficients = _csv(
        models / "logistic_coefficients.csv",
        {"C", "feature", "coefficient"},
        preserve_feature_names=True,
    )
    # Retain literal words that look like NA markers, while still rejecting
    # genuinely empty feature names or non-finite numeric model weights.
    coefficients["C"] = pd.to_numeric(coefficients["C"], errors="raise")
    coefficients["coefficient"] = pd.to_numeric(coefficients["coefficient"], errors="coerce")
    invalid_names = coefficients["feature"].astype(str).str.strip().eq("")
    invalid_magnitudes = ~np.isfinite(coefficients["coefficient"].to_numpy(dtype=float))
    if invalid_names.any() or invalid_magnitudes.any():
        raise ValueError("Invalid coefficient names or magnitudes")
    for r in sparsity.itertuples(index=False):
        subset = coefficients.loc[np.isclose(coefficients["C"], r.C)]
        if len(subset) != int(r.vocabulary_size):
            raise ValueError(f"Coefficient vocabulary size mismatch at C={r.C}")
        if int((subset["coefficient"].abs() > 1e-10).sum()) != int(r.nonzero_coefficients):
            raise ValueError(f"Nonzero coefficient count mismatch at C={r.C}")

    selected_logistic = _json(models / "logistic_selection.json")
    chosen_c = float(selected_logistic["selected_C"])
    if not np.isclose(sparsity["C"], chosen_c).any():
        raise ValueError("Selected Logistic C is not represented in the sparsity table")

    legacy_ngram = _csv(exp / "logistic_ngram_comparison.csv", {
        "representation", "C", "vocabulary_size", "bigram_features", "nonzero_coefficients",
        "f1", "false_positive_rate", "fp", "fn",
    })
    corrected_path = exp / "logistic_ngram_comparison_grid_selected.csv"
    corrected = corrected_path.is_file()
    if corrected:
        ngram = _csv(corrected_path, {
            "representation", "C", "vocabulary_size", "bigram_features", "nonzero_coefficients",
            "f1", "false_positive_rate", "fp", "fn",
        })
        grid = _csv(exp / "logistic_bigram_c_grid.csv", {
            "candidate_order", "C", "f1", "false_positive_rate", "vocabulary_size",
            "bigram_features", "nonzero_coefficients",
        })
        grid_meta = _json(exp / "logistic_ngram_grid_selection_metadata.json")
        if grid_meta.get("selected_using") != "validation_only" or grid_meta.get("frozen_default_unchanged") is not True:
            raise ValueError("Ngram grid metadata has not certified Validation-only selection")
        ngram_features = _csv(exp / "logistic_bigram_selected_features.csv", {
            "feature", "coefficient", "is_bigram", "is_nonzero",
        }, preserve_feature_names=True)
        if ngram_features["feature"].astype(str).str.strip().eq("").any():
            raise ValueError("Blank bigram feature name")
        ngram_features["coefficient"] = pd.to_numeric(
            ngram_features["coefficient"], errors="coerce"
        )
        if not np.isfinite(ngram_features["coefficient"].to_numpy(dtype=float)).all():
            raise ValueError("Non-finite bigram coefficient")
        if ngram_features["feature"].duplicated().any():
            raise ValueError("Duplicate bigram feature names")
    else:
        ngram = legacy_ngram
        grid = None
        grid_meta = None
        ngram_features = None
    expected_representations = {"word_unigrams", "word_unigrams_and_bigrams"}
    if len(ngram) != 2 or set(ngram["representation"]) != expected_representations:
        raise ValueError("Ngram comparison must contain both representations exactly once")
    unigram = ngram.set_index("representation").loc["word_unigrams"]
    if not _close(unigram["f1"], frozen_log["f1"]):
        raise ValueError("Unigram reference differs from frozen Logistic Validation F1")
    if not _close(unigram["C"], chosen_c):
        raise ValueError("Unigram reference does not use its selected C")
    _check_fraction(ngram, ["f1", "false_positive_rate"], "ngram")
    if ngram_features is not None:
        bigram_row = ngram.set_index("representation").loc["word_unigrams_and_bigrams"]
        if len(ngram_features) != int(bigram_row["vocabulary_size"]):
            raise ValueError("Bigram selected vocabulary differs from saved named coefficients")
        if int(ngram_features["is_bigram"].sum()) != int(bigram_row["bigram_features"]):
            raise ValueError("Bigram feature count mismatch")
        if int(ngram_features["is_nonzero"].sum()) != int(bigram_row["nonzero_coefficients"]):
            raise ValueError("Bigram active coefficient count mismatch")

    reliability = _csv(evaluation / "logistic_reliability_10bins.csv", {
        "bin_index", "bin_start", "bin_end", "count", "mean_predicted_probability", "fraction_positive"
    }).sort_values("bin_index").reset_index(drop=True)
    eval_meta = _json(evaluation / "test_evaluation_metadata.json")
    if len(reliability) != 10 or reliability["bin_index"].tolist() != list(range(10)):
        raise ValueError("Reliability chart requires exactly ten ordered bins")
    if not np.allclose(reliability["bin_start"], np.arange(10) / 10):
        raise ValueError("Reliability bin starts are not fixed deciles")
    if not np.allclose(reliability["bin_end"], np.arange(1, 11) / 10):
        raise ValueError("Reliability bin ends are not fixed deciles")
    test_n = int(compare["test"].iloc[0]["n"])
    if int(reliability["count"].sum()) != test_n or (reliability["count"] < 0).any():
        raise ValueError("Reliability bin counts do not cover the frozen Test set")
    _check_fraction(reliability, ["mean_predicted_probability", "fraction_positive"], "reliability")
    brier = float(eval_meta["logistic_brier_score"])
    if not math.isfinite(brier) or not 0 <= brier <= 1:
        raise ValueError("Invalid Brier score")
    if eval_meta.get("frozen_default_model") != chosen:
        raise ValueError("Test evaluation metadata frozen default mismatch")

    length = _csv(eda / "length_bins.csv", {
        "length_bin", "train_count", "validation_count", "train_proportion", "validation_proportion"
    })
    _check_fraction(length, ["train_proportion", "validation_proportion"], "length")
    if not _close(length["train_proportion"].sum(), 1.0) or not _close(
        length["validation_proportion"].sum(), 1.0
    ):
        raise ValueError("Length proportions must sum to one within each split")
    tv = 0.5 * float((length["train_proportion"] - length["validation_proportion"]).abs().sum())

    classes = _csv(eda / "class_distribution.csv", {"split", "label", "count", "proportion"})
    if not {"train", "validation"}.issubset(set(classes["split"])):
        raise ValueError("Class distribution must include Train and Validation")
    _check_fraction(classes, ["proportion"], "classes")
    categories = _csv(eda / "category_comparison_proportions.csv", {"split"})
    category_counts = _csv(eda / "category_comparison_counts.csv", {"split"})
    if set(categories["split"]) != {"train", "validation"} or set(category_counts["split"]) != {"train", "validation"}:
        raise ValueError("Category comparison must contain Train and Validation")
    if set(categories.columns) != set(category_counts.columns):
        raise ValueError("Category count/proportion tables have different columns")
    category_columns = [name for name in categories if name != "split"]
    if len(category_columns) == 0:
        raise ValueError("Category table has no categories")
    for split in ("train", "validation"):
        c_row = categories.set_index("split").loc[split, category_columns].astype(float)
        n_row = category_counts.set_index("split").loc[split, category_columns].astype(int)
        if not _close(c_row.sum(), 1.0) or n_row.sum() <= 0:
            raise ValueError(f"Category shares/counts are invalid for {split}")
        if not np.allclose(c_row.to_numpy(), n_row / n_row.sum(), atol=1e-8):
            raise ValueError(f"Category count/proportion mismatch for {split}")

    top_errors = _csv(evaluation / "default_top_test_errors.csv", {
        "error_rank", "row_id", "text", "actual_label", "predicted_label", "score_type",
        "score", "category", "source", "length_chars", "length_band", "distance_from_boundary",
    }).sort_values("error_rank")
    if len(top_errors) > 10 or top_errors["row_id"].duplicated().any():
        raise ValueError("Top error export must contain <=10 unique records")
    if (top_errors["actual_label"] == top_errors["predicted_label"]).any():
        raise ValueError("Top error file contains a correct prediction")
    default_counts = compare["test"].loc[compare["test"]["model"] == chosen].iloc[0]
    if len(top_errors) != min(10, int(default_counts["fp"] + default_counts["fn"])):
        raise ValueError("Top error list length does not match Test confusion counts")
    if chosen == "linear_svm" and set(top_errors["score_type"]) != {"signed_margin"}:
        raise ValueError("SVM top mistakes must have signed margins")

    groups = _csv(evaluation / "default_error_groups.csv", {
        "group_by", "group_value", "n", "benign_0", "attack_1", "errors", "error_rate",
        "fp", "fn", "false_positive_rate", "missed_positive_rate", "small_group_n_under_20",
    })
    if set(groups["group_by"]) != {"category", "source", "length_band"}:
        raise ValueError("Expected errors grouped by category, source and length_band")
    for row in groups.itertuples(index=False):
        if int(row.n) != int(row.benign_0) + int(row.attack_1):
            raise ValueError("Error group size does not equal class support")
        if int(row.errors) != int(row.fp) + int(row.fn):
            raise ValueError("Error group error count mismatch")
        if not _close(row.error_rate, int(row.errors) / int(row.n)):
            raise ValueError("Error group error rate mismatch")
    for dimension in ("category", "source", "length_band"):
        subset = groups.loc[groups["group_by"] == dimension]
        if int(subset["n"].sum()) != test_n:
            raise ValueError(f"Test group {dimension} does not cover all rows")
        if int(subset["errors"].sum()) != int(default_counts["fp"] + default_counts["fn"]):
            raise ValueError(f"Test group {dimension} error totals disagree with benchmark")

    return {
        "manifest": manifest,
        "default_model": chosen,
        "threshold": numeric,
        "threshold_metadata": threshold_meta,
        "flag_none": none.iloc[0],
        "sparsity": sparsity,
        "coefficients": coefficients,
        "logistic_selected_c": chosen_c,
        "ngram": ngram,
        "ngram_grid": grid,
        "ngram_grid_metadata": grid_meta,
        "ngram_features": ngram_features,
        "ngram_grid_corrected": corrected,
        "reliability": reliability,
        "brier": brier,
        "length": length,
        "tv": tv,
        "classes": classes,
        "categories": categories,
        "category_counts": category_counts,
        "errors": top_errors,
        "groups": groups,
        "test_n": test_n,
        "test_metrics": compare["test"],
    }
