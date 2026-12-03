"""PromptShield — exploratory threshold sweep on Validation only.

Uses the already-fitted and frozen L1 Logistic Regression pipeline.
Does not fit models, inspect Test, or change the frozen dashboard default.
"""

from pathlib import Path
import argparse

from portable_paths import trusted_model_file
import hashlib
import json
import math

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datasets import load_from_disk
from sklearn.metrics import confusion_matrix


ROOT = Path(__file__).resolve().parent
DATASET_PATH = ROOT / "data/cleaned_dataset"
MANIFEST_PATH = ROOT / "selection_manifest.json"
LOGISTIC_INFO_PATH = ROOT / "outputs/models/logistic_selection.json"
OUTPUT_DIR = ROOT / "outputs/experiments"

# Declared before looking at the sweep outcomes.
THRESHOLDS = [round(i * 0.05, 2) for i in range(21)]  # 0.00 ... 1.00
PRESET_THRESHOLD = 0.50


def read_json(path):
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def metrics_for_rule(y_true, y_pred):
    tn, fp, fn, tp = (
        int(x)
        for x in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    )
    return {
        "n": len(y_true),
        "alerts": int(np.count_nonzero(y_pred)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": safe_ratio(tp + tn, len(y_true)),
        # No alerts => precision is unavailable, not zero.
        "precision": safe_ratio(tp, tp + fp),
        "recall": safe_ratio(tp, tp + fn),
        "f1": safe_ratio(2 * tp, 2 * tp + fp + fn),
        "false_positive_rate": safe_ratio(fp, fp + tn),
    }


def main(output_dir: Path | None = None):
    # A supplied output directory allows a safe replay without overwriting the
    # frozen experiment evidence in outputs/experiments.
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    manifest = read_json(MANIFEST_PATH)
    logistic_info = read_json(LOGISTIC_INFO_PATH)

    if manifest.get("chosen_using") != "validation_only":
        raise ValueError("Expected a default selected only on Validation")

    saved_model = next(
        (item for item in manifest["models"]
         if item["model"] == "l1_logistic_regression"),
        None,
    )
    if saved_model is None:
        raise ValueError("Frozen logistic model is missing from selection manifest")

    model_path = trusted_model_file(ROOT, saved_model["pipeline_path"])
    if model_path.name != "logistic_pipeline.joblib":
        raise ValueError("Unexpected logistic pipeline file name")
    if sha256_file(model_path) != saved_model["pipeline_sha256"]:
        raise ValueError("Logistic pipeline has changed since model selection!")

    # Only Validation is accessed. Test remains untouched.
    dataset = load_from_disk(str(DATASET_PATH))
    x_val = list(dataset["validation"]["text"])
    y_val = np.asarray(dataset["validation"]["label"], dtype=int)
    if set(np.unique(y_val)) != {0, 1}:
        raise ValueError("Validation must contain both classes")

    pipeline = joblib.load(model_path)  # Local, self-created file only.
    classes = list(pipeline.classes_)
    if classes != [0, 1]:
        raise ValueError(f"Unexpected class order: {classes}")

    # These scores are not calibrated probabilities.
    scores = np.asarray(pipeline.predict_proba(x_val)[:, classes.index(1)])
    if len(scores) != len(y_val) or not np.all(np.isfinite(scores)):
        raise ValueError("Invalid validation scores")
    if np.any((scores < 0) | (scores > 1)):
        raise ValueError("Logistic probability estimates must be between 0 and 1")

    rows = []
    for threshold in THRESHOLDS:
        y_pred = (scores >= threshold).astype(int)  # Equality flags an alert.
        rows.append({
            "rule": "numeric_threshold",
            "threshold": threshold,
            "threshold_label": f"{threshold:.2f}",
            **metrics_for_rule(y_val, y_pred),
        })

    # Required distinct option: not equivalent to t=1 if any score is exactly 1.
    rows.append({
        "rule": "flag_none",
        "threshold": None,
        "threshold_label": "flag none",
        **metrics_for_rule(y_val, np.zeros_like(y_val)),
    })

    df = pd.DataFrame(rows)
    preset_row = df.loc[
        (df["rule"] == "numeric_threshold")
        & (df["threshold"] == PRESET_THRESHOLD)
    ].iloc[0]

    # Verify this exploratory script reproduces the frozen 0.50 logistic score.
    if not math.isclose(
        float(preset_row["f1"]), float(logistic_info["validation_f1"]),
        rel_tol=1e-10, abs_tol=1e-10,
    ) or not math.isclose(
        float(preset_row["false_positive_rate"]),
        float(logistic_info["validation_false_positive_rate"]),
        rel_tol=1e-10, abs_tol=1e-10,
    ):
        raise ValueError("The 0.50 threshold does not match frozen logistic results")

    numeric_df = df[df["rule"] == "numeric_threshold"].copy()
    if not np.all(np.diff(numeric_df["alerts"].to_numpy()) <= 0):
        raise ValueError("Alerts must not increase when the threshold rises")

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "logistic_threshold_sweep.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # Rates: the dashboard can reuse these values for a threshold selector.
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for column, label in [
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("false_positive_rate", "False Positive Rate"),
        ("f1", "F1"),
    ]:
        ax.plot(numeric_df["threshold"], numeric_df[column], marker=".", label=label)
    ax.axvline(PRESET_THRESHOLD, linestyle="--", label="Preset 0.50")
    ax.set(xlabel="Class-1 score threshold", ylabel="Metric", ylim=(-0.02, 1.02),
           title="Logistic Regression: validation threshold trade-off")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "logistic_threshold_rates.png", dpi=160)
    plt.close(fig)

    # Counts display the operational costs more directly than percentages.
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for column, label in [
        ("fp", "False alerts (FP)"),
        ("fn", "Missed attacks (FN)"),
        ("alerts", "Total alerts"),
    ]:
        ax.plot(numeric_df["threshold"], numeric_df[column], marker=".", label=label)
    ax.axvline(PRESET_THRESHOLD, linestyle="--", label="Preset 0.50")
    ax.set(xlabel="Class-1 score threshold", ylabel="Validation message count",
           title="Logistic Regression: validation alert counts")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "logistic_threshold_counts.png", dpi=160)
    plt.close(fig)

    info = {
        "experiment": "logistic_threshold_sweep",
        "split": "validation",
        "source_model": str(model_path),
        "source_model_sha256": saved_model["pipeline_sha256"],
        "selected_logistic_C": logistic_info["selected_C"],
        "model_score_type": "uncalibrated_model_probability",
        "numeric_thresholds": THRESHOLDS,
        "preset_threshold": PRESET_THRESHOLD,
        "numeric_rule": "predict 1 iff class_1_score >= threshold",
        "additional_rule": "flag none: always predict 0",
        "frozen_default_model": manifest["default_model"],
        "altered_default_or_selected_models": False,
        "alternate_fpr_budget_declared": False,
        "test_accessed": False,
    }
    with (output_dir / "logistic_threshold_sweep_metadata.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(info, stream, indent=2, ensure_ascii=False)

    print("\n=== LOGISTIC THRESHOLD SWEEP (VALIDATION) ===")
    columns = ["threshold_label", "alerts", "tp", "fp", "fn", "tn",
               "precision", "recall", "f1", "false_positive_rate"]
    print(df[columns].to_string(index=False, na_rep="N/A", float_format=lambda x: f"{x:.4f}"))
    print("\n=== PRESET 0.50 VERIFIED ===")
    print(f"F1: {preset_row['f1']:.6f}")
    print(f"FPR: {preset_row['false_positive_rate']:.6f}")
    print(f"Frozen dashboard default remains: {manifest['default_model']}")
    print(f"Saved: {csv_path}, two PNG charts, and experiment metadata")
    print("No Test data was accessed. No model or threshold was retuned.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validation-only Logistic sweep")
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Optional separate output folder (use this to preserve frozen CSV/plots)."
    )
    main(output_dir=parser.parse_args().output_dir)
