"""PromptShield: L1 sparsity and word unigram-vs-bigram experiment.

Run from the project directory after the five models have been trained and
selection_manifest.json has been created. Uses Train/Validation only.

The frozen unigram Logistic Regression pipeline is reused without modification.
A new bigram-inclusive pipeline is cloned and fitted to Train only. Neither
this experiment nor its results alter the frozen default Linear SVM.
"""

from pathlib import Path

from portable_paths import trusted_model_file
from time import perf_counter
import hashlib
import json
import math
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datasets import load_from_disk
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import confusion_matrix


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "cleaned_dataset"
RESULTS_PATH = ROOT / "outputs" / "models" / "logistic_validation.csv"
COEFFICIENTS_PATH = ROOT / "outputs" / "models" / "logistic_coefficients.csv"
LOGISTIC_INFO_PATH = ROOT / "outputs" / "models" / "logistic_selection.json"
MANIFEST_PATH = ROOT / "selection_manifest.json"
OUTPUT_DIR = ROOT / "outputs" / "experiments"
EXPERIMENT_ARTIFACT_DIR = ROOT / "artifacts" / "experiments"
THRESHOLD = 0.50


def read_json(path):
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate(y_true, scores):
    if len(y_true) != len(scores) or not np.all(np.isfinite(scores)):
        raise ValueError("Invalid validation scores")
    if np.any((scores < 0.0) | (scores > 1.0)):
        raise ValueError("Class-1 probability estimates must lie in [0, 1]")

    y_pred = (scores >= THRESHOLD).astype(int)
    tn, fp, fn, tp = (
        int(x) for x in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    )

    def ratio(a, b):
        return a / b if b else None

    return {
        "n": len(y_true),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": ratio(tp + tn, len(y_true)),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "false_positive_rate": ratio(fp, fp + tn),
    }


def class_1_scores(pipeline, texts):
    classes = list(pipeline.classes_)
    if classes != [0, 1]:
        raise ValueError(f"Unexpected class order: {classes}")
    return np.asarray(pipeline.predict_proba(texts)[:, classes.index(1)])


def main():
    manifest = read_json(MANIFEST_PATH)
    logistic_info = read_json(LOGISTIC_INFO_PATH)
    if manifest.get("chosen_using") != "validation_only":
        raise ValueError("Expected a previously frozen Validation-only selection")

    entry = next(
        (item for item in manifest["models"]
         if item["model"] == "l1_logistic_regression"),
        None,
    )
    if entry is None:
        raise ValueError("Frozen logistic pipeline not found in selection manifest")
    source_path = trusted_model_file(ROOT, entry["pipeline_path"])
    if source_path.name != "logistic_pipeline.joblib":
        raise ValueError("Unexpected frozen logistic pipeline filename")
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    if sha256_file(source_path) != entry["pipeline_sha256"]:
        raise ValueError("Frozen logistic pipeline changed after selection")

    frozen_pipeline = joblib.load(source_path)  # Only load self-created trusted artifacts.
    if not np.isclose(
        frozen_pipeline.named_steps["model"].C,
        float(logistic_info["selected_C"]),
        rtol=0, atol=1e-12,
    ):
        raise ValueError("Frozen C does not match selection metadata")
    if frozen_pipeline.named_steps["tfidf"].ngram_range != (1, 1):
        raise ValueError("Frozen logistic model is not word-unigram TF-IDF")

    # ---- Experiment A: L1 coefficient sparsity, using SAVED results only. ----
    results = pd.read_csv(RESULTS_PATH).sort_values("C").reset_index(drop=True)
    coefficients = pd.read_csv(COEFFICIENTS_PATH)
    required = {"C", "f1", "false_positive_rate", "nonzero_coefficients", "vocabulary_size"}
    if not required.issubset(results.columns):
        raise ValueError(f"Missing logistic result columns: {required - set(results.columns)}")
    if not {"C", "feature", "coefficient"}.issubset(coefficients.columns):
        raise ValueError("Missing columns in logistic_coefficients.csv")

    # The original training code used |coefficient| > 1e-10 to define 'active'.
    for row in results.itertuples():
        current = coefficients.loc[np.isclose(coefficients["C"], row.C)]
        if len(current) != int(row.vocabulary_size):
            raise ValueError(f"Coefficient count mismatch for C={row.C}")
        active = int((current["coefficient"].abs() > 1e-10).sum())
        if active != int(row.nonzero_coefficients):
            raise ValueError(f"Nonzero coefficient mismatch for C={row.C}")

    sparsity = results[["C", "vocabulary_size", "nonzero_coefficients", "f1", "false_positive_rate"]].copy()
    sparsity["nonzero_percent"] = (
        sparsity["nonzero_coefficients"] / sparsity["vocabulary_size"] * 100
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sparsity.to_csv(OUTPUT_DIR / "logistic_l1_sparsity.csv", index=False)

    print("\n=== L1 SPARSITY (SAVED VALIDATION RESULTS) ===")
    print(sparsity.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(sparsity["C"], sparsity["nonzero_coefficients"], marker="o")
    ax.set_xscale("log")
    ax.set(xlabel="Regularization parameter C (log scale)",
           ylabel="Number of nonzero word coefficients",
           title="L1 Logistic Regression: sparsity vs C (Train-fitted models)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "logistic_l1_sparsity.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(sparsity["C"], sparsity["f1"], marker="o")
    ax.set_xscale("log")
    ax.set(xlabel="Regularization parameter C (log scale)", ylabel="Validation F1",
           title="L1 Logistic Regression: validation F1 vs C")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "logistic_l1_f1.png", dpi=160)
    plt.close(fig)

    # ---- Experiment B: frozen word unigrams vs word unigrams + bigrams. ----
    # Use only Train/Validation; do not inspect Test.
    dataset = load_from_disk(str(DATA_PATH))
    x_train = list(dataset["train"]["text"])
    y_train = np.asarray(dataset["train"]["label"], dtype=int)
    x_val = list(dataset["validation"]["text"])
    y_val = np.asarray(dataset["validation"]["label"], dtype=int)

    unigram_scores = class_1_scores(frozen_pipeline, x_val)
    unigram_metrics = evaluate(y_val, unigram_scores)
    if not math.isclose(unigram_metrics["f1"], logistic_info["validation_f1"], abs_tol=1e-10):
        raise ValueError("Frozen unigram F1 failed verification")
    if not math.isclose(
        unigram_metrics["false_positive_rate"],
        logistic_info["validation_false_positive_rate"], abs_tol=1e-10
    ):
        raise ValueError("Frozen unigram FPR failed verification")

    # Clone = a NEW, UNFITTED copy with the same classifier settings.
    # The only deliberate change is the word n-gram range (1,1) -> (1,2).
    bigram_pipeline = clone(frozen_pipeline)
    bigram_pipeline.set_params(tfidf__ngram_range=(1, 2))

    print("\nTraining unigram+bigram experiment on TRAIN only...")
    start = perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        bigram_pipeline.fit(x_train, y_train)
    fit_seconds = perf_counter() - start

    warnings_found = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
    if warnings_found:
        raise RuntimeError("Bigram Logistic Regression did not converge; resolve before reporting")

    bigram_scores = class_1_scores(bigram_pipeline, x_val)
    bigram_metrics = evaluate(y_val, bigram_scores)

    def describe(name, pipeline, metrics, seconds):
        tfidf = pipeline.named_steps["tfidf"]
        weights = pipeline.named_steps["model"].coef_[0]
        features = tfidf.get_feature_names_out()
        return {
            "representation": name,
            "ngram_range": str(tfidf.ngram_range),
            "C": float(pipeline.named_steps["model"].C),
            "vocabulary_size": len(features),
            "bigram_features": int(sum(" " in feature for feature in features)),
            "nonzero_coefficients": int((np.abs(weights) > 1e-10).sum()),
            "fit_seconds": seconds,
            **metrics,
        }

    selected_row = results.loc[
        np.isclose(results["C"], float(logistic_info["selected_C"]))
    ].iloc[0]
    comparison = pd.DataFrame([
        describe("word_unigrams", frozen_pipeline, unigram_metrics,
                 float(selected_row["fit_seconds"]) if "fit_seconds" in results else None),
        describe("word_unigrams_and_bigrams", bigram_pipeline, bigram_metrics, fit_seconds),
    ])
    comparison.to_csv(OUTPUT_DIR / "logistic_ngram_comparison.csv", index=False)

    # Persist experimental pipeline under a DIFFERENT name/path.
    EXPERIMENT_ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    experiment_path = EXPERIMENT_ARTIFACT_DIR / "logistic_bigram_pipeline.joblib"
    joblib.dump(bigram_pipeline, experiment_path)
    bigram_hash = sha256_file(experiment_path)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(comparison["representation"], comparison["f1"])
    ax.set(xlabel="Word representation", ylabel="Validation F1",
           title="Logistic Regression: unigrams vs unigrams+bigrams", ylim=(0, 1))
    ax.tick_params(axis="x", rotation=10)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "logistic_ngram_f1.png", dpi=160)
    plt.close(fig)

    metadata = {
        "experiment": "logistic_l1_sparsity_and_ngram_comparison",
        "split": "validation",
        "test_accessed": False,
        "selected_logistic_C": float(logistic_info["selected_C"]),
        "comparison_threshold": THRESHOLD,
        "comparison_rule": "class_1_score >= 0.50",
        "score_type": "uncalibrated_model_probability",
        "frozen_unigram_pipeline": str(source_path.relative_to(ROOT)),
        "frozen_unigram_sha256": entry["pipeline_sha256"],
        "experimental_bigram_pipeline": str(experiment_path.relative_to(ROOT)),
        "experimental_bigram_sha256": bigram_hash,
        "only_change_in_ngram_comparison": "tfidf__ngram_range: (1,1) -> (1,2)",
        "default_model_unchanged": manifest["default_model"],
        "retuned_frozen_default": False,
        "notes": "Sparsity uses saved candidate results. Bigram model fitted on Train only; validation for comparison. No Test access.",
    }
    with (OUTPUT_DIR / "logistic_feature_experiments_metadata.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(metadata, stream, indent=2, ensure_ascii=False)

    if sha256_file(source_path) != entry["pipeline_sha256"]:
        raise ValueError("Frozen model was unexpectedly modified")

    print("\n=== UNIGRAM VS BIGRAM (VALIDATION) ===")
    print(comparison[["representation", "C", "vocabulary_size", "bigram_features",
                      "nonzero_coefficients", "accuracy", "precision", "recall", "f1",
                      "false_positive_rate", "fp", "fn"]].to_string(
        index=False, float_format=lambda x: f"{x:.6f}"
    ))
    print("\n=== EXPERIMENT STATUS ===")
    print("Frozen default model:", manifest["default_model"])
    print("Frozen logistic unchanged: True")
    print("Test data accessed: False")
    print("Saved CSVs, charts, metadata and bigram experimental pipeline.")


if __name__ == "__main__":
    main()
