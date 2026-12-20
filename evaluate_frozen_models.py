r"""PromptShield: one-shot, frozen Test evaluation for all five selected methods.

Run once, after selection_manifest.json is frozen and all validation-only
experiments are complete. Never tune a model or threshold based on these outputs.

Run in project root:
    .\.venv\Scripts\python.exe evaluate_frozen_models.py

If metrics.csv already exists, the script stops rather than rewriting the
benchmark. No estimator or text representation is ever fitted here.
"""

from __future__ import annotations

from pathlib import Path

from portable_paths import trusted_model_file
from time import perf_counter
import hashlib
import json
import os
import platform

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from datasets import load_from_disk
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
)

from compare_models_core import PR_CONTEXT

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "cleaned_dataset"
MANIFEST_PATH = ROOT / "selection_manifest.json"
VALIDATION_PATH = ROOT / "validation_results.csv"
OUTPUT_DIR = ROOT / "outputs" / "evaluation"
METRICS_PATH = ROOT / "metrics.csv"
PREDICTIONS_PATH = ROOT / "predictions.csv"

# Fixed before Test: same model order and rules as the selection script.
EXPECTED_MODELS = [
    "majority_baseline",
    "multinomial_naive_bayes",
    "l1_logistic_regression",
    "linear_svm",
    "random_forest",
]
PROBABILITY_THRESHOLD = 0.50
MARGIN_THRESHOLD = 0.0
TIMING_REPEATS = 10
# Fixed length bins from earlier Train-only EDA: [0,44), [44,56), [56,95), [95,+inf)
LENGTH_EDGES = [0, 44, 56, 95, np.inf]
LENGTH_LABELS = ["0-43", "44-55", "56-94", "95+"]


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_frozen_manifest(manifest, validation):
    if manifest.get("chosen_using") != "validation_only":
        raise ValueError("Selection must be based on Validation only")
    if manifest.get("test_was_not_used_for_selection") is not True:
        raise ValueError("Manifest does not certify a Validation-only selection")
    if manifest.get("fixed_model_order") != EXPECTED_MODELS:
        raise ValueError("Frozen model order does not match the declared order")
    if len(manifest.get("models", [])) != 5:
        raise ValueError("Manifest must contain exactly five frozen methods")
    if set(validation["model"]) != set(EXPECTED_MODELS):
        raise ValueError("validation_results.csv does not list all five models")

    rank = validation.sort_values(
        ["f1", "false_positive_rate", "fixed_tie_order"],
        ascending=[False, True, True], kind="mergesort",
    )
    expected_winner = rank.iloc[0]["model"]
    if manifest.get("default_model") != expected_winner:
        raise ValueError("Default model no longer matches frozen Validation ranking")

    entries = {row["model"]: row for row in manifest["models"]}
    if set(entries) != set(EXPECTED_MODELS):
        raise ValueError("Unexpected frozen model entry")

    # Verify every file hash BEFORE opening the Test split.
    for model_name in EXPECTED_MODELS:
        entry = entries[model_name]
        if model_name == "majority_baseline":
            if entry.get("pipeline_path") is not None:
                raise ValueError("Majority baseline should not have a pipeline")
            continue
        path = trusted_model_file(ROOT, entry["pipeline_path"])
        if not path.is_file():
            raise FileNotFoundError(path)
        if sha256_file(path) != entry["pipeline_sha256"]:
            raise ValueError(f"Frozen pipeline changed: {model_name}")
    return entries


def div(num: int, den: int):
    return num / den if den else None


def metrics_from_predictions(y_true, y_pred):
    tn, fp, fn, tp = (
        int(v) for v in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    )
    return {
        "n": len(y_true),
        "support_benign_0": int(np.sum(y_true == 0)),
        "support_attack_1": int(np.sum(y_true == 1)),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": div(tp + tn, len(y_true)),
        "precision": div(tp, tp + fp),
        "recall": div(tp, tp + fn),
        "f1": div(2 * tp, 2 * tp + fp + fn),
        "false_positive_rate": div(fp, fp + tn),
    }


def score_batch(model_name, pipeline, texts, majority_class):
    """Score the full text batch, including the pipeline's text transformation."""
    if model_name == "majority_baseline":
        return None, np.full(len(texts), majority_class, dtype=np.int8)
    if list(pipeline.classes_) != [0, 1]:
        raise ValueError(f"{model_name}: class orientation is not [0,1]")
    if model_name == "linear_svm":
        margins = np.asarray(pipeline.decision_function(texts), dtype=float)
        return margins, (margins >= MARGIN_THRESHOLD).astype(np.int8)
    probabilities = np.asarray(pipeline.predict_proba(texts)[:, 1], dtype=float)
    if np.any(~np.isfinite(probabilities)) or np.any(
        (probabilities < 0) | (probabilities > 1)
    ):
        raise ValueError(f"{model_name}: invalid probabilities")
    return probabilities, (probabilities >= PROBABILITY_THRESHOLD).astype(np.int8)


def median_inference_ms(model_name, pipeline, texts, majority_class, expected):
    """One warmup then same 10 full-batch repeats, excluding model load/plotting."""
    _, warmup_pred = score_batch(model_name, pipeline, texts, majority_class)
    if not np.array_equal(warmup_pred, expected):
        raise AssertionError(f"{model_name}: inconsistent warmup prediction")
    samples = []
    for _ in range(TIMING_REPEATS):
        start = perf_counter()
        _, repeat_pred = score_batch(model_name, pipeline, texts, majority_class)
        elapsed_ms = (perf_counter() - start) * 1000.0
        if not np.array_equal(repeat_pred, expected):
            raise AssertionError(f"{model_name}: nondeterministic test prediction")
        samples.append(elapsed_ms)
    return float(np.median(samples))


def make_pr_curve(model_name, labels, scores, pipeline_sha256):
    precision, recall, thresholds = precision_recall_curve(
        labels, scores, pos_label=1
    )
    # The final PR point has no corresponding threshold.
    rows = [
        {"model": model_name, "precision": float(p), "recall": float(r),
         "threshold": float(thresholds[i]) if i < len(thresholds) else None,
         **PR_CONTEXT, "pipeline_sha256": pipeline_sha256}
        for i, (p, r) in enumerate(zip(precision, recall))
    ]
    return rows, precision, recall


def create_reliability_data(test_labels, logistic_scores):
    """Ten equal-width bins: [0,.1), ..., [.9,1] (1 belongs to last)."""
    if np.any((logistic_scores < 0) | (logistic_scores > 1)):
        raise ValueError("Logistic estimates must lie in [0,1]")
    indices = np.minimum((logistic_scores * 10).astype(int), 9)
    rows = []
    for i in range(10):
        mask = indices == i
        count = int(mask.sum())
        rows.append({
            "bin_index": i,
            "bin_start": i / 10,
            "bin_end": (i + 1) / 10,
            "right_inclusive": bool(i == 9),
            "count": count,
            "mean_predicted_probability": float(logistic_scores[mask].mean()) if count else None,
            "fraction_positive": float(test_labels[mask].mean()) if count else None,
        })
    return pd.DataFrame(rows)


def make_group_error_summary(predictions: pd.DataFrame, column: str):
    rows = []
    for group_name, part in predictions.groupby(column, sort=True, dropna=False):
        y = part["actual_label"].to_numpy()
        pred = part["predicted_label"].to_numpy()
        neg, pos = int((y == 0).sum()), int((y == 1).sum())
        fp = int(((y == 0) & (pred == 1)).sum())
        fn = int(((y == 1) & (pred == 0)).sum())
        rows.append({
            "group_by": column,
            "group_value": str(group_name),
            "n": len(part), "benign_0": neg, "attack_1": pos,
            "errors": fp + fn,
            "error_rate": (fp + fn) / len(part),
            "fp": fp, "fn": fn,
            "false_positive_rate": div(fp, neg),
            "missed_positive_rate": div(fn, pos),
            "small_group_n_under_20": len(part) < 20,
        })
    return rows


def main():
    # Fail closed before even loading test if a benchmark already exists.
    if METRICS_PATH.exists() or PREDICTIONS_PATH.exists():
        raise FileExistsError(
            "Final Test benchmark already exists (metrics.csv/predictions.csv). "
            "Do not overwrite or use Test results for another tuning round."
        )
    if not MANIFEST_PATH.is_file() or not VALIDATION_PATH.is_file():
        raise FileNotFoundError("Run select_default_model.py before Test evaluation")

    manifest = read_json(MANIFEST_PATH)
    validation = pd.read_csv(VALIDATION_PATH)
    entries = validate_frozen_manifest(manifest, validation)

    # Every artifact is validated; only NOW open Test data.
    dataset = load_from_disk(str(DATA_DIR))
    test = dataset["test"]
    texts = list(test["text"])
    labels = np.asarray(test["label"], dtype=int)
    row_ids = list(test["row_id"])
    if len(test) == 0 or set(labels) != {0, 1} or len(set(row_ids)) != len(test):
        raise ValueError("Test must contain both labels and unique stable row_id values")
    if any(not str(row_id).startswith("test:") for row_id in row_ids):
        raise ValueError("Unexpected test row_id format")

    # Original metadata is for analysis only, NEVER provided as model features.
    categories = [str(v) if v is not None and str(v).strip() else "(missing)"
                  for v in test["category"]]
    sources = [str(v) if v is not None and str(v).strip() else "(missing)"
               for v in test["source"]]
    lengths = np.asarray([len(t) for t in texts], dtype=int)
    length_bands = pd.cut(
        lengths, bins=LENGTH_EDGES, labels=LENGTH_LABELS, right=False,
        include_lowest=True,
    ).astype(str)

    metrics_rows = []
    prediction_frames = []
    pr_rows = []
    curves = {}
    default_error_table = None
    logistic_scores = None

    for model_name in EXPECTED_MODELS:
        entry = entries[model_name]
        if model_name == "majority_baseline":
            majority_class = int(read_json(
                ROOT / "outputs" / "models" / "baseline_validation.json"
            )["majority_class"])
            pipeline = None
            score_type = "unavailable_hard_label"
            threshold = None
        else:
            majority_class = None
            pipeline = joblib.load(trusted_model_file(ROOT, entry["pipeline_path"]))
            score_type = "signed_margin" if model_name == "linear_svm" else "uncalibrated_model_probability"
            threshold = MARGIN_THRESHOLD if model_name == "linear_svm" else PROBABILITY_THRESHOLD

        scores, pred = score_batch(model_name, pipeline, texts, majority_class)
        if len(pred) != len(labels):
            raise AssertionError("Missing predictions")
        measurements = metrics_from_predictions(labels, pred)
        duration_ms = median_inference_ms(
            model_name, pipeline, texts, majority_class, pred
        )
        ap = None
        if scores is not None:
            if len(scores) != len(labels) or not np.all(np.isfinite(scores)):
                raise AssertionError(f"{model_name}: invalid score vector")
            ap = float(average_precision_score(labels, scores))
            model_pr_rows, precisions, recalls = make_pr_curve(
                model_name, labels, scores, entry["pipeline_sha256"]
            )
            pr_rows.extend(model_pr_rows)
            curves[model_name] = (precisions, recalls, ap)

        metadata = validation.loc[validation["model"] == model_name].iloc[0]
        metrics_rows.append({
            "model": model_name,
            "configuration": entry["configuration"],
            "split": "test",
            "is_frozen_default": model_name == manifest["default_model"],
            "validation_f1": float(metadata["f1"]),
            "validation_false_positive_rate": float(metadata["false_positive_rate"]),
            **measurements,
            "average_precision": ap,
            "score_type": score_type,
            "decision_threshold": threshold,
            "prediction_time_batch_median_ms": duration_ms,
            "prediction_time_per_message_median_ms": duration_ms / len(labels),
            "timing_repeats": TIMING_REPEATS,
            "timing_batch_size": len(labels),
            "timing_note": (
                "hard_label_numpy_shortcut" if model_name == "majority_baseline"
                else "full_pipeline_vectorize_and_score"
            ),
        })

        frame = pd.DataFrame({
            "row_id": row_ids,
            "model": model_name,
            "split": "test",
            "actual_label": labels,
            "predicted_label": pred,
            "score_type": score_type,
            "score": scores if scores is not None else np.full(len(labels), np.nan),
            "decision_threshold": float(threshold) if threshold is not None else np.nan,
        })
        prediction_frames.append(frame)

        if model_name == "l1_logistic_regression":
            logistic_scores = scores.copy()
        if model_name == manifest["default_model"]:
            default_error_table = pd.DataFrame({
                "row_id": row_ids,
                "text": texts,
                "actual_label": labels,
                "predicted_label": pred,
                "score_type": score_type,
                "score": scores if scores is not None else np.full(len(labels), np.nan),
                "category": categories,
                "source": sources,
                "length_chars": lengths,
                "length_band": length_bands,
            })
            if scores is not None:
                default_error_table["distance_from_boundary"] = np.abs(
                    scores - threshold
                )
            else:
                default_error_table["distance_from_boundary"] = np.nan

        print(
            f"Test {model_name}: F1={measurements['f1']:.6f}, "
            f"FPR={measurements['false_positive_rate']:.6f}, "
            f"AP={ap if ap is not None else 'N/A'}"
        )

    if logistic_scores is None or default_error_table is None:
        raise AssertionError("Missing required logistic/default analysis")

    # The Test split is read for reporting only; all decisions remain frozen.
    metrics_df = pd.DataFrame(metrics_rows)
    predictions_df = pd.concat(prediction_frames, ignore_index=True)
    reliability = create_reliability_data(labels, logistic_scores)
    brier = float(brier_score_loss(labels, logistic_scores))

    errors = default_error_table[
        default_error_table["actual_label"] != default_error_table["predicted_label"]
    ].copy()
    if manifest["default_model"] != "majority_baseline":
        errors = errors.sort_values(
            ["distance_from_boundary", "row_id"], ascending=[False, True],
            kind="mergesort",
        )
    else:
        errors = errors.sort_values("row_id", kind="mergesort")
    top_errors = errors.head(10).copy()
    top_errors.insert(0, "error_rank", range(1, len(top_errors) + 1))

    group_summaries = []
    for column in ("category", "source", "length_band"):
        group_summaries.extend(make_group_error_summary(default_error_table, column))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # CSV files needed by Streamlit and report.
    metrics_df.to_csv(METRICS_PATH, index=False)
    predictions_df.to_csv(PREDICTIONS_PATH, index=False)
    pd.DataFrame(pr_rows).to_csv(OUTPUT_DIR / "precision_recall_curves.csv", index=False)
    reliability.to_csv(OUTPUT_DIR / "logistic_reliability_10bins.csv", index=False)
    top_errors.to_csv(OUTPUT_DIR / "default_top_test_errors.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(group_summaries).to_csv(OUTPUT_DIR / "default_error_groups.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.5, 6))
    for name in EXPECTED_MODELS[1:]:
        prec, rec, ap = curves[name]
        ax.step(rec, prec, where="post", label=f"{name} (AP={ap:.3f})")
    ax.set(xlabel="Recall (attack=1)", ylabel="Precision (attack=1)",
           title="Final Test — Precision-Recall Curves", xlim=(0, 1), ylim=(0, 1.02))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "test_precision_recall_curves.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect reliability")
    nonempty = reliability[reliability["count"] > 0]
    ax.plot(nonempty["mean_predicted_probability"], nonempty["fraction_positive"],
            "o-", label="Frozen raw logistic")
    for _, r in nonempty.iterrows():
        ax.annotate(f"n={int(r['count'])}",
                    (r["mean_predicted_probability"], r["fraction_positive"]),
                    xytext=(5, 6), textcoords="offset points", fontsize=8)
    ax.set(xlabel="Mean predicted class-1 estimate",
           ylabel="Observed fraction of class-1 labels",
           title=f"Test logistic reliability — Brier={brier:.4f}",
           xlim=(0, 1), ylim=(0, 1))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "logistic_test_reliability.png", dpi=170)
    plt.close(fig)

    test_fingerprint = hashlib.sha256()
    for row_id, label, text in zip(row_ids, labels, texts):
        test_fingerprint.update(json.dumps(
            [row_id, int(label), text], ensure_ascii=False
        ).encode("utf-8"))
        test_fingerprint.update(b"\n")

    metadata = {
        "status": "frozen_test_evaluation_no_tuning",
        "frozen_default_model": manifest["default_model"],
        "selection_manifest_sha256": sha256_file(MANIFEST_PATH),
        "test_rows": len(labels),
        "test_data_content_sha256": test_fingerprint.hexdigest(),
        "positive_class": 1,
        "baseline_average_precision": "not_available_no_scores",
        "curve_average_precision_method": "sklearn.average_precision_score_not_trapezoidal_auc",
        "logistic_brier_score": brier,
        "logistic_reliability_bins": 10,
        "reliability_bin_convention": "[0,.1),...,[.9,1]",
        "fixed_length_edges_chars": [0, 44, 56, 95, "infinity"],
        "length_boundary_convention": "left_inclusive_right_exclusive",
        "inference_timing": {
            "repetitions": TIMING_REPEATS,
            "summary": "median_full_batch_elapsed_milliseconds",
            "includes": "text_vectorization_and_model_score",
            "excludes": "artifact_load_plot_and_dashboard",
            "majority_note": "hard_label_numpy_shortcut_no_text_vectorization",
            "platform": platform.platform(),
            "processor": platform.processor() or "unspecified",
            "logical_cpus": os.cpu_count(),
        },
        "sklearn_version": sklearn.__version__,
        "app_default_unchanged_by_test": True,
    }
    with (OUTPUT_DIR / "test_evaluation_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print("\n=== FROZEN TEST BENCHMARK ===")
    print(metrics_df[[
        "model", "validation_f1", "f1", "false_positive_rate",
        "average_precision", "tn", "fp", "fn", "tp",
        "prediction_time_batch_median_ms",
    ]].to_string(index=False))
    print("\n=== LOGISTIC TEST CALIBRATION ===")
    print(f"Brier score: {brier:.6f}")
    print("Nonempty reliability bins:", len(nonempty), "of 10")
    print("\n=== DEFAULT TEST ERRORS ===")
    print("Frozen default:", manifest["default_model"])
    print("Total errors:", len(errors))
    print("Top error row IDs:", ", ".join(top_errors["row_id"].tolist()))
    print("\nSaved metrics.csv, predictions.csv and outputs/evaluation/ artifacts.")
    print("No models were trained. No model or decision rule was changed.")
    print("The benchmark is protected against accidental overwrite.")


if __name__ == "__main__":
    main()
