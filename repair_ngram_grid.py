r"""Complete the course-required independently-selected unigram/bigram C comparison.

This is a *supplementary* post-Test documentation correction to an earlier
fixed-C feature experiment. It uses only Train/Validation, never reads Test,
never changes the five frozen models or selected dashboard default, and never
re-evaluates the final Test benchmark. The experiment date/order should be
reported faithfully in ai_log.md and the final report.

Run from PromptShield project root:
    .\.venv\Scripts\python.exe repair_ngram_grid.py
"""
from __future__ import annotations

from pathlib import Path

from portable_paths import trusted_model_file
from time import perf_counter
import hashlib
import json
import math
import warnings

import joblib
import numpy as np
import pandas as pd
from datasets import load_from_disk
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "cleaned_dataset"
MANIFEST = ROOT / "selection_manifest.json"
LOGISTIC_META = ROOT / "outputs" / "models" / "logistic_selection.json"
LOGISTIC_RESULTS = ROOT / "outputs" / "models" / "logistic_validation.csv"
EXP = ROOT / "outputs" / "experiments"
ARTIFACTS = ROOT / "artifacts" / "experiments"
THRESHOLD = 0.50
TOL = 1e-10


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def metrics(y_true, scores):
    predictions = (scores >= THRESHOLD).astype(int)
    tn, fp, fn, tp = [int(v) for v in confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()]
    def div(a, b):
        return a / b if b else None
    return {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": div(tp + tn, len(y_true)),
        "precision": div(tp, tp + fp),
        "recall": div(tp, tp + fn),
        "f1": div(2 * tp, 2 * tp + fp + fn),
        "false_positive_rate": div(fp, fp + tn),
    }


def describe(name, pipeline, measures):
    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["model"]
    features = tfidf.get_feature_names_out()
    return {
        "representation": name,
        "C": float(clf.C),
        "vocabulary_size": len(features),
        "bigram_features": int(sum(" " in feature for feature in features)),
        "nonzero_coefficients": int(np.count_nonzero(np.abs(clf.coef_[0]) > TOL)),
        **measures,
    }


def main():
    manifest = read_json(MANIFEST)
    logistic_info = read_json(LOGISTIC_META)
    if manifest.get("chosen_using") != "validation_only":
        raise ValueError("Expected validation-only frozen model selection")
    if manifest.get("default_model") != "linear_svm":
        raise ValueError("Unexpected default: this repair must not alter its identity")
    entry = next(
        (row for row in manifest["models"] if row["model"] == "l1_logistic_regression"),
        None,
    )
    if entry is None:
        raise ValueError("Frozen Logistic model missing")
    source_path = trusted_model_file(ROOT, entry["pipeline_path"])
    if not source_path.is_file() or sha256(source_path) != entry["pipeline_sha256"]:
        raise ValueError("Frozen Logistic pipeline hash mismatch")
    fixed_manifest_hash = sha256(MANIFEST)

    previous_results = pd.read_csv(LOGISTIC_RESULTS)
    c_grid = previous_results.sort_values("candidate_order")["C"].astype(float).tolist()
    if len(c_grid) < 5 or len(set(c_grid)) != len(c_grid) or min(c_grid) <= 0:
        raise ValueError("Original Logistic C grid must have >=5 distinct positive values")
    frozen_c = float(logistic_info["selected_C"])
    unigram_row = previous_results.loc[np.isclose(previous_results["C"], frozen_c)]
    if len(unigram_row) != 1:
        raise ValueError("Selected unigram C absent from original grid")
    unigram_row = unigram_row.iloc[0]
    frozen = joblib.load(source_path)  # Trusted, self-created local artifact only.
    if tuple(frozen.named_steps["tfidf"].ngram_range) != (1, 1):
        raise ValueError("Expected frozen unigram TF-IDF")
    if not math.isclose(frozen.named_steps["model"].C, frozen_c, abs_tol=1e-12):
        raise ValueError("Frozen C differs from selection record")

    # Load only Train + Validation columns explicitly; never access Test rows.
    dataset = load_from_disk(str(DATA))
    train = dataset["train"]
    val = dataset["validation"]
    x_train, y_train = list(train["text"]), np.asarray(train["label"], dtype=int)
    x_val, y_val = list(val["text"]), np.asarray(val["label"], dtype=int)
    if set(np.unique(y_val)) != {0, 1}:
        raise ValueError("Validation must have both classes")

    unigram_scores = frozen.predict_proba(x_val)[:, list(frozen.classes_).index(1)]
    unigram_metrics = metrics(y_val, unigram_scores)
    if not math.isclose(unigram_metrics["f1"], unigram_row["f1"], abs_tol=1e-10):
        raise ValueError("Frozen unigram Validation score differs from saved result")

    grid_rows, trained = [], {}
    for i, c in enumerate(c_grid):
        pipeline = clone(frozen)
        # Crucial: same classifier settings, same C candidates, same Train/Val rows.
        pipeline.set_params(tfidf__ngram_range=(1, 2), model__C=c)
        start = perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            pipeline.fit(x_train, y_train)
        if any(issubclass(w.category, ConvergenceWarning) for w in caught):
            raise RuntimeError(f"Bigram C={c} did not converge. Resolve before reporting.")
        fit_seconds = perf_counter() - start
        probabilities = pipeline.predict_proba(x_val)[:, list(pipeline.classes_).index(1)]
        measures = metrics(y_val, probabilities)
        row = {
            "candidate_order": i,
            "representation": "word_unigrams_and_bigrams",
            "fit_seconds": fit_seconds,
            **describe("word_unigrams_and_bigrams", pipeline, measures),
        }
        grid_rows.append(row)
        trained[i] = pipeline
        print(f"Bigram C={c:g}: Validation F1={measures['f1']:.6f}, FPR={measures['false_positive_rate']:.6f}")

    best = min(grid_rows, key=lambda r: (
        -r["f1"], r["false_positive_rate"], r["candidate_order"]
    ))
    chosen = trained[best["candidate_order"]]
    unigrams = describe("word_unigrams", frozen, unigram_metrics)
    bigrams = {k: v for k, v in best.items() if k not in ("candidate_order", "fit_seconds")}
    comparison = pd.DataFrame([unigrams, bigrams])
    grid = pd.DataFrame(grid_rows)

    EXP.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    # Names are new: preserve the earlier fixed-C exploration and pipeline.
    grid_path = EXP / "logistic_bigram_c_grid.csv"
    comparison_path = EXP / "logistic_ngram_comparison_grid_selected.csv"
    selected_path = ARTIFACTS / "logistic_bigram_grid_selected.joblib"
    grid.to_csv(grid_path, index=False)
    comparison.to_csv(comparison_path, index=False)
    joblib.dump(chosen, selected_path)

    # Named coefficients let the dashboard show real example phrase features.
    words = chosen.named_steps["tfidf"].get_feature_names_out()
    weights = chosen.named_steps["model"].coef_[0]
    named_features = pd.DataFrame({
        "feature": words,
        "coefficient": weights.astype(float),
        "is_bigram": [" " in term for term in words],
        "is_nonzero": np.abs(weights) > TOL,
    })
    named_features.to_csv(EXP / "logistic_bigram_selected_features.csv", index=False)

    metadata = {
        "study": "word_unigrams_vs_unigrams_plus_bigrams_independently_selected_C",
        "selected_using": "validation_only",
        "experiment_is_supplementary_post_test_documentation_correction": True,
        "user_must_disclose_experiment_timing": True,
        "data_read": ["train", "validation"],
        "test_read": False,
        "same_c_grid": c_grid,
        "tie_rule": ["highest_unrounded_F1", "lowest_FPR", "lowest_candidate_order"],
        "unigram_selected_C": frozen_c,
        "bigram_selected_C": float(best["C"]),
        "preset_probability_threshold": THRESHOLD,
        "frozen_default_model": manifest["default_model"],
        "frozen_default_unchanged": True,
        "original_frozen_logistic_pipeline_sha256": entry["pipeline_sha256"],
        "experimental_bigram_pipeline_sha256": sha256(selected_path),
        "original_fixed_C_experiment_preserved": True,
        "selected_bigram_artifact": str(selected_path.relative_to(ROOT)),
    }
    with (EXP / "logistic_ngram_grid_selection_metadata.json").open("w", encoding="utf-8") as out:
        json.dump(metadata, out, ensure_ascii=False, indent=2)
    if sha256(source_path) != entry["pipeline_sha256"] or sha256(MANIFEST) != fixed_manifest_hash:
        raise ValueError("Frozen model or selection manifest changed unexpectedly")
    print("\n=== INDEPENDENT C SELECTION (VALIDATION) ===")
    print(comparison[["representation", "C", "vocabulary_size", "bigram_features",
                      "nonzero_coefficients", "f1", "false_positive_rate", "fp", "fn"]]
          .to_string(index=False))
    print("\nSaved:", grid_path, comparison_path, selected_path)
    print("Frozen default:", manifest["default_model"])
    print("Test read: False; original Test benchmark not modified.")
    print("Document that this was a supplementary correction conducted after the original Test evaluation.")


if __name__ == "__main__":
    main()
