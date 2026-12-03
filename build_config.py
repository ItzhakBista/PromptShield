"""Build/check a reproducibility config from PromptShield's FROZEN artifacts.

Run at the project root:
  python build_config.py
  python build_config.py --check

This does not access Test rows, fit classifiers, or overwrite any evidence.
If config.json already exists, it is compared rather than rewritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_ORDER = (
    "majority_baseline", "multinomial_naive_bayes",
    "l1_logistic_regression", "linear_svm", "random_forest",
)
SPECS = {
    "majority_baseline": (None, "outputs/models/baseline_validation.json", None),
    "multinomial_naive_bayes": (
        "outputs/models/naive_bayes_validation.csv",
        "outputs/models/naive_bayes_selection.json",
        "artifacts/models/naive_bayes_pipeline.joblib",
    ),
    "l1_logistic_regression": (
        "outputs/models/logistic_validation.csv",
        "outputs/models/logistic_selection.json",
        "artifacts/models/logistic_pipeline.joblib",
    ),
    "linear_svm": (
        "outputs/models/linear_svm_validation.csv",
        "outputs/models/linear_svm_selection.json",
        "artifacts/models/linear_svm_pipeline.joblib",
    ),
    "random_forest": (
        "outputs/models/random_forest_validation.csv",
        "outputs/models/random_forest_selection.json",
        "artifacts/models/random_forest_pipeline.joblib",
    ),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(relative):
    path = ROOT / relative
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def file_digest(relative):
    path = ROOT / relative
    if not path.is_file():
        raise FileNotFoundError(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for piece in iter(lambda: stream.read(1 << 20), b""):
            digest.update(piece)
    return digest.hexdigest()


def json_safe(value):
    """Convert numpy/pandas values to strict JSON (never JSON NaN)."""
    if value is None:
        return None
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, float):
        return None if math.isnan(value) else value
    if isinstance(value, (str, int, bool)):
        return value
    raise TypeError(f"Cannot store value of type {type(value).__name__}: {value!r}")


def candidate_grid(model_name, csv_relative):
    frame = pd.read_csv(ROOT / csv_relative).sort_values("candidate_order")
    require(not frame.empty, f"No candidate results for {model_name}")
    require(frame["candidate_order"].is_unique, f"Duplicate candidates for {model_name}")
    candidates = []
    for row in frame.to_dict("records"):
        chosen_fields = {"candidate_order": int(row["candidate_order"])}
        if model_name == "multinomial_naive_bayes":
            chosen_fields["alpha"] = float(row["alpha"])
        elif model_name in ("l1_logistic_regression", "linear_svm"):
            chosen_fields["C"] = float(row["C"])
        else:
            chosen_fields.update({
                "max_depth": json_safe(row["max_depth"]),
                "min_samples_leaf": int(row["min_samples_leaf"]),
                "n_estimators": int(row["n_estimators"]),
            })
        chosen_fields["validation_f1"] = float(row["f1"])
        chosen_fields["validation_fpr"] = float(row["false_positive_rate"])
        candidates.append(chosen_fields)
    return candidates


def installed_version(package):
    try:
        return version(package)
    except PackageNotFoundError as exc:
        raise RuntimeError(f"Required package not installed: {package}") from exc


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-10)


def compatible_frozen_config(actual: dict, expected: dict) -> bool:
    """Accept 3.13.x patch-version differences, but no evidence/dependency drift.

    The original exact development Python version remains recorded in config.json.
    Version compatibility only affects --check; it never rewrites the config.
    """
    if actual == expected:
        return True
    try:
        recorded = actual["environment"]["python"]
        running = expected["environment"]["python"]
        rec_major_minor = tuple(map(int, recorded.split(".")[:2]))
        run_major_minor = tuple(map(int, running.split(".")[:2]))
    except (TypeError, ValueError, KeyError, AttributeError):
        return False
    if rec_major_minor != run_major_minor or rec_major_minor != (3, 13):
        return False
    normalized = json.loads(json.dumps(actual))
    normalized["environment"]["python"] = running
    return normalized == expected


def expected_config():
    manifest = read_json("selection_manifest.json")
    require(manifest["chosen_using"] == "validation_only", "Not a validation-only freeze")
    require(manifest["test_was_not_used_for_selection"] is True,
            "Test was used for selection according to manifest")
    require(manifest["fixed_model_order"] == list(MODEL_ORDER), "Model tie order mismatch")
    require(manifest["default_model"] == "linear_svm", "Unexpected frozen default")
    registry = {item["model"]: item for item in manifest["models"]}
    require(set(registry) == set(MODEL_ORDER), "Frozen registry incomplete")

    results = pd.read_csv(ROOT / "validation_results.csv")
    ranked = results.sort_values(
        ["f1", "false_positive_rate", "fixed_tie_order"],
        ascending=[False, True, True], kind="mergesort",
    )
    require(str(ranked.iloc[0]["model"]) == manifest["default_model"],
            "Frozen default does not match validation ranking")
    require(close(ranked.iloc[0]["f1"], manifest["default_validation_f1"]),
            "Frozen F1 differs from selection manifest")

    aud = pd.read_csv(ROOT / "data_audit.csv")
    require(set(aud["split"]) == {"train", "validation", "test"}, "Unexpected split audit")
    splits = {
        str(row["split"]): {
            "raw_count": int(row["before_total"]),
            "clean_count": int(row["after_total"]),
            "clean_benign": int(row["after_benign"]),
            "clean_attack": int(row["after_attack"]),
            "excluded": int(row["excluded"]),
        }
        for row in aud.to_dict("records")
    }
    require(sum(x["clean_count"] for x in splits.values()) == 6248,
            "Cleaned dataset total differs from audited project")

    chosen_models, candidates, feature_settings = {}, {}, None
    for name in MODEL_ORDER:
        csv_path, meta_path, pipeline_path = SPECS[name]
        meta = read_json(meta_path)
        frozen = registry[name]
        require(frozen["pipeline_path"] is None if pipeline_path is None else
                frozen["pipeline_path"].replace("\\", "/") == pipeline_path,
                f"{name}: path differs from frozen manifest")

        if name == "majority_baseline":
            require(int(meta["majority_class"]) == 1, "Baseline majority class differs")
            chosen_models[name] = {
                "selected_parameters": {"majority_class": int(meta["majority_class"])},
                "score_type": "none", "positive_class": 1, "threshold": None,
                "decision_rule": "predict_training_majority",
                "pipeline_path": None, "pipeline_sha256": None,
                "selection_metadata": meta_path,
                "validation_f1": float(meta["f1"]),
                "validation_fpr": float(meta["false_positive_rate"]),
            }
            candidates[name] = [{"majority_class": int(meta["majority_class"])}]
            require(frozen["pipeline_sha256"] is None, "Baseline must not have pipeline")
            continue

        digest = file_digest(pipeline_path)
        require(digest == frozen["pipeline_sha256"], f"{name}: frozen hash mismatch")
        # Only load the four project-owned, SHA-verified .joblib files.
        pipeline = joblib.load(ROOT / pipeline_path)
        require(list(pipeline.named_steps) == ["tfidf", "model"],
                f"{name}: expected TF-IDF -> classifier Pipeline")
        require(list(pipeline.classes_) == [0, 1], f"{name}: class ordering differs")

        vectorizer = pipeline.named_steps["tfidf"]
        tfidf = {
            key: json_safe(getattr(vectorizer, key))
            for key in (
                "lowercase", "analyzer", "token_pattern", "ngram_range",
                "max_features", "min_df", "norm", "use_idf", "smooth_idf"
            )
        }
        if feature_settings is None:
            feature_settings = tfidf
        else:
            require(tfidf == feature_settings, f"{name}: representation differs")
        require(tfidf["ngram_range"] == [1, 1], f"{name}: main experiment must use unigrams")
        require(tfidf == json_safe(meta["tfidf_settings"]),
                f"{name}: fitted TF-IDF does not match declared training config")

        model = pipeline.named_steps["model"]
        if name == "multinomial_naive_bayes":
            selected_parameters = {"alpha": float(meta["selected_alpha"])}
            require(close(model.alpha, selected_parameters["alpha"]), "NB alpha mismatch")
        elif name in ("l1_logistic_regression", "linear_svm"):
            selected_parameters = {"C": float(meta["selected_C"])}
            require(close(model.C, selected_parameters["C"]), f"{name} C mismatch")
        else:
            selected_parameters = {
                "n_estimators": int(meta["n_estimators"]),
                "max_depth": json_safe(meta["selected_max_depth"]),
                "min_samples_leaf": int(meta["selected_min_samples_leaf"]),
                "max_features": json_safe(meta["max_features"]),
                "bootstrap": bool(meta["bootstrap"]),
            }
            for field in selected_parameters:
                require(getattr(model, field) == selected_parameters[field],
                        f"RF {field} differs from selection metadata")
        require(int(meta["positive_class"]) == 1, f"{name}: positive class differs")
        expected_threshold = 0.0 if name == "linear_svm" else 0.5
        expected_score_type = (
            "signed_margin" if name == "linear_svm"
            else "uncalibrated_model_probability"
        )
        require(close(meta["threshold"], expected_threshold), f"{name}: threshold mismatch")
        require(meta["score_type"] == expected_score_type, f"{name}: score type mismatch")
        # Older Logistic Regression selection metadata does not include
        # `decision_rule`. Reconstruct the canonical rule from the already-
        # verified model type, positive class and threshold. If the field
        # is present, reject any conflicting declaration.
        expected_decision_rule = (
            "signed_margin >= 0" if name == "linear_svm"
            else "class_1_probability >= 0.50"
        )
        if "decision_rule" in meta:
            require(meta["decision_rule"] == expected_decision_rule,
                    f"{name}: inconsistent decision rule")

        candidates[name] = candidate_grid(name, csv_path)
        best = sorted(candidates[name], key=lambda x: (
            -x["validation_f1"], x["validation_fpr"], x["candidate_order"]
        ))[0]
        for parameter in ("alpha", "C", "max_depth", "min_samples_leaf", "n_estimators"):
            if parameter in selected_parameters and parameter in best:
                actual, expected = best[parameter], selected_parameters[parameter]
                require(actual == expected, f"{name}: winner's {parameter} disagrees with pipeline")
        require(close(best["validation_f1"], meta["validation_f1"]),
                f"{name}: validation selection metric mismatch")

        chosen_models[name] = {
            "selected_parameters": selected_parameters,
            "score_type": expected_score_type,
            "positive_class": 1,
            "threshold": expected_threshold,
            "decision_rule": expected_decision_rule,
            "pipeline_path": pipeline_path,
            "pipeline_sha256": digest,
            "selection_metadata": meta_path,
            "validation_f1": float(meta["validation_f1"]),
            "validation_fpr": float(meta["validation_false_positive_rate"]),
        }

    packages = ["numpy", "pandas", "scikit-learn", "scipy", "joblib", "datasets", "streamlit", "plotly", "matplotlib", "pytest"]
    requirements_path = "requirements.lock.txt"
    lock_hash = file_digest(requirements_path)

    config = {
        "schema_version": 1,
        "project": "PromptShield",
        "target": {"0": "benign", "1": "attack"},
        "data": {
            "dataset_id": "neuralchemy/Prompt-injection-dataset",
            "dataset_config": "core",
            "dataset_revision": "d7aaffe490e8704feba3c0444f5826a9ed1d3552",
            "model_input_columns": ["text"],
            "target_column": "label",
            "audit_only_columns": ["category", "source", "severity", "group_id", "augmented", "tags"],
            "cleaned_dataset_path": "data/cleaned_dataset",
            "split_priority": ["test", "validation", "train"],
            "splits": splits,
            "audit_path": "data_audit.csv",
            "split_manifest_path": "outputs/audit/split_manifest.csv",
        },
        "environment": {
            "python": platform.python_version(),
            "seed": 42,
            "dependency_versions": {name: installed_version(name) for name in packages},
            "requirements_lock_path": requirements_path,
            "requirements_lock_sha256": lock_hash,
        },
        "preprocessing": {
            "main_representation": "tfidf_word_unigrams",
            "tfidf_settings": feature_settings,
            "fitted_vocabulary_size": len(pipeline.named_steps["tfidf"].vocabulary_),
            "fit_split": "train_only",
        },
        "candidate_search": candidates,
        "selected_models": chosen_models,
        "selection": {
            "chosen_using": manifest["chosen_using"],
            "primary_metric": manifest["primary_metric"],
            "tie_breakers": manifest["tie_breakers"],
            "fixed_model_order": manifest["fixed_model_order"],
            "default_model": manifest["default_model"],
            "default_validation_f1": float(manifest["default_validation_f1"]),
            "default_configuration": manifest["default_configuration"],
            "test_was_not_used_for_selection": True,
            "frozen_manifest_path": "selection_manifest.json",
        },
        "evaluation": {
            "test_benchmark_status": "frozen_do_not_retune",
            "metrics_path": "metrics.csv",
            "predictions_path": "predictions.csv",
            "supplementary_ngram_analysis_status": "post_test_analysis_not_used_for_selection",
        },
        "input_evidence_sha256": {
            relative: file_digest(relative)
            for relative in (
                "selection_manifest.json", "validation_results.csv", "data_audit.csv",
                "requirements.lock.txt",
            )
        },
    }
    return json_safe(config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Only verify existing config.json")
    arguments = parser.parse_args()
    expected = expected_config()
    path = ROOT / "config.json"
    if path.exists():
        existing = read_json("config.json")
        if not compatible_frozen_config(existing, expected):
            raise SystemExit(
                "[FAIL] config.json differs from the frozen project artifacts or environment. "
                "The file was NOT overwritten. Inspect the difference before proceeding."
            )
        print("[PASS] config.json matches frozen artifacts and dependency lock")
    elif arguments.check:
        raise SystemExit("[FAIL] config.json is missing; run python build_config.py")
    else:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(expected, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        print("[PASS] Created config.json from the already-frozen project artifacts")
    print("Default:", expected["selection"]["default_model"])
    print("TF-IDF vocabulary:", expected["preprocessing"]["fitted_vocabulary_size"])
    print("Dataset revision:", expected["data"]["dataset_revision"])
    print("No Test predictions were accessed. No classifier was trained.")


if __name__ == "__main__":
    main()
