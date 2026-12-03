
from pathlib import Path
from time import perf_counter
from inspect import signature
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from datasets import load_from_disk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix
from sklearn.exceptions import ConvergenceWarning


# -------------------------------------------
# Step 1: Configuration
# -------------------------------------------

C_VALUES = [0.01, 0.1, 0.5, 1.0, 5.0]
THRESHOLD = 0.50
RANDOM_SEED = 42
ZERO_TOLERANCE = 1e-10

TFIDF_SETTINGS = {
    "lowercase": True,
    "analyzer": "word",
    "token_pattern": r"(?u)\b\w\w+\b",
    "ngram_range": (1, 1),
    "max_features": 10000,
    "min_df": 2,
    "norm": "l2",
    "use_idf": True,
    "smooth_idf": True
}


# -------------------------------------------
# Step 2: Load cleaned data
# -------------------------------------------

dataset = load_from_disk("data/cleaned_dataset")

X_train = list(dataset["train"]["text"])
y_train = list(dataset["train"]["label"])

X_validation = list(dataset["validation"]["text"])
y_validation = np.asarray(
    dataset["validation"]["label"]
)


# -------------------------------------------
# Step 3: Define evaluation metrics
# -------------------------------------------

def safe_divide(a, b):
    return None if b == 0 else a / b


def evaluate(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": safe_divide(
            tp + tn, len(y_true)
        ),
        "precision": safe_divide(
            tp, tp + fp
        ),
        "recall": safe_divide(
            tp, tp + fn
        ),
        "f1": safe_divide(
            2 * tp, 2 * tp + fp + fn
        ),
        "false_positive_rate": safe_divide(
            fp, fp + tn
        )
    }


# -------------------------------------------
# Step 4: Create an L1 classifier
# -------------------------------------------

def create_classifier(c_value):
    settings = {
        "C": c_value,
        "solver": "liblinear",
        "max_iter": 2000,
        "random_state": RANDOM_SEED
    }

    parameters = signature(
        LogisticRegression
    ).parameters

    # Support both older and newer sklearn APIs
    if (
        "penalty" in parameters
        and parameters["penalty"].default != "deprecated"
    ):
        settings["penalty"] = "l1"
    else:
        settings["l1_ratio"] = 1.0

    return LogisticRegression(**settings)


# -------------------------------------------
# Step 5: Train candidates
# -------------------------------------------

results = []
coefficient_records = []
trained_pipelines = {}

reference_vocabulary = None

for order, c_value in enumerate(C_VALUES):

    print(f"\nTraining Logistic Regression: C={c_value}")

    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(**TFIDF_SETTINGS)
        ),
        (
            "model",
            create_classifier(c_value)
        )
    ])

    start = perf_counter()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)

        pipeline.fit(X_train, y_train)

    fit_seconds = perf_counter() - start

    convergence_warning = any(
        issubclass(item.category, ConvergenceWarning)
        for item in caught
    )

    if convergence_warning:
        print("WARNING: Model did not converge.")

    # Predict probabilities on Validation
    probabilities = pipeline.predict_proba(X_validation)

    classes = list(
        pipeline.named_steps["model"].classes_
    )

    positive_index = classes.index(1)

    attack_scores = probabilities[:, positive_index]

    # Explicit class rule
    y_pred = (attack_scores >= THRESHOLD).astype(int)

    metrics = evaluate(y_validation, y_pred)

    # Inspect learned coefficients
    vectorizer = pipeline.named_steps["tfidf"]
    model = pipeline.named_steps["model"]

    feature_names = vectorizer.get_feature_names_out()
    weights = model.coef_[0]

    # Verify identical vocabulary across all C values
    if reference_vocabulary is None:
        reference_vocabulary = feature_names.copy()
    else:
        assert np.array_equal(
            reference_vocabulary, feature_names
        ), "Vocabulary changed between candidates!"

    nonzero_count = int(
        np.sum(np.abs(weights) > ZERO_TOLERANCE)
    )

    for feature, weight in zip(feature_names, weights):
        coefficient_records.append({
            "C": c_value,
            "feature": feature,
            "coefficient": float(weight),
            "is_nonzero": bool(
                abs(weight) > ZERO_TOLERANCE
            )
        })

    results.append({
        "candidate_order": order,
        "C": c_value,
        "split": "validation",
        "fit_seconds": fit_seconds,
        "vocabulary_size": len(feature_names),
        "nonzero_coefficients": nonzero_count,
        "intercept": float(model.intercept_[0]),
        "convergence_warning": convergence_warning,
        **metrics
    })

    trained_pipelines[order] = pipeline

    print(f"F1: {metrics['f1']:.4f}")
    print(
        f"FPR: {metrics['false_positive_rate']:.4f}"
    )
    print(f"Nonzero coefficients: {nonzero_count}")


# -------------------------------------------
# Step 6: Select the best candidate
# -------------------------------------------

best = min(
    results,
    key=lambda row: (
        -row["f1"],
        row["false_positive_rate"],
        row["candidate_order"]
    )
)

best_pipeline = trained_pipelines[
    best["candidate_order"]
]

print("\n=== LOGISTIC REGRESSION RESULTS ===")

results_df = pd.DataFrame(results)

print(
    results_df[
        [
            "C",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "false_positive_rate",
            "nonzero_coefficients",
            "convergence_warning"
        ]
    ].to_string(index=False)
)

print("\n=== SELECTED LOGISTIC MODEL ===")
print("Best C:", best["C"])
print("Validation F1:", f"{best['f1']:.4f}")
print(
    "False Positive Rate:",
    f"{best['false_positive_rate']:.4f}"
)
print("Nonzero coefficients:", best["nonzero_coefficients"])


# -------------------------------------------
# Step 7: Inspect important coefficients
# -------------------------------------------

coefficients_df = pd.DataFrame(coefficient_records)

selected_coefficients = coefficients_df[
    (coefficients_df["C"] == best["C"])
    & (coefficients_df["is_nonzero"])
]

print("\n=== TOP ATTACK-ASSOCIATED FEATURES ===")

print(
    selected_coefficients.nlargest(
        10, "coefficient"
    )[["feature", "coefficient"]].to_string(index=False)
)

print("\n=== TOP BENIGN-ASSOCIATED FEATURES ===")

print(
    selected_coefficients.nsmallest(
        10, "coefficient"
    )[["feature", "coefficient"]].to_string(index=False)
)


# -------------------------------------------
# Step 8: Save results and pipeline
# -------------------------------------------

results_dir = Path("outputs/models")
artifacts_dir = Path("artifacts/models")

results_dir.mkdir(parents=True, exist_ok=True)
artifacts_dir.mkdir(parents=True, exist_ok=True)

results_df.to_csv(
    results_dir / "logistic_validation.csv",
    index=False
)

coefficients_df.to_csv(
    results_dir / "logistic_coefficients.csv",
    index=False
)

model_path = artifacts_dir / "logistic_pipeline.joblib"

joblib.dump(best_pipeline, model_path)

# Save predictions for reproducibility
selected_scores = best_pipeline.predict_proba(
    X_validation
)[:, list(best_pipeline.classes_).index(1)]

predictions_df = pd.DataFrame({
    "validation_index": range(len(y_validation)),
    "actual_label": y_validation,
    "predicted_label": (
        selected_scores >= THRESHOLD
    ).astype(int),
    "class_1_score": selected_scores
})

predictions_df.to_csv(
    results_dir / "logistic_validation_predictions.csv",
    index=False
)

selection_info = {
    "model": "l1_logistic_regression",
    "candidate_C_values": C_VALUES,
    "selected_C": best["C"],
    "validation_f1": best["f1"],
    "validation_false_positive_rate":
        best["false_positive_rate"],
    "nonzero_coefficients":
        best["nonzero_coefficients"],
    "zero_tolerance": ZERO_TOLERANCE,
    "positive_class": 1,
    "threshold": THRESHOLD,
    "score_type": "uncalibrated_model_probability",
    "random_seed": RANDOM_SEED,
    "tfidf_settings": TFIDF_SETTINGS,
    "pipeline_path": str(model_path)
}

with open(
    results_dir / "logistic_selection.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(selection_info, file, indent=4)

print("\nLogistic Regression training completed.")
