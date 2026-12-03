
from pathlib import Path
from time import perf_counter
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn

from datasets import load_from_disk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.metrics import confusion_matrix
from sklearn.exceptions import ConvergenceWarning


# -------------------------------------------
# Step 1: Configuration
# -------------------------------------------

C_VALUES = [0.01, 0.1, 1.0, 10.0]
THRESHOLD = 0.0
RANDOM_SEED = 42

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
# Step 2: Load cleaned dataset
# -------------------------------------------

dataset = load_from_disk("data/cleaned_dataset")

X_train = list(dataset["train"]["text"])
y_train = np.asarray(dataset["train"]["label"])

X_validation = list(dataset["validation"]["text"])
y_validation = np.asarray(
    dataset["validation"]["label"]
)


# -------------------------------------------
# Step 3: Evaluation functions
# -------------------------------------------

def safe_divide(numerator, denominator):
    if denominator == 0:
        return None
    return numerator / denominator


def evaluate(y_true, y_pred):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    return {
        "n": len(y_true),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": safe_divide(tp + tn, len(y_true)),
        "precision": safe_divide(tp, tp + fp),
        "recall": safe_divide(tp, tp + fn),
        "f1": safe_divide(
            2 * tp,
            2 * tp + fp + fn
        ),
        "false_positive_rate": safe_divide(
            fp, fp + tn
        )
    }


# -------------------------------------------
# Step 4: Train and validate each C
# -------------------------------------------

results = []
trained_pipelines = {}

for order, c_value in enumerate(C_VALUES):

    print(f"\nTraining Linear SVM with C={c_value}")

    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(**TFIDF_SETTINGS)
        ),
        (
            "model",
            LinearSVC(
                C=c_value,
                penalty="l2",
                loss="squared_hinge",
                dual=False,
                max_iter=5000,
                tol=1e-4,
                random_state=RANDOM_SEED
            )
        )
    ])

    start_time = perf_counter()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        pipeline.fit(X_train, y_train)

    fit_seconds = perf_counter() - start_time

    convergence_warning = any(
        issubclass(w.category, ConvergenceWarning)
        for w in caught
    )

    if convergence_warning:
        print("WARNING: SVM did not converge.")

    model = pipeline.named_steps["model"]

    # The binary decision score must favor class 1
    if list(model.classes_) != [0, 1]:
        raise ValueError("Unexpected class orientation!")

    # SVM returns margins, NOT probabilities
    margins = np.asarray(
        pipeline.decision_function(X_validation)
    )

    # Explicit rule: scores >= 0 are attacks
    predictions = (margins >= THRESHOLD).astype(int)

    metrics = evaluate(
        y_validation,
        predictions
    )

    result = {
        "candidate_order": order,
        "model": "linear_svm",
        "C": c_value,
        "split": "validation",
        "fit_seconds": fit_seconds,
        "convergence_warning": convergence_warning,
        **metrics
    }

    results.append(result)
    trained_pipelines[order] = pipeline

    print(f"F1: {metrics['f1']:.4f}")
    print(
        "False Positive Rate:",
        f"{metrics['false_positive_rate']:.4f}"
    )
    print(f"Fit time: {fit_seconds:.3f} seconds")


# -------------------------------------------
# Step 5: Verify convergence
# -------------------------------------------

if any(row["convergence_warning"] for row in results):
    raise RuntimeError(
        "At least one candidate has a convergence warning. "
        "Resolve it before selecting and saving the model."
    )


# -------------------------------------------
# Step 6: Select the best candidate
# -------------------------------------------

# Higher F1 -> lower FPR -> earlier candidate
best_result = min(
    results,
    key=lambda row: (
        -row["f1"],
        row["false_positive_rate"],
        row["candidate_order"]
    )
)

best_order = best_result["candidate_order"]
best_pipeline = trained_pipelines[best_order]


# -------------------------------------------
# Step 7: Display results
# -------------------------------------------

results_df = pd.DataFrame(results)

print("\n=== LINEAR SVM VALIDATION RESULTS ===")

print(
    results_df[
        [
            "C",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "false_positive_rate",
            "fit_seconds",
            "convergence_warning"
        ]
    ].to_string(index=False)
)

print("\n=== SELECTED LINEAR SVM ===")
print("Best C:", best_result["C"])
print("Validation F1:", f"{best_result['f1']:.4f}")
print(
    "False Positive Rate:",
    f"{best_result['false_positive_rate']:.4f}"
)

print("\nConfusion Matrix:")
print([
    [best_result["tn"], best_result["fp"]],
    [best_result["fn"], best_result["tp"]]
])


# -------------------------------------------
# Step 8: Save results and selected pipeline
# -------------------------------------------

results_dir = Path("outputs/models")
artifacts_dir = Path("artifacts/models")

results_dir.mkdir(parents=True, exist_ok=True)
artifacts_dir.mkdir(parents=True, exist_ok=True)

results_df.to_csv(
    results_dir / "linear_svm_validation.csv",
    index=False
)

model_path = artifacts_dir / "linear_svm_pipeline.joblib"

joblib.dump(best_pipeline, model_path)


# -------------------------------------------
# Step 9: Save selected Validation predictions
# -------------------------------------------

selected_margins = np.asarray(
    best_pipeline.decision_function(X_validation)
)

selected_predictions = (
    selected_margins >= THRESHOLD
).astype(int)

predictions_df = pd.DataFrame({
    "validation_index": range(len(y_validation)),
    "actual_label": y_validation,
    "predicted_label": selected_predictions,
    "score_type": "signed_margin",
    "margin": selected_margins
})

predictions_df.to_csv(
    results_dir / "linear_svm_validation_predictions.csv",
    index=False
)


# -------------------------------------------
# Step 10: Save model metadata
# -------------------------------------------

selection_info = {
    "model": "linear_svm",
    "candidate_C_values": C_VALUES,
    "selected_C": best_result["C"],
    "selected_candidate_order": best_order,
    "validation_f1": best_result["f1"],
    "validation_false_positive_rate":
        best_result["false_positive_rate"],
    "positive_class": 1,
    "score_type": "signed_margin",
    "threshold": THRESHOLD,
    "decision_rule": "signed_margin >= 0",
    "penalty": "l2",
    "loss": "squared_hinge",
    "dual": False,
    "max_iter": 5000,
    "random_seed": RANDOM_SEED,
    "sklearn_version": sklearn.__version__,
    "tfidf_settings": TFIDF_SETTINGS,
    "pipeline_path": str(model_path)
}

with open(
    results_dir / "linear_svm_selection.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(selection_info, file, indent=4)

print("\nLinear SVM training completed.")
print("Validation results and selected pipeline saved.")
