
from pathlib import Path
from time import perf_counter
import json

import joblib
import numpy as np
import pandas as pd
import sklearn

from datasets import load_from_disk
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix


# -------------------------------------------
# Step 1: Configuration
# -------------------------------------------

RANDOM_SEED = 42
THRESHOLD = 0.50
N_ESTIMATORS = 120

FOREST_CONFIGS = [
    {"max_depth": 10, "min_samples_leaf": 1},
    {"max_depth": 20, "min_samples_leaf": 1},
    {"max_depth": None, "min_samples_leaf": 2},
    {"max_depth": None, "min_samples_leaf": 1}
]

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

validation_row_ids = list(
    dataset["validation"]["row_id"]
)


# -------------------------------------------
# Step 3: Define evaluation metrics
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
            2 * tp,
            2 * tp + fp + fn
        ),
        "false_positive_rate": safe_divide(
            fp, fp + tn
        )
    }


# -------------------------------------------
# Step 4: Train and validate candidates
# -------------------------------------------

results = []
trained_pipelines = {}

for order, config in enumerate(FOREST_CONFIGS):

    print(f"\nTraining Random Forest candidate {order + 1}")
    print("Configuration:", config)

    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(**TFIDF_SETTINGS)
        ),
        (
            "model",
            RandomForestClassifier(
                n_estimators=N_ESTIMATORS,
                max_depth=config["max_depth"],
                min_samples_leaf=config["min_samples_leaf"],
                max_features="sqrt",
                bootstrap=True,
                random_state=RANDOM_SEED,
                n_jobs=-1
            )
        )
    ])

    start = perf_counter()

    # Learn vocabulary, IDF and forest on Train only
    pipeline.fit(X_train, y_train)

    fit_seconds = perf_counter() - start

    model = pipeline.named_steps["model"]

    # Find probability column for class 1
    classes = list(model.classes_)

    if classes != [0, 1]:
        raise ValueError("Unexpected model classes!")

    probabilities = pipeline.predict_proba(
        X_validation
    )[:, classes.index(1)]

    # Explicit rule: flag at probability >= 0.50
    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    metrics = evaluate(y_validation, predictions)

    result = {
        "candidate_order": order,
        "model": "random_forest",
        "max_depth": config["max_depth"],
        "min_samples_leaf": config["min_samples_leaf"],
        "n_estimators": N_ESTIMATORS,
        "split": "validation",
        "fit_seconds": fit_seconds,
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
# Step 5: Select the best candidate
# -------------------------------------------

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
# Step 6: Display results
# -------------------------------------------

results_df = pd.DataFrame(results)

print("\n=== RANDOM FOREST VALIDATION RESULTS ===")

print(
    results_df[
        [
            "candidate_order",
            "max_depth",
            "min_samples_leaf",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "false_positive_rate",
            "fit_seconds"
        ]
    ].to_string(index=False)
)

print("\n=== SELECTED RANDOM FOREST ===")

print("Candidate:", best_order + 1)
print("Max depth:", best_result["max_depth"])
print(
    "Min samples leaf:",
    best_result["min_samples_leaf"]
)
print("Number of trees:", N_ESTIMATORS)

print(
    "Validation F1:",
    f"{best_result['f1']:.4f}"
)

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
# Step 7: Save results and selected pipeline
# -------------------------------------------

results_dir = Path("outputs/models")
artifacts_dir = Path("artifacts/models")

results_dir.mkdir(parents=True, exist_ok=True)
artifacts_dir.mkdir(parents=True, exist_ok=True)

results_df.to_csv(
    results_dir / "random_forest_validation.csv",
    index=False
)

model_path = (
    artifacts_dir / "random_forest_pipeline.joblib"
)

joblib.dump(best_pipeline, model_path)


# -------------------------------------------
# Step 8: Save selected Validation predictions
# -------------------------------------------

selected_model = best_pipeline.named_steps["model"]

selected_probabilities = (
    best_pipeline.predict_proba(X_validation)[
        :,
        list(selected_model.classes_).index(1)
    ]
)

selected_predictions = (
    selected_probabilities >= THRESHOLD
).astype(int)

predictions_df = pd.DataFrame({
    "row_id": validation_row_ids,
    "split": "validation",
    "actual_label": y_validation,
    "predicted_label": selected_predictions,
    "score_type": "uncalibrated_model_probability",
    "class_1_probability": selected_probabilities
})

predictions_df.to_csv(
    results_dir / "random_forest_validation_predictions.csv",
    index=False
)


# -------------------------------------------
# Step 9: Save model metadata
# -------------------------------------------

selection_info = {
    "model": "random_forest",
    "candidate_configs": FOREST_CONFIGS,
    "selected_candidate_order": best_order,
    "selected_max_depth": best_result["max_depth"],
    "selected_min_samples_leaf":
        best_result["min_samples_leaf"],
    "n_estimators": N_ESTIMATORS,
    "max_features": "sqrt",
    "bootstrap": True,
    "random_seed": RANDOM_SEED,
    "validation_f1": best_result["f1"],
    "validation_false_positive_rate":
        best_result["false_positive_rate"],
    "positive_class": 1,
    "score_type": "uncalibrated_model_probability",
    "threshold": THRESHOLD,
    "decision_rule": "class_1_probability >= 0.50",
    "tfidf_settings": TFIDF_SETTINGS,
    "sklearn_version": sklearn.__version__,
    "pipeline_path": str(model_path)
}

with open(
    results_dir / "random_forest_selection.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(selection_info, file, indent=4)

print("\nRandom Forest training completed.")
print("Validation results and selected pipeline saved.")
