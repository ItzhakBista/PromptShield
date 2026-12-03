
from pathlib import Path
from time import perf_counter
import json

import joblib
import pandas as pd
from datasets import load_from_disk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix


# -------------------------------------------
# Step 1: Configuration
# -------------------------------------------

ALPHA_VALUES = [0.01, 0.1, 1.0]
THRESHOLD = 0.50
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
y_train = list(dataset["train"]["label"])

X_validation = list(dataset["validation"]["text"])
y_validation = list(dataset["validation"]["label"])


# -------------------------------------------
# Step 3: Evaluation function
# -------------------------------------------

def safe_divide(a, b):
    return None if b == 0 else a / b


def evaluate(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    n = len(y_true)

    return {
        "n": n,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": safe_divide(tp + tn, n),
        "precision": safe_divide(tp, tp + fp),
        "recall": safe_divide(tp, tp + fn),
        "f1": safe_divide(
            2 * tp,
            2 * tp + fp + fn
        ),
        "false_positive_rate": safe_divide(
            fp,
            fp + tn
        )
    }


# -------------------------------------------
# Step 4: Train and validate candidates
# -------------------------------------------

candidate_results = []
trained_pipelines = {}

for order, alpha in enumerate(ALPHA_VALUES):

    print(f"\nTraining Naive Bayes with alpha={alpha}")

    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(**TFIDF_SETTINGS)
        ),
        (
            "model",
            MultinomialNB(alpha=alpha)
        )
    ])

    start_time = perf_counter()

    # Both TF-IDF and Naive Bayes learn from Train only
    pipeline.fit(X_train, y_train)

    fit_seconds = perf_counter() - start_time

    # Estimate class probabilities on Validation
    probabilities = pipeline.predict_proba(X_validation)

    # Find the column corresponding to class 1
    classes = list(pipeline.named_steps["model"].classes_)
    positive_index = classes.index(1)

    attack_probabilities = probabilities[:, positive_index]

    # Explicit threshold: equality is classified as 1
    predictions = [
        1 if score >= THRESHOLD else 0
        for score in attack_probabilities
    ]

    metrics = evaluate(y_validation, predictions)

    result = {
        "candidate_order": order,
        "model": "multinomial_naive_bayes",
        "alpha": alpha,
        "split": "validation",
        "fit_seconds": fit_seconds,
        **metrics
    }

    candidate_results.append(result)
    trained_pipelines[order] = pipeline

    print(f"F1: {metrics['f1']:.4f}")
    print(
        "False Positive Rate:",
        f"{metrics['false_positive_rate']:.4f}"
    )
    print(f"Training time: {fit_seconds:.3f} seconds")


# -------------------------------------------
# Step 5: Select the best candidate
# -------------------------------------------

# Primary criterion: highest F1
# First tie-break: lowest false-positive rate
# Second tie-break: earliest candidate order

best_result = min(
    candidate_results,
    key=lambda row: (
        -row["f1"],
        row["false_positive_rate"],
        row["candidate_order"]
    )
)

best_order = best_result["candidate_order"]
best_alpha = best_result["alpha"]
best_pipeline = trained_pipelines[best_order]


print("\n=== NAIVE BAYES VALIDATION RESULTS ===")

results_df = pd.DataFrame(candidate_results)

print(
    results_df[
        [
            "alpha",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "false_positive_rate",
            "fit_seconds"
        ]
    ].to_string(index=False)
)

print("\n=== SELECTED MODEL ===")
print("Best alpha:", best_alpha)
print("Validation F1:", f"{best_result['f1']:.4f}")
print(
    "Validation False Positive Rate:",
    f"{best_result['false_positive_rate']:.4f}"
)

print("\nConfusion Matrix:")
print([
    [best_result["tn"], best_result["fp"]],
    [best_result["fn"], best_result["tp"]]
])


# -------------------------------------------
# Step 6: Save validation results and model
# -------------------------------------------

results_dir = Path("outputs/models")
artifacts_dir = Path("artifacts/models")

results_dir.mkdir(parents=True, exist_ok=True)
artifacts_dir.mkdir(parents=True, exist_ok=True)

results_df.to_csv(
    results_dir / "naive_bayes_validation.csv",
    index=False
)

model_path = artifacts_dir / "naive_bayes_pipeline.joblib"

joblib.dump(best_pipeline, model_path)

selection_info = {
    "model": "multinomial_naive_bayes",
    "candidate_alphas": ALPHA_VALUES,
    "selected_alpha": best_alpha,
    "selected_candidate_order": best_order,
    "validation_f1": best_result["f1"],
    "validation_false_positive_rate":
        best_result["false_positive_rate"],
    "positive_class": 1,
    "threshold": THRESHOLD,
    "decision_rule": "class_1_probability >= 0.50",
    "score_type": "uncalibrated_model_probability",
    "random_seed": RANDOM_SEED,
    "random_seed_note":
        "Declared for reproducibility; MultinomialNB is deterministic.",
    "tfidf_settings": TFIDF_SETTINGS,
    "pipeline_path": str(model_path)
}

with open(
    results_dir / "naive_bayes_selection.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(selection_info, file, indent=4)

print("\nNaive Bayes training completed.")
print("Validation results and selected pipeline saved.")
