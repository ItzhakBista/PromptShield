
from collections import Counter
from pathlib import Path
import json

from datasets import load_from_disk
from sklearn.metrics import confusion_matrix


# -------------------------------------------
# Step 1: Load cleaned data
# -------------------------------------------

dataset = load_from_disk("data/cleaned_dataset")

y_train = list(dataset["train"]["label"])
y_validation = list(dataset["validation"]["label"])


# -------------------------------------------
# Step 2: Find the majority class in Train
# -------------------------------------------

class_counts = Counter(y_train)

benign_count = class_counts.get(0, 0)
attack_count = class_counts.get(1, 0)

# On a tie, choose class 0
majority_class = 1 if attack_count > benign_count else 0

print("=== MAJORITY BASELINE ===")
print("Train class counts:", dict(class_counts))
print("Selected majority class:", majority_class)


# -------------------------------------------
# Step 3: Predict on Validation
# -------------------------------------------

y_pred = [majority_class] * len(y_validation)


# -------------------------------------------
# Step 4: Calculate the confusion matrix
# -------------------------------------------

cm = confusion_matrix(
    y_validation,
    y_pred,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()


# -------------------------------------------
# Step 5: Calculate evaluation metrics
# -------------------------------------------

def safe_divide(numerator, denominator):
    if denominator == 0:
        return None
    return numerator / denominator


n = len(y_validation)

accuracy = safe_divide(tp + tn, n)
precision = safe_divide(tp, tp + fp)
recall = safe_divide(tp, tp + fn)
f1 = safe_divide(2 * tp, 2 * tp + fp + fn)
false_positive_rate = safe_divide(fp, fp + tn)


def format_metric(value):
    if value is None:
        return "N/A"
    return f"{value:.4f} ({value * 100:.2f}%)"


print("\n=== CONFUSION MATRIX ===")
print(cm)

print("\nTN:", tn)
print("FP:", fp)
print("FN:", fn)
print("TP:", tp)

print("\n=== VALIDATION METRICS ===")
print("Accuracy:", format_metric(accuracy))
print("Precision:", format_metric(precision))
print("Recall:", format_metric(recall))
print("F1:", format_metric(f1))
print("False Positive Rate:", format_metric(false_positive_rate))


# -------------------------------------------
# Step 6: Save the baseline validation result
# -------------------------------------------

output_dir = Path("outputs/models")
output_dir.mkdir(parents=True, exist_ok=True)

result = {
    "model": "majority_baseline",
    "split": "validation",
    "majority_class": majority_class,
    "n": n,
    "tn": int(tn),
    "fp": int(fp),
    "fn": int(fn),
    "tp": int(tp),
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1": f1,
    "false_positive_rate": false_positive_rate,
    "score_type": None,
    "decision_rule": "predict_training_majority"
}

with open(
    output_dir / "baseline_validation.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(result, file, indent=4)

print("\nBaseline validation results saved successfully.")
