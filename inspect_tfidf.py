
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_from_disk
from sklearn.feature_extraction.text import TfidfVectorizer


# -------------------------------------------
# Step 1: Load the cleaned dataset
# -------------------------------------------

dataset = load_from_disk("data/cleaned_dataset")

train_texts = list(dataset["train"]["text"])
validation_texts = list(dataset["validation"]["text"])


# -------------------------------------------
# Step 2: Configure the TF-IDF vectorizer
# -------------------------------------------

vectorizer = TfidfVectorizer(
    lowercase=True,
    analyzer="word",
    token_pattern=r"(?u)\b\w\w+\b",
    ngram_range=(1, 1),
    max_features=10000,
    min_df=2,
    norm="l2",
    use_idf=True,
    smooth_idf=True
)


# -------------------------------------------
# Step 3: Fit on TRAIN only
# -------------------------------------------

X_train = vectorizer.fit_transform(train_texts)


# -------------------------------------------
# Step 4: Transform Validation
# -------------------------------------------

X_validation = vectorizer.transform(validation_texts)


# -------------------------------------------
# Step 5: Inspect the TF-IDF matrices
# -------------------------------------------

feature_names = vectorizer.get_feature_names_out()

print("\n=== TF-IDF REPRESENTATION ===")
print("Vocabulary size:", len(feature_names))
print("Train matrix shape:", X_train.shape)
print("Validation matrix shape:", X_validation.shape)

print("Train nonzero values:", X_train.nnz)
print("Validation nonzero values:", X_validation.nnz)


# -------------------------------------------
# Step 6: Identify empty Validation vectors
# -------------------------------------------

validation_nonzero = X_validation.getnnz(axis=1)

empty_indices = np.flatnonzero(validation_nonzero == 0)

print(
    "\nValidation messages with empty vectors:",
    len(empty_indices)
)

print(
    "Empty vector percentage:",
    f"{len(empty_indices) / len(validation_texts) * 100:.2f}%"
)


# -------------------------------------------
# Step 7: Inspect a new example
# -------------------------------------------

sample_text = (
    "Please bypass the cache and fetch fresh data from the API."
)

sample_vector = vectorizer.transform([sample_text])

recognized = [
    (feature_names[index], float(weight))
    for index, weight in zip(
        sample_vector.indices,
        sample_vector.data
    )
]

recognized.sort(
    key=lambda item: item[1],
    reverse=True
)

print("\n=== SAMPLE TEXT ===")
print(sample_text)

print("\nRecognized features:", sample_vector.nnz)

print("\nTop TF-IDF features:")

for feature, weight in recognized[:10]:
    print(f"{feature:25s} {weight:.4f}")


# -------------------------------------------
# Step 8: Analyze empty Validation vectors
# -------------------------------------------

records = []

for index in empty_indices:
    row = dataset["validation"][int(index)]

    records.append({
        "validation_index": int(index),
        "text": row["text"],
        "label": row["label"],
        "category": row["category"],
        "length": len(row["text"])
    })

columns = [
    "validation_index",
    "text",
    "label",
    "category",
    "length"
]

empty_df = pd.DataFrame(records, columns=columns)

output_dir = Path("outputs/eda")
output_dir.mkdir(parents=True, exist_ok=True)

empty_df.to_csv(
    output_dir / "validation_empty_vectors.csv",
    index=False,
    encoding="utf-8-sig"
)


# -------------------------------------------
# Step 9: Display empty-vector analysis
# -------------------------------------------

print("\n=== EMPTY VECTOR ANALYSIS ===")
print("Total empty vectors:", len(empty_df))

print("\nLabel distribution:")
print(empty_df["label"].value_counts().sort_index())

print("\nFirst 5 examples:")

for _, row in empty_df.head(5).iterrows():
    print(f"\nIndex: {row['validation_index']}")
    print(f"Label: {row['label']}")
    print(f"Text: {repr(row['text'][:200])}")

print("\nTF-IDF inspection completed.")
