
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datasets import load_from_disk


# 1. Load the cleaned dataset
DATA_DIR = Path("data/cleaned_dataset")
OUTPUT_DIR = Path("outputs/eda")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

dataset = load_from_disk(str(DATA_DIR))


def prepare_split(split_name):
    df = dataset[split_name].to_pandas()

    df["split"] = split_name
    df["length_chars"] = df["text"].map(len)

    df["category_clean"] = (
        df["category"]
        .fillna("")
        .astype(str)
        .str.strip()
        .replace("", "(missing)")
    )

    return df


train = prepare_split("train")
validation = prepare_split("validation")

data = pd.concat(
    [train, validation],
    ignore_index=True
)


# 2. Class distribution
class_counts = (
    data.groupby(["split", "label"])
    .size()
    .reset_index(name="count")
)

split_sizes = data.groupby("split").size()

class_counts["proportion"] = class_counts.apply(
    lambda row: row["count"] / split_sizes[row["split"]],
    axis=1
)

class_counts.to_csv(
    OUTPUT_DIR / "class_distribution.csv",
    index=False
)

print("\n=== CLASS DISTRIBUTION ===")
print(class_counts.to_string(index=False))

class_plot = (
    class_counts.pivot(
        index="split",
        columns="label",
        values="proportion"
    )
    .reindex(["train", "validation"])
    .fillna(0)
    .rename(columns={0: "Benign (0)", 1: "Attack (1)"})
)

fig, ax = plt.subplots(figsize=(8, 5))
class_plot.plot(kind="bar", ax=ax)
ax.set_title("Class Distribution by Split")
ax.set_ylabel("Proportion")
ax.set_xlabel("")
ax.set_ylim(0, 1)
ax.tick_params(axis="x", rotation=0)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "class_distribution.png", dpi=150)
plt.close(fig)


# 3. Message length statistics
length_summary = (
    data.groupby("split")["length_chars"]
    .describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.99])
)

length_summary.to_csv(
    OUTPUT_DIR / "length_statistics.csv"
)

print("\n=== LENGTH STATISTICS ===")
print(length_summary.to_string())


# 4. Length bins defined using TRAIN only
quantiles = [
    int(train["length_chars"].quantile(q))
    for q in [0.25, 0.50, 0.75]
]

thresholds = sorted(
    {value for value in quantiles if value > 0}
)

edges = [0] + thresholds + [float("inf")]

labels = []

for left, right in zip(edges[:-1], edges[1:]):
    if np.isinf(right):
        labels.append(f"{left}+")
    else:
        labels.append(f"{left}-{right - 1}")


def length_counts(df):
    bands = pd.cut(
        df["length_chars"],
        bins=edges,
        labels=labels,
        right=False,
        include_lowest=True
    )

    return bands.value_counts(sort=False).reindex(
        labels, fill_value=0
    )


train_counts = length_counts(train)
validation_counts = length_counts(validation)

bin_summary = pd.DataFrame({
    "length_bin": labels,
    "train_count": train_counts.to_numpy(),
    "validation_count": validation_counts.to_numpy()
})

bin_summary["train_proportion"] = (
    bin_summary["train_count"] / len(train)
)

bin_summary["validation_proportion"] = (
    bin_summary["validation_count"] / len(validation)
)

tv_distance = 0.5 * (
    bin_summary["train_proportion"]
    - bin_summary["validation_proportion"]
).abs().sum()

bin_summary.to_csv(
    OUTPUT_DIR / "length_bins.csv",
    index=False
)

print("\n=== LENGTH DISTRIBUTION ===")
print(bin_summary.to_string(index=False))
print(f"\nTotal Variation Distance: {tv_distance:.4f}")

fig, ax = plt.subplots(figsize=(9, 5))
bin_summary.set_index("length_bin")[
    ["train_proportion", "validation_proportion"]
].plot(kind="bar", ax=ax)

ax.set_title("Message Length Distribution")
ax.set_xlabel("Original message length (characters)")
ax.set_ylabel("Proportion")
ax.tick_params(axis="x", rotation=0)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "length_distribution.png", dpi=150)
plt.close(fig)


# 5. Category distribution
category_counts = (
    data.groupby(["split", "category_clean"])
    .size()
    .reset_index(name="count")
)

category_counts["proportion"] = (
    category_counts["count"]
    / category_counts.groupby("split")["count"].transform("sum")
)

category_counts.to_csv(
    OUTPUT_DIR / "category_distribution.csv",
    index=False
)

print("\n=== TOP 10 TRAIN CATEGORIES ===")

top_categories = (
    category_counts[category_counts["split"] == "train"]
    .sort_values("count", ascending=False)
    .head(10)
)

print(top_categories.to_string(index=False))


# 6. Inspect benign hard-negative examples
def is_hard_negative(tags):
    return (
        isinstance(tags, (list, tuple, np.ndarray))
        and "hard_negative" in tags
    )


hard_negatives = train[
    (train["label"] == 0)
    & train["tags"].map(is_hard_negative)
]

hard_negatives[
    ["row_id", "text", "label", "category", "source"]
].head(10).to_csv(
    OUTPUT_DIR / "hard_negative_examples.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nBenign hard-negative examples:", len(hard_negatives))


# 7. Save the reproducibility details
metadata = {
    "splits_analyzed": ["train", "validation"],
    "length_unit": "Unicode code points in original text",
    "length_bin_edges": [
        None if np.isinf(edge) else int(edge)
        for edge in edges
    ],
    "length_bin_convention": "left-inclusive, right-exclusive",
    "train_quantiles": [0.25, 0.50, 0.75],
    "total_variation": float(tv_distance)
}

with (OUTPUT_DIR / "eda_metadata.json").open(
    "w", encoding="utf-8"
) as file:
    json.dump(metadata, file, indent=2)

print("\nEDA completed successfully.")
print("Results saved to:", OUTPUT_DIR)

#-------------#


# 8. Compare category composition across Train and Validation

# Select the eight most common categories using Train only
top_categories = (
    train["category_clean"]
    .value_counts()
    .head(8)
    .index
    .tolist()
)

# Preserve missing categories as an explicit group if present
if (
    "(missing)" in data["category_clean"].values
    and "(missing)" not in top_categories
):
    top_categories.append("(missing)")

# Combine all remaining categories into "Other"
category_data = data[["split", "category_clean"]].copy()

category_data["category_group"] = (
    category_data["category_clean"]
    .where(
        category_data["category_clean"].isin(top_categories),
        "Other"
    )
)

# Count messages by split and category
category_table = pd.crosstab(
    category_data["split"],
    category_data["category_group"]
)

category_table = category_table.reindex(
    index=["train", "validation"],
    fill_value=0
)

ordered_columns = top_categories.copy()

if "Other" in category_table.columns:
    ordered_columns.append("Other")

category_table = category_table.reindex(
    columns=ordered_columns,
    fill_value=0
)

# Convert counts into proportions
category_proportions = category_table.div(
    category_table.sum(axis=1),
    axis=0
)

category_table.to_csv(
    OUTPUT_DIR / "category_comparison_counts.csv"
)

category_proportions.to_csv(
    OUTPUT_DIR / "category_comparison_proportions.csv"
)

print("\n=== CATEGORY COMPARISON (%) ===")
print((category_proportions * 100).round(2).to_string())


# Plot a stacked bar chart
fig, ax = plt.subplots(figsize=(11, 6))

category_proportions.plot(
    kind="bar",
    stacked=True,
    ax=ax
)

ax.set_title("Category Composition: Train vs Validation")
ax.set_ylabel("Proportion")
ax.set_xlabel("")
ax.set_ylim(0, 1)
ax.tick_params(axis="x", rotation=0)
ax.legend(
    title="Category",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "category_comparison.png",
    dpi=150,
    bbox_inches="tight"
)
plt.close(fig)


# 9. Examine the relationship between category and label
category_label_table = pd.crosstab(
    train["category_clean"],
    train["label"]
).reindex(
    columns=[0, 1],
    fill_value=0
)

category_label_table.columns = [
    "Benign_label_0",
    "Attack_label_1"
]

category_label_table["total"] = (
    category_label_table["Benign_label_0"]
    + category_label_table["Attack_label_1"]
)

category_label_table = category_label_table.sort_values(
    "total",
    ascending=False
)

category_label_table.to_csv(
    OUTPUT_DIR / "category_vs_label.csv"
)

print("\n=== CATEGORY VS LABEL (TRAIN) ===")
print(category_label_table.head(12).to_string())

print("\nAdditional EDA reports saved successfully.")
