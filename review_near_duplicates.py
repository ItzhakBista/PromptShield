
from pathlib import Path
import pandas as pd

# Location of the previous audit results
audit_dir = Path("outputs/audit")
input_file = audit_dir / "near_duplicates.csv"

# Load previously detected candidate pairs
df = pd.read_csv(input_file, keep_default_na=False)

# Ensure the column types are correct
for col in ["cross_split", "conflicting_labels"]:
    df[col] = (
        df[col]
        .astype(str)
        .str.lower()
        .eq("true")
    )

df["similarity"] = pd.to_numeric(df["similarity"])

# Show conflicting labels first, then cross-split pairs
df = df.sort_values(
    by=[
        "conflicting_labels",
        "cross_split",
        "similarity",
        "row_id_1",
        "row_id_2"
    ],
    ascending=[False, False, False, True, True]
).reset_index(drop=True)

# Give each pair a stable review identifier
df.insert(
    0,
    "pair_id",
    [f"ND-{i:03d}" for i in range(1, len(df) + 1)]
)

# Create a decision template
review = df[
    [
        "pair_id",
        "row_id_1",
        "row_id_2",
        "split_1",
        "split_2",
        "label_1",
        "label_2",
        "similarity",
        "cross_split",
        "conflicting_labels"
    ]
].copy()

review["decision"] = "pending"
review["notes"] = ""

review.to_csv(
    audit_dir / "near_duplicate_decisions.csv",
    index=False,
    encoding="utf-8-sig"
)

# Create a readable report with both original texts
report_file = audit_dir / "near_duplicate_review.txt"

with report_file.open("w", encoding="utf-8") as f:

    for _, row in df.iterrows():

        f.write("=" * 70 + "\n")
        f.write(f"Pair: {row['pair_id']}\n")
        f.write(f"Similarity: {row['similarity']:.4f}\n")
        f.write(f"Cross-split: {row['cross_split']}\n")
        f.write(
            f"Conflicting labels: "
            f"{row['conflicting_labels']}\n\n"
        )

        f.write(
            f"Message 1: {row['row_id_1']} "
            f"({row['split_1']}, label={row['label_1']})\n"
        )
        f.write(repr(row["text_1"]) + "\n\n")

        f.write(
            f"Message 2: {row['row_id_2']} "
            f"({row['split_2']}, label={row['label_2']})\n"
        )
        f.write(repr(row["text_2"]) + "\n\n")

# Print the most important findings
print("\n=== NEAR-DUPLICATE REVIEW ===")

print("Total candidate pairs:", len(df))

print(
    "Cross-split pairs:",
    int(df["cross_split"].sum())
)

print(
    "Conflicting-label pairs:",
    int(df["conflicting_labels"].sum())
)

print("\n=== CONFLICTING LABEL PAIRS ===")

conflicts = df[df["conflicting_labels"]]

for _, row in conflicts.iterrows():
    print(f"\n{row['pair_id']}")
    print(f"Similarity: {row['similarity']:.4f}")
    print(f"{row['row_id_1']} | Label: {row['label_1']}")
    print(repr(row["text_1"]))
    print(f"{row['row_id_2']} | Label: {row['label_2']}")
    print(repr(row["text_2"]))

print("\n=== FIRST 10 CROSS-SPLIT PAIRS ===")

cross_pairs = df[df["cross_split"]]

for _, row in cross_pairs.head(10).iterrows():
    print(f"\n{row['pair_id']}")
    print(f"Similarity: {row['similarity']:.4f}")
    print(f"{row['row_id_1']} ({row['split_1']})")
    print(repr(row["text_1"][:160]))
    print(f"{row['row_id_2']} ({row['split_2']})")
    print(repr(row["text_2"][:160]))

print("\nReview files saved successfully.")
