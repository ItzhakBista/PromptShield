
from datasets import load_dataset
from collections import Counter
import pandas as pd
import hashlib
import unicodedata
from pathlib import Path

# Load the exact dataset revision
dataset = load_dataset(
    "neuralchemy/Prompt-injection-dataset",
    name="core",
    revision="d7aaffe490e8704feba3c0444f5826a9ed1d3552"
)

def is_empty(value):
    return not isinstance(value, str) or not value.strip()


results = []

# Examine each dataset split
for split_name, split_data in dataset.items():

    labels = split_data["label"]
    texts = split_data["text"]
    group_ids = split_data["group_id"]

    label_counts = Counter(labels)

    total = len(split_data)
    benign = label_counts.get(0, 0)
    attack = label_counts.get(1, 0)

    invalid_labels = sum(
        label not in (0, 1) for label in labels
    )

    empty_texts = sum(
        is_empty(text) for text in texts
    )

    missing_groups = sum(
        is_empty(group_id) for group_id in group_ids
    )

    results.append({
        "Split": split_name,
        "Total": total,
        "Benign (0)": benign,
        "Attack (1)": attack,
        "Invalid Labels": invalid_labels,
        "Empty Texts": empty_texts,
        "Missing Group IDs": missing_groups
    })

# Create the audit summary table
audit_df = pd.DataFrame(results)

print(audit_df.to_string(index=False))

# Save the initial audit
audit_df.to_csv(
    "data_audit_initial.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nInitial data audit saved successfully.")


#----------------------#

# Step 1: Normalize text for duplicate detection
def normalize_text(text):
    if not isinstance(text, str):
        return ""

    text = unicodedata.normalize("NFKC", text)
    text = text.casefold()
    text = " ".join(text.split())

    return text


# Step 2: Prepare a table with all records
records = []

for split_name, split_data in dataset.items():
    for index, row in enumerate(split_data):
        original_text = row["text"]

        records.append({
            "row_id": f"{split_name}:{index}",
            "split": split_name,
            "text": original_text,
            "normalized_text": normalize_text(original_text),
            "label": row["label"],
            "group_id": row["group_id"]
        })

df = pd.DataFrame(records)


# Step 3: Collect duplicate groups
duplicate_groups = []
duplicate_rows = []


def audit_duplicates(column, duplicate_type):

    for key, group in df.groupby(column, sort=False):

        if key is None or key == "" or len(group) < 2:
            continue

        splits = sorted(group["split"].unique())
        labels = sorted(group["label"].unique())

        cross_split = len(splits) > 1
        conflicting_labels = len(labels) > 1

        # Use a short hash to identify text groups
        if duplicate_type == "Group ID":
            key_id = str(key)
        else:
            key_id = hashlib.sha256(
                str(key).encode("utf-8")
            ).hexdigest()[:16]

        duplicate_groups.append({
            "type": duplicate_type,
            "key_id": key_id,
            "row_count": len(group),
            "splits": ", ".join(splits),
            "labels": ", ".join(map(str, labels)),
            "cross_split": cross_split,
            "conflicting_labels": conflicting_labels
        })

        for _, row in group.iterrows():
            duplicate_rows.append({
                "type": duplicate_type,
                "key_id": key_id,
                "row_id": row["row_id"],
                "split": row["split"],
                "label": row["label"],
                "group_id": row["group_id"],
                "text_preview": repr(row["text"][:120])
            })


# Run the three duplicate audits
audit_duplicates("text", "Exact")
audit_duplicates("normalized_text", "Normalized")
audit_duplicates("group_id", "Group ID")


# Step 4: Save the findings
output_dir = Path("outputs/audit")
output_dir.mkdir(parents=True, exist_ok=True)

groups_df = pd.DataFrame(duplicate_groups)
rows_df = pd.DataFrame(duplicate_rows)

groups_df.to_csv(
    output_dir / "duplicate_groups.csv",
    index=False
)

rows_df.to_csv(
    output_dir / "duplicate_rows.csv",
    index=False
)


# Step 5: Display a summary
print("\n=== DUPLICATE AUDIT ===")

for duplicate_type in ["Exact", "Normalized", "Group ID"]:

    if groups_df.empty:
        count = 0
        cross_count = 0
    else:
        subset = groups_df[
            groups_df["type"] == duplicate_type
        ]

        count = len(subset)
        cross_count = int(subset["cross_split"].sum())

    print(f"\n{duplicate_type}:")
    print(f"  Repeated groups: {count}")
    print(f"  Cross-split groups: {cross_count}")


if not groups_df.empty:
    conflicts = groups_df[
        groups_df["conflicting_labels"]
    ]

    print(
        "\nGroups with conflicting labels:",
        len(conflicts)
    )

print("\nDuplicate audit files saved.")

#----------------------#

normalized_duplicates = rows_df[
    rows_df["type"] == "Normalized"
]

print("\n=== NORMALIZED DUPLICATE DETAILS ===")

print(
    normalized_duplicates[
        ["row_id", "split", "label", "text_preview"]
    ].to_string(index=False)
)


#----------------------#


import math
from collections import defaultdict, Counter

MIN_LENGTH = 40
SHINGLE_SIZE = 5
THRESHOLD = 0.90


# Create the set of 5-character shingles
def make_shingles(text, size=SHINGLE_SIZE):
    return {
        text[i:i + size]
        for i in range(len(text) - size + 1)
    }


# Keep messages with at least 40 normalized characters
eligible = df[
    df["normalized_text"].str.len() >= MIN_LENGTH
].reset_index(drop=True)

texts = eligible["normalized_text"].tolist()

shingle_sets = [
    make_shingles(text)
    for text in texts
]


# Count in how many messages each shingle occurs
frequencies = Counter()

for shingles in shingle_sets:
    frequencies.update(shingles)


# Index prefixes to avoid comparing all message pairs
inverted_index = defaultdict(list)

near_duplicate_pairs = []
pairs_checked = 0


for current_idx, current_set in enumerate(shingle_sets):

    current_size = len(current_set)

    # Use a global ordering: rare shingles come first
    ordered = sorted(
        current_set,
        key=lambda token: (frequencies[token], token)
    )

    prefix_length = max(
        1,
        current_size - math.ceil(THRESHOLD * current_size) + 1
    )

    prefix = ordered[:prefix_length]

    candidate_ids = set()

    for token in prefix:
        candidate_ids.update(inverted_index[token])

    # Compare only candidate message pairs
    for previous_idx in sorted(candidate_ids):

        previous_set = shingle_sets[previous_idx]
        previous_size = len(previous_set)

        # Identical normalized text was already audited
        if texts[current_idx] == texts[previous_idx]:
            continue

        # A necessary size condition for Jaccard >= threshold
        smaller = min(current_size, previous_size)
        larger = max(current_size, previous_size)

        if smaller / larger < THRESHOLD:
            continue

        intersection = len(current_set & previous_set)
        union = current_size + previous_size - intersection

        similarity = intersection / union
        pairs_checked += 1

        if similarity >= THRESHOLD:

            first = eligible.iloc[previous_idx]
            second = eligible.iloc[current_idx]

            near_duplicate_pairs.append({
                "row_id_1": first["row_id"],
                "row_id_2": second["row_id"],
                "split_1": first["split"],
                "split_2": second["split"],
                "label_1": first["label"],
                "label_2": second["label"],
                "group_id_1": first["group_id"],
                "group_id_2": second["group_id"],
                "similarity": similarity,
                "cross_split": first["split"] != second["split"],
                "conflicting_labels": first["label"] != second["label"],
                "text_1": first["text"],
                "text_2": second["text"]
            })

    # Add this message to the index after comparisons
    for token in prefix:
        inverted_index[token].append(current_idx)


columns = [
    "row_id_1", "row_id_2",
    "split_1", "split_2",
    "label_1", "label_2",
    "group_id_1", "group_id_2",
    "similarity", "cross_split",
    "conflicting_labels", "text_1", "text_2"
]

near_df = pd.DataFrame(near_duplicate_pairs, columns=columns)

near_df.to_csv(
    output_dir / "near_duplicates.csv",
    index=False,
    encoding="utf-8-sig"
)


print("\n=== NEAR-DUPLICATE AUDIT ===")
print("Eligible messages:", len(eligible))
print("Candidate pairs compared:", pairs_checked)
print("Near-duplicate pairs:", len(near_df))

if not near_df.empty:
    print(
        "Cross-split pairs:",
        int(near_df["cross_split"].sum())
    )

    print(
        "Pairs with conflicting labels:",
        int(near_df["conflicting_labels"].sum())
    )

print("\nNear-duplicate audit saved.")

#----------------------#

