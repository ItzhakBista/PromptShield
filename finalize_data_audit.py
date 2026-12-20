"""PromptShield: finish the reviewed duplicate audit and freeze clean data splits.

Run from the PromptShield project root after review_near_duplicates.py:
    python finalize_data_audit.py

The reviewed policy links all 70 flagged pairs as *related examples* for
partition isolation, NOT necessarily identical strings or confirmed attacks.
"""

from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import unicodedata

import pandas as pd
from datasets import Dataset, DatasetDict
from source_dataset import load_pinned_source

DATASET_ID = "neuralchemy/Prompt-injection-dataset"
REVISION = "d7aaffe490e8704feba3c0444f5826a9ed1d3552"
AUDIT_DIR = Path("outputs/audit")
ASSESSMENTS_PATH = Path("near_duplicate_assessments.csv")
CLEAN_DIR = Path("data/cleaned_dataset")
SPLITS = ("train", "validation", "test")
PRIORITY = {"train": 0, "validation": 1, "test": 2}
EXPECTED_PAIR_FINGERPRINT = (
    "7f29ebacced6761ab281f053c3eedd9a7099f8c756f2c724bd1805c23aa5bd9c"
)


def normalize_text(value):
    if not isinstance(value, str):
        return ""
    value = unicodedata.normalize("NFKC", value)
    return " ".join(value.casefold().split())


def pair_key(a, b):
    return "|".join(sorted((str(a), str(b))))


class UnionFind:
    def __init__(self, keys):
        self.parent = {key: key for key in keys}

    def find(self, key):
        parent = self.parent[key]
        if parent != key:
            self.parent[key] = self.find(parent)
        return self.parent[key]

    def union(self, a, b):
        root_a, root_b = self.find(a), self.find(b)
        if root_a != root_b:
            self.parent[root_b] = root_a


def link_same_key(rows, field, uf):
    first_by_value = {}
    for row in rows:
        value = row[field]
        if value is None or value == "":
            continue
        if value in first_by_value:
            uf.union(first_by_value[value], row["row_id"])
        else:
            first_by_value[value] = row["row_id"]


def load_reviewed_pairs():
    """Keep the manually reviewed pair identities and record our policy."""
    candidates_path = AUDIT_DIR / "near_duplicates.csv"
    review_path = AUDIT_DIR / "near_duplicate_decisions.csv"
    if not candidates_path.exists() or not review_path.exists():
        raise FileNotFoundError(
            "Run the previous duplicate-audit and review scripts first: "
            "near_duplicates.csv and near_duplicate_decisions.csv are required."
        )

    candidates = pd.read_csv(candidates_path, keep_default_na=False)
    review = pd.read_csv(review_path, keep_default_na=False)
    required = {"row_id_1", "row_id_2"}
    if not required.issubset(candidates.columns) or not required.issubset(review.columns):
        raise ValueError("The pair files must contain row_id_1 and row_id_2.")

    candidate_keys = [pair_key(a, b) for a, b in zip(
        candidates["row_id_1"], candidates["row_id_2"]
    )]
    digest = hashlib.sha256("\n".join(sorted(candidate_keys)).encode()).hexdigest()
    if len(candidate_keys) != 70 or len(set(candidate_keys)) != 70:
        raise ValueError("Expected 70 unique candidate pairs from the reviewed audit.")
    if digest != EXPECTED_PAIR_FINGERPRINT:
        raise ValueError("Candidate pairs differ from the 70 reviewed examples; review again.")

    review_keys = [pair_key(a, b) for a, b in zip(
        review["row_id_1"], review["row_id_2"]
    )]
    if len(review_keys) != 70 or set(review_keys) != set(candidate_keys):
        raise ValueError("Review decisions do not match the candidate pairs.")

    # Keep the reviewed relationship separate from the split-isolation decision.
    assessment_keys = ["pair_id", "row_id_1", "row_id_2"]
    assessments = pd.read_csv(ASSESSMENTS_PATH, keep_default_na=False)
    if len(assessments) != len(review):
        raise ValueError("Expected one manual assessment for each candidate pair.")
    review = review.drop(columns=["relationship", "notes"], errors="ignore").merge(
        assessments[assessment_keys + ["relationship", "notes"]],
        on=assessment_keys, how="left", validate="one_to_one",
    )
    if not review["relationship"].isin({"close_variant", "shared_template"}).all():
        raise ValueError("Each candidate pair must have a matching reviewed relationship.")
    if not review["notes"].fillna("").str.strip().ne("").all():
        raise ValueError("Each candidate pair must have an evidence note.")

    # Both kinds of related text are linked under the frozen leakage policy.
    review["decision"] = "link"
    review.to_csv(review_path, index=False, encoding="utf-8-sig")
    return review


def main():
    if CLEAN_DIR.exists():
        raise FileExistsError(
            f"{CLEAN_DIR} already exists. Back it up or remove it before regenerating."
        )
    raw = load_pinned_source()

    rows = []
    for split in SPLITS:
        for i, original in enumerate(raw[split]):
            row = dict(original)
            row["row_id"] = f"{split}:{i}"
            row["original_split"] = split
            row["normalized_key"] = normalize_text(row["text"])
            if not row["normalized_key"] or row["label"] not in (0, 1):
                raise ValueError(f"Invalid text or label in {row['row_id']}")
            rows.append(row)

    ids = {row["row_id"] for row in rows}
    uf = UnionFind(ids)
    link_same_key(rows, "group_id", uf)
    link_same_key(rows, "normalized_key", uf)

    review = load_reviewed_pairs()
    for _, pair in review.iterrows():
        a, b = pair["row_id_1"], pair["row_id_2"]
        if a not in ids or b not in ids:
            raise ValueError(f"Unknown row ID in reviewed pair: {a}, {b}")
        uf.union(a, b)

    # Normalized-exact matches with contradictory labels are quarantined.
    labels_by_norm = defaultdict(set)
    for row in rows:
        labels_by_norm[row["normalized_key"]].add(row["label"])
    conflict_keys = {k for k, labels in labels_by_norm.items() if len(labels) > 1}

    components = defaultdict(list)
    for row in rows:
        components[uf.find(row["row_id"])].append(row)

    component_info = {}
    for members in components.values():
        component_id = min(m["row_id"] for m in members)
        winning_split = max((m["original_split"] for m in members),
                            key=lambda s: PRIORITY[s])
        for member in members:
            component_info[member["row_id"]] = (component_id, winning_split)

    # Decide which records to keep in original source order.
    seen_normalized = set()
    cleaned_rows = {split: [] for split in SPLITS}
    manifest = []
    for row in rows:
        split = row["original_split"]
        component_id, winning_split = component_info[row["row_id"]]
        dedup_key = (split, row["normalized_key"])

        if row["normalized_key"] in conflict_keys:
            reason = "quarantine_conflicting_normalized_labels"
        elif split != winning_split:
            reason = "linked_to_higher_priority_split"
        elif dedup_key in seen_normalized:
            reason = "duplicate_normalized_same_label"
        else:
            reason = "kept"
            seen_normalized.add(dedup_key)
            cleaned_rows[split].append({
                key: value for key, value in row.items()
                if key not in ("original_split", "normalized_key")
            })

        manifest.append({
            "row_id": row["row_id"],
            "original_split": split,
            "final_split": split if reason == "kept" else "excluded",
            "label": row["label"],
            "component_id": component_id,
            "decision": reason,
        })

    # Verify the cleaned data and every reviewed relationship.
    kept = {item["row_id"]: item for split in SPLITS for item in cleaned_rows[split]}
    kept_splits = {row_id: row_id.split(":")[0] for row_id in kept}
    assert len(kept) + sum(m["decision"] != "kept" for m in manifest) == len(rows)

    for _, pair in review.iterrows():
        a, b = pair["row_id_1"], pair["row_id_2"]
        if a in kept and b in kept:
            assert kept_splits[a] == kept_splits[b], (a, b)

    for field, normalizer in [
        ("group_id", lambda r: r["group_id"]),
        ("text", lambda r: normalize_text(r["text"])),
    ]:
        split_by_key = {}
        for row in kept.values():
            key = normalizer(row)
            if key is None or key == "":
                continue
            split = kept_splits[row["row_id"]]
            if key in split_by_key:
                assert split_by_key[key] == split, f"Cross-split {field} leak: {key}"
            split_by_key[key] = split

    for split in SPLITS:
        labels = {row["label"] for row in cleaned_rows[split]}
        assert labels == {0, 1}, f"Split {split} no longer contains both classes"
        normalized = [normalize_text(row["text"]) for row in cleaned_rows[split]]
        assert len(normalized) == len(set(normalized)), f"Duplicates remain in {split}"

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_df = pd.DataFrame(manifest)
    manifest_df.to_csv(AUDIT_DIR / "split_manifest.csv", index=False)

    # Reproducible per-split audit summary, including the class distributions.
    audit = []
    for split in SPLITS:
        before = [r for r in rows if r["original_split"] == split]
        after = cleaned_rows[split]
        before_counts = Counter(r["label"] for r in before)
        after_counts = Counter(r["label"] for r in after)
        audit.append({
            "split": split,
            "before_total": len(before),
            "before_benign": before_counts[0],
            "before_attack": before_counts[1],
            "after_total": len(after),
            "after_benign": after_counts[0],
            "after_attack": after_counts[1],
            "excluded": len(before) - len(after),
        })
    audit_df = pd.DataFrame(audit)
    audit_df.to_csv("data_audit.csv", index=False)

    # Write the artifact the model-training stage will load.
    CLEAN_DIR.parent.mkdir(parents=True, exist_ok=True)
    saved = DatasetDict({
        split: Dataset.from_list(cleaned_rows[split]) for split in SPLITS
    })
    saved.save_to_disk(str(CLEAN_DIR))

    print("\n=== FINAL DATA AUDIT ===")
    print(audit_df.to_string(index=False))
    print("\nRemoval reasons:")
    print(manifest_df[manifest_df["decision"] != "kept"]["decision"].value_counts())
    print(f"\nFinal total: {sum(len(v) for v in cleaned_rows.values())}")
    print("All cross-split and normalized-duplicate checks passed.")
    print("Saved data_audit.csv, outputs/audit/split_manifest.csv")
    print("Saved clean dataset to", CLEAN_DIR)


if __name__ == "__main__":
    main()
