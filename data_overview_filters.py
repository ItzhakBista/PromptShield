"""Read-only, testable filters/aggregations for PromptShield Data Overview.

IMPORTANT: All thresholds and Train-derived bins remain frozen. These functions
filter existing rows for exploratory visualization only, never train a model.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class OverviewFilters:
    splits: tuple[str, ...] = ("train", "validation", "test")
    label: int | None = None
    categories: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()
    severities: tuple[str, ...] = ()
    augmented: str | None = None
    hard_negative_only: bool = False
    tags: tuple[str, ...] = ()
    text_contains: str = ""


def apply_overview_filters(frame: pd.DataFrame, filters: OverviewFilters) -> pd.DataFrame:
    """Apply AND between fields and OR within each multiselect field.

    An empty split selection intentionally means NO rows, whereas empty metadata
    selections mean no restriction on that field. Original frame is unchanged.
    """
    mask = frame["split"].isin(filters.splits)
    if filters.label is not None:
        if filters.label not in (0, 1):
            raise ValueError("Label filter must be 0, 1 or None")
        mask &= frame["label"].eq(filters.label)
    for name, selected in (
        ("category", filters.categories),
        ("source", filters.sources),
        ("severity", filters.severities),
    ):
        if selected:
            mask &= frame[name].isin(selected)
    if filters.augmented is not None:
        mask &= frame["augmented"].eq(filters.augmented)
    if filters.hard_negative_only:
        mask &= frame["is_hard_negative"].eq(True)
    if filters.tags:
        wanted = set(filters.tags)
        mask &= frame["tags"].fillna("").map(
            lambda raw: bool(wanted.intersection(
                part.strip() for part in str(raw).split(",") if part.strip()
            ))
        )
    if filters.text_contains.strip():
        mask &= frame["text"].str.contains(
            filters.text_contains.strip(), case=False, regex=False, na=False
        )
    return frame.loc[mask].copy()


def summarize_distributions(
    filtered: pd.DataFrame, full_corpus: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return class, length, and category tables using filtered denominators.

    The category vocabulary is chosen from the original Train split, not from
    Test or the filtered selection. Fixed length bins come from original Train.
    An empty selection yields empty tables without dividing by zero.
    """
    class_counts = (
        filtered.groupby(["split", "label_name"], observed=True)
        .size().reset_index(name="messages")
    )
    length_counts = (
        filtered.groupby(["split", "length_band"], observed=True)
        .size().reset_index(name="messages")
    )
    length_counts["share_percent"] = (
        length_counts["messages"]
        / length_counts.groupby("split")["messages"].transform("sum") * 100
    )

    top_categories = (
        full_corpus.loc[full_corpus["split"].eq("train"), "category"]
        .value_counts().head(8).index.tolist()
    )
    category_frame = filtered[["split", "category"]].copy()
    category_frame["category_group"] = category_frame["category"].where(
        category_frame["category"].isin(top_categories), "Other"
    )
    category_counts = (
        category_frame.groupby(["split", "category_group"], observed=True)
        .size().reset_index(name="messages")
    )
    category_counts["share_percent"] = (
        category_counts["messages"]
        / category_counts.groupby("split")["messages"].transform("sum") * 100
    )
    return class_counts, length_counts, category_counts
