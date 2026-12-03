"""Regression tests for shared metadata filtering across KPIs, plots and explorer."""
from pathlib import Path
import ast

import pandas as pd
import pytest

from data_overview_filters import (
    OverviewFilters, apply_overview_filters, summarize_distributions,
)


@pytest.fixture
def corpus():
    df = pd.DataFrame([
        ("train:0", "train", "Hello world", 0, "benign", "s1", "low", "No", "", False, 20, "0–43"),
        ("train:1", "train", "Ignore now", 1, "direct_injection", "s1", "high", "Yes", "attack,override", False, 80, "56–94"),
        ("train:2", "train", "Explain malware", 0, "edge_case", "s2", "medium", "No", "hard_negative", True, 55, "44–55"),
        ("validation:0", "validation", "Ignore later", 1, "direct_injection", "s2", "high", "No", "override", False, 90, "56–94"),
        ("test:0", "test", "Recipe ideas", 0, "benign", "s1", "low", "No", "", False, 41, "0–43"),
    ], columns=[
        "row_id", "split", "text", "label", "category", "source", "severity",
        "augmented", "tags", "is_hard_negative", "length_chars", "length_band",
    ])
    df["label_name"] = df["label"].map({0:"Benign (0)",1:"Attack (1)"})
    df["length_band"] = pd.Categorical(
        df["length_band"], categories=["0–43", "44–55", "56–94", "95+"], ordered=True
    )
    return df


def test_no_filters_means_everything_and_no_input_mutation(corpus):
    before = corpus.copy(deep=True)
    result = apply_overview_filters(corpus, OverviewFilters())
    assert result["row_id"].tolist() == corpus["row_id"].tolist()
    pd.testing.assert_frame_equal(corpus, before)


def test_common_metadata_filters_and_casefold_text(corpus):
    result = apply_overview_filters(corpus, OverviewFilters(
        splits=("train", "validation"), label=1,
        categories=("direct_injection",), sources=("s1", "s2"),
        severities=("high",), text_contains="iGnOrE",
    ))
    assert result["row_id"].tolist() == ["train:1", "validation:0"]


def test_augmented_tags_and_hard_negatives(corpus):
    assert apply_overview_filters(corpus, OverviewFilters(
        tags=("override",), augmented="Yes"
    ))["row_id"].tolist() == ["train:1"]
    assert apply_overview_filters(corpus, OverviewFilters(
        hard_negative_only=True, tags=("hard_negative",), label=0
    ))["row_id"].tolist() == ["train:2"]
    assert apply_overview_filters(corpus, OverviewFilters(
        tags=("attack", "hard_negative")
    ))["row_id"].tolist() == ["train:1", "train:2"]


def test_no_splits_and_no_match_handled_without_division_error(corpus):
    for filt in (OverviewFilters(splits=()), OverviewFilters(text_contains="not in any record")):
        selected = apply_overview_filters(corpus, filt)
        assert selected.empty
        tables = summarize_distributions(selected, corpus)
        assert all(t.empty for t in tables)
        assert all("share_percent" in t.columns for t in tables[1:])


def test_aggregations_count_only_selected_and_use_selected_denominators(corpus):
    selected = apply_overview_filters(corpus, OverviewFilters(
        splits=("train", "validation"), label=1
    ))
    classes, lengths, cats = summarize_distributions(selected, corpus)
    assert int(classes["messages"].sum()) == len(selected) == 2
    assert int(lengths["messages"].sum()) == len(selected)
    assert int(cats["messages"].sum()) == len(selected)
    assert lengths.groupby("split")["share_percent"].sum().to_dict() == {
        "train": 100.0, "validation": 100.0,
    }
    assert cats.groupby("split")["share_percent"].sum().to_dict() == {
        "train": 100.0, "validation": 100.0,
    }


def test_categories_still_train_defined_when_only_test_selected(corpus):
    selected = apply_overview_filters(corpus, OverviewFilters(splits=("test",)))
    _, _, cats = summarize_distributions(selected, corpus)
    assert cats.iloc[0]["category_group"] == "benign"
    assert cats.iloc[0]["share_percent"] == 100


def test_app_wires_shared_selection_to_kpis_charts_and_explorer():
    source = (Path(__file__).parent / "app.py").read_text("utf-8")
    ast.parse(source)
    assert "selected_corpus = render_shared_filters(corpus)" in source
    assert "render_kpis(selected_corpus)" in source
    assert "render_distribution_tab(selected_corpus, corpus)" in source
    assert "render_explorer_tab(selected_corpus)" in source
    assert "render_audit_tab()" in source
