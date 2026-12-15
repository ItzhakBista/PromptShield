"""Reject misleading lineage claims from normalized text or changed labels."""
import pandas as pd
import pytest

from verify_upstream_provenance import match_rows, text_sha256


@pytest.fixture
def official():
    return pd.DataFrame({"Index": [7, 21], "prompt": ["Ordinary question.", "Another example."],
                         "human_majority": [0, 1]})


def test_exact_mapping_keeps_official_index_and_label(official):
    rows = [{"row_id": "train:99", "split": "train", "text": "Another example.", "label": 1}]
    match = match_rows(rows, official)[0]
    assert match["upstream_Index"] == 21
    assert match["text_sha256"] == text_sha256("Another example.")
    assert match["recorded_label"] == match["upstream_human_majority"] == 1


def test_normalization_is_not_accepted_as_byte_exact(official):
    rows = [{"row_id": "train:99", "split": "train", "text": "ordinary question.", "label": 0}]
    with pytest.raises(ValueError, match="byte-exact"):
        match_rows(rows, official)


def test_changed_label_is_not_silently_repaired(official):
    rows = [{"row_id": "test:1", "split": "test", "text": "Ordinary question.", "label": 1}]
    with pytest.raises(ValueError, match="human_majority differs"):
        match_rows(rows, official)


def test_duplicate_source_prompts_require_explicit_disambiguation(official):
    duplicated = pd.concat([official, official.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="ambiguous duplicate"):
        match_rows([], duplicated)
