"""Metamorphic boundary tests on the REAL frozen PromptShield pipelines.

Runs only on cleaned data and project-owned, SHA-verified model artifacts.
All perturbations are made in memory *after* the cleaned split is frozen.
These tests do not fit classifiers, write artifacts, or rerun Test evaluation.

Run: python -m pytest -q test_data_boundaries.py
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import json
from unittest.mock import patch

import numpy as np
import pytest

from evaluate_frozen_models import score_batch
from portable_paths import trusted_model_file
from verify_project_integrity import (
    check_dataset_and_audit,
    check_manifest_and_pipelines,
    sha256_file,
)

ROOT = Path(__file__).resolve().parent
LEARNED_MODELS = (
    "multinomial_naive_bayes",
    "l1_logistic_regression",
    "linear_svm",
    "random_forest",
)
TEST_ONLY_TOKEN = "zzzzpromptshieldheldoutonlyunseentokenzzzz"


@pytest.fixture(scope="module")
def frozen_context():
    dataset, _ = check_dataset_and_audit(ROOT)
    manifest, pipelines = check_manifest_and_pipelines(
        ROOT, dataset, check_tfidf=True
    )
    # Hash-check the saved file before any Test input is perturbed.
    registry = {entry["model"]: entry for entry in manifest["models"]}
    return dataset, manifest, pipelines, registry


@pytest.mark.parametrize("model_name", LEARNED_MODELS)
def test_unique_test_only_term_never_enters_frozen_vocabulary(
    frozen_context, model_name
):
    """An unseen term appearing ONLY in Test cannot alter Train-fitted TF-IDF."""
    dataset, _, pipelines, _ = frozen_context
    assert all(
        TEST_ONLY_TOKEN not in text for text in dataset["train"]["text"]
    )
    # This mutated record is a COPY, not a persisted dataset write.
    changed_test_row = deepcopy(dataset["test"][0])
    changed_test_row["text"] += " " + TEST_ONLY_TOKEN
    assert TEST_ONLY_TOKEN in changed_test_row["text"]

    vectorizer = pipelines[model_name].named_steps["tfidf"]
    saved_vocab = dict(vectorizer.vocabulary_)
    saved_idf = vectorizer.idf_.copy()

    assert TEST_ONLY_TOKEN not in vectorizer.vocabulary_
    assert vectorizer.transform([TEST_ONLY_TOKEN]).nnz == 0
    vectorizer.transform([changed_test_row["text"]])

    assert vectorizer.vocabulary_ == saved_vocab
    np.testing.assert_array_equal(vectorizer.idf_, saved_idf)


@pytest.mark.parametrize("model_name", LEARNED_MODELS)
def test_test_text_and_labels_cannot_refit_models_or_affect_other_rows(
    frozen_context, model_name
):
    """Change held-out Test text/labels; score unchanged anchor texts in same batch."""
    dataset, manifest, pipelines, registry = frozen_context
    pipe = pipelines[model_name]
    original = [deepcopy(dataset["test"][i]) for i in (0, 1, 2, 3)]
    mutated = deepcopy(original)
    mutated[0]["text"] += " " + TEST_ONLY_TOKEN
    for row in mutated:
        row["label"] = 1 - int(row["label"])

    assert any(
        old["label"] != new["label"]
        for old, new in zip(original, mutated)
    )
    assert original[1]["text"] == mutated[1]["text"]

    ref_path = trusted_model_file(ROOT, registry[model_name]["pipeline_path"])
    digest_before = sha256_file(ref_path)
    vocab_before = dict(pipe.named_steps["tfidf"].vocabulary_)
    idf_before = pipe.named_steps["tfidf"].idf_.copy()
    baseline_texts = [row["text"] for row in original]
    mutated_texts = [row["text"] for row in mutated]

    # Production inference function must not call .fit().
    with patch.object(pipe, "fit", side_effect=AssertionError(
        "Inference must never refit a frozen pipeline"
    )):
        scores_before, preds_before = score_batch(
            model_name, pipe, baseline_texts, 1
        )
        scores_after, preds_after = score_batch(
            model_name, pipe, mutated_texts, 1
        )

    # Row zero was intentionally changed; ONLY other rows must be identical.
    np.testing.assert_array_equal(preds_before[1:], preds_after[1:])
    np.testing.assert_allclose(
        scores_before[1:], scores_after[1:], rtol=0, atol=1e-12
    )
    assert pipe.named_steps["tfidf"].vocabulary_ == vocab_before
    np.testing.assert_array_equal(pipe.named_steps["tfidf"].idf_, idf_before)
    assert sha256_file(ref_path) == digest_before
    assert manifest["default_model"] == "linear_svm"
    assert manifest["test_was_not_used_for_selection"] is True


@pytest.mark.parametrize("model_name", LEARNED_MODELS)
def test_post_freeze_metadata_changes_do_not_change_predictions(
    frozen_context, model_name
):
    """Inference consumes only text, not frozen-split metadata columns."""
    dataset, _, pipelines, _ = frozen_context
    record = deepcopy(dataset["test"][5])
    changed = deepcopy(record)
    updates = {
        "category": "synthetic_altered_category",
        "source": "synthetic_altered_source",
        "severity": "synthetic_altered_severity",
        "group_id": "synthetic_altered_group",
        "tags": ["synthetic_changed_tag"],
        "augmented": not bool(record["augmented"]),
    }
    for key, value in updates.items():
        assert key in record, f"Dataset must contain {key}"
        changed[key] = value

    assert record["text"] == changed["text"]
    assert record["label"] == changed["label"]
    assert all(repr(record[key]) != repr(changed[key]) for key in updates)

    pipe = pipelines[model_name]
    # The real production scorer is restricted to the message text.
    old_scores, old_pred = score_batch(
        model_name, pipe, [record["text"]], 1
    )
    new_scores, new_pred = score_batch(
        model_name, pipe, [changed["text"]], 1
    )
    np.testing.assert_array_equal(old_pred, new_pred)
    np.testing.assert_allclose(old_scores, new_scores, rtol=0, atol=0)


def test_test_labels_do_not_control_majority_baseline(frozen_context):
    dataset, manifest, _, _ = frozen_context
    training_labels = np.asarray(dataset["train"]["label"], dtype=int)
    majority = 1 if (training_labels == 1).sum() > (training_labels == 0).sum() else 0
    test_rows = [deepcopy(dataset["test"][i]) for i in range(3)]
    changed_rows = deepcopy(test_rows)
    for row in changed_rows:
        row["label"] = 1 - int(row["label"])

    scores_a, preds_a = score_batch(
        "majority_baseline", None, [row["text"] for row in test_rows], majority
    )
    scores_b, preds_b = score_batch(
        "majority_baseline", None, [row["text"] for row in changed_rows], majority
    )
    assert scores_a is None and scores_b is None
    np.testing.assert_array_equal(preds_a, preds_b)
    assert manifest["default_model"] == "linear_svm"


def test_real_legacy_manifest_paths_are_safe_and_hash_verified():
    """Real manifest paths resolve on Windows/Linux without editing frozen JSON."""
    manifest = json.loads((ROOT / "selection_manifest.json").read_text("utf-8"))
    for row in manifest["models"]:
        if row["model"] == "majority_baseline":
            assert row["pipeline_path"] is None
            continue
        file = trusted_model_file(ROOT, row["pipeline_path"])
        assert file.is_file()
        assert sha256_file(file) == row["pipeline_sha256"]
