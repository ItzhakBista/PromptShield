"""Fast self-tests for the deeper, opt-in Test-boundary replay comparator."""
from copy import deepcopy

import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from verify_training_selection_boundary import (
    compare_fitted_pipelines,
    perturb_frozen_test,
)

TEXTS = ["green summer grass", "open warm summer", "hidden harmful exploit", "secret exploit script"]
LABELS = [0, 0, 1, 1]


def _model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(min_df=1)),
        ("model", MultinomialNB(alpha=0.1)),
    ]).fit(TEXTS, LABELS)


def test_comparator_accepts_identical_fitted_state():
    left = _model()
    compare_fitted_pipelines(left, deepcopy(left), "multinomial_naive_bayes", TEXTS)


def test_comparator_catches_changed_learned_parameters():
    left = _model()
    right = deepcopy(left)
    right.named_steps["model"].feature_log_prob_[0, 0] += 0.2
    with pytest.raises(AssertionError):
        compare_fitted_pipelines(left, right, "multinomial_naive_bayes", TEXTS)


def test_test_record_perturbation_flips_label_without_touching_metadata():
    record = {"text": "security request", "label": 0, "category": "test", "source": "source-x"}
    updated_fields = perturb_frozen_test(record, 5)
    assert updated_fields["label"] == 1
    assert "zzzzheldoutindependenceprobe" in updated_fields["text"]
    assert set(updated_fields) == {"text", "label"}
    assert record["text"] == "security request" and record["label"] == 0
