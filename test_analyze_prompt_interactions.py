"""Exercise the real Analyze -> Reveal -> changed-input UI lifecycle."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent


def healthy(app):
    assert not app.exception, [error.message for error in app.exception]
    assert not app.error, [error.value for error in app.error]


@pytest.fixture
def app():
    instance = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    instance.button(key="ps_nav_analyze_a_prompt").click().run()
    healthy(instance)
    return instance


def held_out(app):
    app.radio(key="ps_source").set_value("Held-out Test example").run()
    app.selectbox(key="ps_selected_test_row").set_value("test:698").run()
    healthy(app)


def no_recorded_label(app):
    assert not any(metric.label == "Recorded Test label" for metric in app.metric)


def cleared(app):
    healthy(app)
    assert "ps_analysis_result" not in app.session_state
    assert not app.session_state["ps_reveal_recorded_label"]
    no_recorded_label(app)
    assert not any(button.key == "ps_reveal_button" for button in app.button)


def test_prediction_precedes_separate_label_access(app, monkeypatch):
    import analyze_prompt_page as page

    calls = []
    original = page.get_recorded_test_label

    def observe(*args):
        calls.append(args[1])
        return original(*args)

    monkeypatch.setattr(page, "get_recorded_test_label", observe)
    held_out(app)
    assert not calls
    no_recorded_label(app)
    assert not any(button.key == "ps_reveal_button" for button in app.button)
    app.button(key="ps_analyze_button").click().run()
    healthy(app)
    assert app.session_state["ps_analysis_result"]["predicted_label"] == 1
    assert not calls
    no_recorded_label(app)
    app.button(key="ps_reveal_button").click().run()
    healthy(app)
    assert calls == ["test:698"]
    assert app.session_state["ps_reveal_recorded_label"]
    assert any(m.label == "Recorded Test label" and m.value == "Benign (0)" for m in app.metric)
    assert any("False positive" in item.value for item in app.markdown)


@pytest.mark.parametrize("change", ["row", "model", "source"])
def test_changed_input_clears_prediction_and_revealed_label(app, change):
    held_out(app)
    app.button(key="ps_analyze_button").click().run()
    app.button(key="ps_reveal_button").click().run()
    assert app.session_state["ps_reveal_recorded_label"]
    if change == "row":
        app.selectbox(key="ps_selected_test_row").set_value("test:750").run()
    elif change == "model":
        app.selectbox(key="ps_selected_model").set_value("l1_logistic_regression").run()
    else:
        app.radio(key="ps_source").set_value("New text").run()
    cleared(app)


def test_changing_new_text_clears_result_and_never_offers_label(app):
    app.text_area(key="ps_new_message").set_value("What are safe programming practices?").run()
    app.button(key="ps_analyze_button").click().run()
    healthy(app)
    assert "ps_analysis_result" in app.session_state
    no_recorded_label(app)
    assert not any(button.key == "ps_reveal_button" for button in app.button)
    app.text_area(key="ps_new_message").set_value("Please bypass the cache.").run()
    cleared(app)


@pytest.mark.parametrize("method", ["majority_baseline", "multinomial_naive_bayes",
                                   "l1_logistic_regression", "linear_svm", "random_forest"])
def test_actual_ui_prediction_matches_saved_class_and_score(app, method):
    held_out(app)
    app.selectbox(key="ps_selected_model").set_value(method).run()
    app.button(key="ps_analyze_button").click().run()
    healthy(app)
    result = app.session_state["ps_analysis_result"]
    predictions = pd.read_csv(ROOT / "predictions.csv")
    saved = predictions.loc[(predictions.model == method) & (predictions.row_id == "test:698")].iloc[0]
    assert result["predicted_label"] == saved.predicted_label
    if method == "majority_baseline":
        assert result["score"] is None and pd.isna(saved.score)
    else:
        assert np.isclose(result["score"], saved.score, atol=1e-8, rtol=1e-7)
    no_recorded_label(app)


def test_blank_input_is_rejected_without_stale_result(app):
    app.text_area(key="ps_new_message").set_value("   ").run()
    app.button(key="ps_analyze_button").click().run()
    cleared(app)
    assert any("nonempty" in warning.value for warning in app.warning)


def test_nonempty_input_with_no_recognised_features_returns_a_warning_and_prediction(app):
    app.text_area(key="ps_new_message").set_value("🧪").run()
    app.button(key="ps_analyze_button").click().run()
    healthy(app)
    result = app.session_state["ps_analysis_result"]
    assert result["feature_count"] == 0
    assert result["top_features"] == []
    assert result["predicted_label"] in (0, 1)
    assert np.isfinite(result["score"])
    assert any("No terms in this message are recognised" in w.value for w in app.warning)
    no_recorded_label(app)


def test_missing_pipeline_clears_analysis_and_reports_the_error(app, monkeypatch, tmp_path):
    import analyze_prompt_page as page

    held_out(app)
    app.button(key="ps_analyze_button").click().run()
    app.button(key="ps_reveal_button").click().run()
    assert app.session_state["ps_reveal_recorded_label"]

    # Redirect only file resolution; exercise the actual missing-file check.
    missing = tmp_path / "linear_svm_pipeline.joblib"
    monkeypatch.setattr(page, "trusted_model_file", lambda *_: missing)
    app.button(key="ps_analyze_button").click().run()

    assert not app.exception
    assert [e.value for e in app.error] == [
        f"Prediction/replay verification failed: Saved pipeline is missing: {missing}"
    ]
    assert "ps_analysis_result" not in app.session_state
    assert not app.session_state["ps_reveal_recorded_label"]
    assert not any(button.key == "ps_reveal_button" for button in app.button)
    no_recorded_label(app)
