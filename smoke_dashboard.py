r"""PromptShield clean-install smoke test for four-page sidebar-button navigation.

Uses Streamlit AppTest to exercise the same navigation buttons as the current
Dark Cybersecurity UI and verify the downloaded diagnostic CSVs.

Run from project root in clean venv:
    .\.venv\Scripts\python.exe smoke_dashboard.py
"""
from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent
PAGES = (
    "Data Overview",
    "Analyze a Prompt",
    "Compare Models",
    "Inspect Model Behaviour",
)


def navigation_key(page: str) -> str:
    """Match the stable Streamlit widget key in ui_theme.py."""
    return f"ps_nav_{page.lower().replace(' ', '_')}"


def assert_no_app_errors(at: AppTest, page: str) -> None:
    errors = [str(e.message) for e in at.exception]
    errors.extend(str(e.message) for e in at.error)
    if errors:
        raise AssertionError(f"{page} failed:\n" + "\n".join(errors))


def check_navigation_buttons(at: AppTest) -> None:
    """Ensure all four actual navigation tiles were rendered."""
    actual_keys = {item.key for item in at.sidebar.button}
    missing = {navigation_key(page) for page in PAGES} - actual_keys
    if missing:
        raise AssertionError(
            f"Missing sidebar navigation button(s): {sorted(missing)}. "
            "The current theme should use st.sidebar.button, not a radio."
        )


def click_nav_button(at: AppTest, page: str) -> AppTest:
    desired_key = navigation_key(page)
    matches = [button for button in at.sidebar.button if button.key == desired_key]
    if len(matches) != 1:
        raise AssertionError(
            f"Expected exactly one sidebar button for {page!r}, got {len(matches)}"
        )
    return matches[0].click().run()


def check_diagnostic_exports(at: AppTest) -> None:
    """Inspect the actual diagnostic downloads with the group filter enabled."""
    at.selectbox(key="ps_behaviour_group_by").set_value("source")
    with patch.object(st, "download_button", wraps=st.download_button) as downloads:
        at.checkbox(key="ps_behaviour_show_small").uncheck().run()
    assert_no_app_errors(at, "Filtered error groups")

    csvs = {
        call.kwargs["key"]: pd.read_csv(BytesIO(call.kwargs["data"]))
        for call in downloads.call_args_list
    }
    exported = csvs["ps_behaviour_download_error_groups"]
    [displayed] = [item.value for item in at.dataframe if "small_group_n_under_20" in item.value.columns]
    pd.testing.assert_frame_equal(exported[displayed.columns], displayed.reset_index(drop=True))
    assert exported["group_by"].eq("source").all()
    assert exported["min_group_size"].eq(20).all()
    assert exported["n"].ge(20).all()
    print("[PASS] Filtered error-group CSV matches the displayed table")

    manifest = json.loads((ROOT / "selection_manifest.json").read_text(encoding="utf-8"))
    default = manifest["default_model"]
    logistic = "l1_logistic_regression"
    expected = {
        "threshold": ("validation", logistic),
        "sparsity": ("validation", logistic),
        "ngram": ("validation", logistic),
        "reliability": ("test", logistic),
        "error_groups": ("test", default),
        "top_errors": ("test", default),
    }
    for key, (split, model) in expected.items():
        table = csvs[f"ps_behaviour_download_{key}"]
        context = {
            "split": split, "model": model, "positive_label": 1, "negative_label": 0,
            "positive_label_meaning": "attack-labelled", "negative_label_meaning": "benign-labelled",
        }
        assert all(set(table[column]) == {value} for column, value in context.items()), key

    versions = {entry["model"]: entry["pipeline_sha256"] for entry in manifest["models"]}
    for key in ("threshold", "reliability", "error_groups", "top_errors"):
        hashes = csvs[f"ps_behaviour_download_{key}"]["pipeline_sha256"]
        version = versions[expected[key][1]]
        assert hashes.astype("string").fillna("").eq(version or "").all(), key

    sparsity = csvs["ps_behaviour_download_sparsity"]
    assert set(sparsity["representation"]) == {"word_unigrams"}
    assert sparsity["C"].nunique() >= 5
    ngram = csvs["ps_behaviour_download_ngram"].set_index("representation")
    experiments = ROOT / "outputs" / "experiments"
    if (experiments / "logistic_ngram_comparison_grid_selected.csv").is_file():
        grid_metadata = experiments / "logistic_ngram_grid_selection_metadata.json"
        meta = json.loads(grid_metadata.read_text(encoding="utf-8"))
        assert set(ngram["selection_protocol"]) == {"independent_validation_grid"}
        assert ngram.loc["word_unigrams", "pipeline_sha256"] == meta["original_frozen_logistic_pipeline_sha256"]
        assert ngram.loc["word_unigrams_and_bigrams", "pipeline_sha256"] == meta["experimental_bigram_pipeline_sha256"]
    else:
        assert set(ngram["selection_protocol"]) == {"fixed_C_comparison"}
        assert ngram["pipeline_sha256"].isna().all()
    print("[PASS] Diagnostic CSVs identify their split, labels and model or experiment")


def main() -> None:
    app_path = ROOT / "app.py"
    if not app_path.is_file():
        raise FileNotFoundError(app_path)

    at = AppTest.from_file(str(app_path), default_timeout=120).run()
    assert_no_app_errors(at, "initial page")
    check_navigation_buttons(at)

    for page in PAGES:
        at = click_nav_button(at, page)
        assert_no_app_errors(at, page)
        selected = at.session_state["ps_selected_page"]
        if selected != page:
            raise AssertionError(
                f"Navigation failed: selected {selected!r} instead of {page!r}"
            )
        check_navigation_buttons(at)
        print(f"[PASS] Streamlit page: {page}")

    check_diagnostic_exports(at)
    print("=== STREAMLIT FOUR-PAGE SMOKE TEST: PASS ===")
    print("No classifier was trained, and no Test benchmark was rerun.")


if __name__ == "__main__":
    main()
