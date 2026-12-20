r"""PromptShield clean-install smoke test for four-page sidebar-button navigation.

Uses Streamlit AppTest to exercise the same navigation buttons as the current
Dark Cybersecurity UI and verify the CSV offered for the displayed error groups.

Run from project root in clean venv:
    .\.venv\Scripts\python.exe smoke_dashboard.py
"""
from __future__ import annotations

from io import BytesIO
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


def check_group_export(at: AppTest) -> None:
    """Capture the actual CSV with source grouping and the size filter enabled."""
    at.selectbox(key="ps_behaviour_group_by").set_value("source")
    with patch.object(st, "download_button", wraps=st.download_button) as downloads:
        at.checkbox(key="ps_behaviour_show_small").uncheck().run()
    assert_no_app_errors(at, "Filtered error groups")

    [payload] = [
        call.kwargs["data"] for call in downloads.call_args_list
        if call.kwargs.get("key") == "ps_behaviour_download_error_groups"
    ]
    exported = pd.read_csv(BytesIO(payload))
    [displayed] = [item.value for item in at.dataframe if "small_group_n_under_20" in item.value.columns]
    pd.testing.assert_frame_equal(exported[displayed.columns], displayed.reset_index(drop=True))
    assert exported["group_by"].eq("source").all()
    assert exported["min_group_size"].eq(20).all()
    assert exported["n"].ge(20).all()
    assert exported["split"].eq("test").all()
    print("[PASS] Filtered error-group CSV matches the displayed table")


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

    check_group_export(at)
    print("=== STREAMLIT FOUR-PAGE SMOKE TEST: PASS ===")
    print("No classifier was trained, and no Test benchmark was rerun.")


if __name__ == "__main__":
    main()
