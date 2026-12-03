r"""PromptShield clean-install smoke test for four-page sidebar-button navigation.

Uses Streamlit AppTest to exercise the same navigation buttons as the current
Dark Cybersecurity UI. Read-only: does not click prediction or export controls.

Run from project root in clean venv:
    .\.venv\Scripts\python.exe smoke_dashboard.py
"""
from __future__ import annotations

from pathlib import Path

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

    print("=== STREAMLIT FOUR-PAGE SMOKE TEST: PASS ===")
    print("No classifier was trained, and no Test benchmark was rerun.")


if __name__ == "__main__":
    main()
