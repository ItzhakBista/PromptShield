"""Navigation alignment regression tests for PromptShield."""
import sys
import types
from unittest.mock import MagicMock

from ui_theme import PAGE_META, render_sidebar_navigation, theme_css


def test_navigation_labels_start_without_inline_unicode_symbols(monkeypatch):
    mock_st = types.ModuleType("streamlit")
    mock_st.session_state = {}
    mock_st.sidebar = MagicMock()
    monkeypatch.setitem(sys.modules, "streamlit", mock_st)

    assert render_sidebar_navigation() == "Data Overview"
    buttons = mock_st.sidebar.button.call_args_list
    assert [call.args[0] for call in buttons] == list(PAGE_META)
    assert [call.kwargs["type"] for call in buttons] == [
        "primary", "secondary", "secondary", "secondary"
    ]
    assert all(call.kwargs["width"] == "stretch" for call in buttons)

    # Changing selection must preserve route and active styling.
    buttons[2].kwargs["on_click"](*buttons[2].kwargs["args"])
    mock_st.sidebar.button.reset_mock()
    assert render_sidebar_navigation() == "Compare Models"
    assert [call.kwargs["type"] for call in mock_st.sidebar.button.call_args_list] == [
        "secondary", "secondary", "primary", "secondary"
    ]


def test_menu_text_and_icon_slots_are_left_aligned():
    """Test the CURRENT fixed-anchor navigation contract, not v2 CSS literals."""
    css = theme_css()
    assert 'inset: 0 10px 0 54px !important' in css
    assert 'justify-content: flex-start !important' in css
    assert 'text-align: left !important' in css
    assert 'left: 17px !important' in css
    assert 'width: 22px !important' in css
    assert '[class*="st-key-ps_nav_"] button::before' in css
    assert 'button p::before { content: none !important; }' in css
    for page in PAGE_META:
        key = f"ps_nav_{page.lower().replace(' ', '_')}"
        assert f".st-key-{key} button::before" in css


def test_preserves_previous_selected_page(monkeypatch):
    mock_st = types.ModuleType("streamlit")
    mock_st.session_state = {"ps_current_page": "Inspect Model Behaviour"}
    mock_st.sidebar = MagicMock()
    monkeypatch.setitem(sys.modules, "streamlit", mock_st)

    assert render_sidebar_navigation() == "Inspect Model Behaviour"
