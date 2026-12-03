"""Targeted smoke tests for native sidebar navigation (no server needed)."""
import ast
from pathlib import Path
from unittest.mock import MagicMock
import sys
import types

from ui_theme import PAGE_META, render_sidebar_navigation, theme_css

ROOT = Path(__file__).resolve().parent


def test_sidebar_uses_native_buttons_not_radio():
    source = (ROOT / 'app.py').read_text('utf-8')
    ast.parse(source)
    assert 'page = render_sidebar_navigation()' in source
    assert 'st.sidebar.radio(' not in source
    assert len(PAGE_META) == 4


def test_active_css_present_and_radio_rules_gone():
    css = theme_css()
    assert 'button[kind="primary"]' in css
    assert '#4A287D' in css
    assert 'radiogroup' not in css
    assert ':focus-visible' in css


def test_navigation_and_callback(monkeypatch):
    mock_st = types.ModuleType('streamlit')
    mock_st.session_state = {}
    mock_st.sidebar = MagicMock()
    monkeypatch.setitem(sys.modules, 'streamlit', mock_st)
    assert render_sidebar_navigation() == 'Data Overview'
    assert mock_st.sidebar.button.call_count == 4
    buttons = mock_st.sidebar.button.call_args_list
    assert [b.kwargs['type'] for b in buttons] == ['primary', 'secondary', 'secondary', 'secondary']
    assert all(b.kwargs['width'] == 'stretch' for b in buttons)
    # Simulate a click on the Compare Models item.
    buttons[2].kwargs['on_click'](*buttons[2].kwargs['args'])
    mock_st.sidebar.button.reset_mock()
    assert render_sidebar_navigation() == 'Compare Models'
    assert [b.kwargs['type'] for b in mock_st.sidebar.button.call_args_list] == ['secondary', 'secondary', 'primary', 'secondary']


def test_existing_radio_selection_migrates(monkeypatch):
    mock_st = types.ModuleType('streamlit')
    mock_st.session_state = {'ps_current_page': 'Inspect Model Behaviour'}
    mock_st.sidebar = MagicMock()
    monkeypatch.setitem(sys.modules, 'streamlit', mock_st)
    assert render_sidebar_navigation() == 'Inspect Model Behaviour'
