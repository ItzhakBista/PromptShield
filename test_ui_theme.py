"""Smoke checks for the visual-only dark theme; no Streamlit server required."""
from pathlib import Path
import ast
import tomllib

import plotly.graph_objects as go

from ui_theme import PAGE_META, configure_plotly_theme, theme_css


ROOT = Path(__file__).resolve().parent


def test_streamlit_config_dark_and_contrasting():
    config = tomllib.loads((ROOT / '.streamlit' / 'config.toml').read_text('utf-8'))
    assert config['theme']['base'] == 'dark'
    assert config['theme']['backgroundColor'] != config['theme']['textColor']
    assert config['theme']['sidebar']['backgroundColor'] != config['theme']['textColor']


def test_plotly_template_global_default():
    configure_plotly_theme()
    fig = go.Figure(data=go.Scatter(x=[0, 1], y=[0, 1]))
    assert fig.layout.template.layout.paper_bgcolor == 'rgba(0,0,0,0)'
    assert len(fig.layout.template.layout.colorway) >= 5


def test_all_four_pages_styled_and_code_is_static():
    assert len(PAGE_META) == 4
    css = theme_css()
    for key in ['ps-hero', 'stMetric', 'stSidebar', 'stPlotlyChart']:
        assert key in css
    app_source = (ROOT / 'app.py').read_text('utf-8')
    ast.parse(app_source)
    assert 'render_dashboard_hero(page)' in app_source
    assert 'render_inspect_model_behaviour(ROOT)' in app_source
    assert 'render_compare_models(ROOT)' in app_source
    assert 'render_analyze_prompt(ROOT, DATASET_PATH)' in app_source
