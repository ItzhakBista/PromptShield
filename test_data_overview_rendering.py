"""UI-facing smoke tests with actual Plotly charts; Streamlit need not be installed."""
from __future__ import annotations

import ast
from pathlib import Path

import plotly.express as px

from data_overview_filters import (
    OverviewFilters, apply_overview_filters, summarize_distributions,
)
from test_data_overview_filters import corpus as corpus_fixture


class FakeSt:
    def __init__(self):
        self.plots = []
        self.captions = []
        self.infos = []
        self.metrics = []
        self.preview = []
        self.codes = []

    def plotly_chart(self, fig, **kwargs):
        self.plots.append(fig)

    def caption(self, value, *a, **k):
        self.captions.append(value)

    def info(self, value, *a, **k):
        self.infos.append(value)

    def metric(self, label, value, *a, **k):
        self.metrics.append((label, value))

    def dataframe(self, frame, **kwargs):
        self.preview.append(frame)

    def columns(self, n):
        return [self for _ in range(n)]

    def selectbox(self, title, options, **kwargs):
        return options[0]

    def code(self, value, **kwargs):
        self.codes.append(value)

    def __getattr__(self, attr):
        if attr in {"subheader", "write", "markdown"}:
            return lambda *args, **kwargs: None
        raise AttributeError(attr)


def load_ui_functions(fake):
    """Extract only the 3 render functions; avoid executing app entry point."""
    source = (Path(__file__).parent / "app.py").read_text("utf-8")
    tree = ast.parse(source)
    wanted = {"render_kpis", "render_distribution_tab", "render_explorer_tab"}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    assert {n.name for n in nodes} == wanted
    code = compile(ast.Module(body=nodes, type_ignores=[]), "app-ui-only", "exec")
    env = {
        "st": fake,
        "px": px,
        "summarize_distributions": summarize_distributions,
        "LABEL_NAMES": {0: "Benign (0)", 1: "Attack (1)"},
        "SPLITS": ["train", "validation", "test"],
        "LENGTH_LABELS": ["0–43", "44–55", "56–94", "95+"],
        "GREEN": "#46DAB0", "RED": "#FF748B",
    }
    exec(code, env)
    return env


def synthetic_corpus():
    return corpus_fixture.__wrapped__()


def test_selected_subset_is_used_by_all_three_charts_and_kpis():
    corpus = synthetic_corpus()
    selected = apply_overview_filters(corpus, OverviewFilters(
        label=1, splits=("train", "validation")
    ))
    fake = FakeSt()
    env = load_ui_functions(fake)
    env["render_kpis"](selected)
    env["render_distribution_tab"](selected, corpus)
    assert fake.metrics == [
        ("Selected messages", "2"), ("Attack-labelled (1)", "2"),
        ("Benign-labelled (0)", "0"), ("Attack share", "100.0%")
    ]
    assert len(fake.plots) == 3
    class_plot = fake.plots[0]
    assert sum(sum(trace.y) for trace in class_plot.data) == 2
    length_plot = fake.plots[1]
    assert sum(sum(trace.y) for trace in length_plot.data) == 200  # 100% each split
    cat_plot = fake.plots[2]
    assert sum(sum(trace.y) for trace in cat_plot.data) == 200


def test_explorer_renders_selected_message_as_inert_code():
    corpus = synthetic_corpus()
    selected = apply_overview_filters(corpus, OverviewFilters(
        text_contains="ignore"
    ))
    fake = FakeSt()
    env = load_ui_functions(fake)
    env["render_explorer_tab"](selected)
    assert len(fake.preview) == 1
    assert len(fake.codes) == 1
    assert fake.codes[0] in ["Ignore now", "Ignore later"]


def test_empty_filtered_subset_keeps_kpis_safe_and_skips_charts_and_explorer():
    corpus = synthetic_corpus()
    selected = apply_overview_filters(corpus, OverviewFilters(splits=()))
    fake = FakeSt()
    env = load_ui_functions(fake)
    env["render_kpis"](selected)
    env["render_distribution_tab"](selected, corpus)
    env["render_explorer_tab"](selected)
    assert fake.metrics[-1] == ("Attack share", "N/A")
    assert not fake.plots
    assert not fake.preview
    assert len(fake.infos) == 2
