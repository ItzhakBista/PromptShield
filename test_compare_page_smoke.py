"""Synthetic smoke test for the Streamlit page without requiring a browser.

Mocks only UI calls; real Plotly figures and read-only CSV validation still run.
"""
from __future__ import annotations

import importlib
import sys
import types

from test_compare_models_core import _write_fixture


class FakeColumn:
    def metric(self, *args, **kwargs):
        return None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class FakeStreamlit(types.ModuleType):
    def __init__(self):
        super().__init__("streamlit")
        self.plots = []
        self.downloads = []
        self.errors = []

    def columns(self, count, *args, **kwargs):
        return [FakeColumn() for _ in range(count if isinstance(count, int) else len(count))]

    def multiselect(self, name, options, default=None, **kwargs):
        return default if default is not None else options

    def selectbox(self, name, options, index=0, **kwargs):
        return options[index]

    def plotly_chart(self, fig, **kwargs):
        self.plots.append(fig)

    def download_button(self, label, data, file_name, **kwargs):
        assert len(data) > 0 and file_name.endswith(".csv")
        self.downloads.append(file_name)

    def error(self, message):
        self.errors.append(message)

    def __getattr__(self, name):
        if name in {"header", "subheader", "write", "caption", "metric", "info", "divider", "dataframe"}:
            return lambda *args, **kwargs: None
        raise AttributeError(name)


def test_compare_page_renders_all_three_charts_and_exports(tmp_path, monkeypatch):
    _write_fixture(tmp_path)
    # Include synthetic prediction export to exercise optional download.
    (tmp_path / "predictions.csv").write_text("row_id,model\nsynthetic:0,linear_svm\n")
    mock_st = FakeStreamlit()
    monkeypatch.setitem(sys.modules, "streamlit", mock_st)
    sys.modules.pop("compare_models_page", None)
    page = importlib.import_module("compare_models_page")
    page.render_compare_models(tmp_path)
    assert not mock_st.errors
    assert len(mock_st.plots) == 3  # F1 bar, confusion heatmap, PR lines
    assert set(mock_st.downloads) == {
        "metrics.csv", "validation_results.csv", "precision_recall_curves.csv",
        "predictions.csv", "confusion_matrix_linear_svm.csv"
    }
