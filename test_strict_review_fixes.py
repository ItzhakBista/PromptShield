"""Regressions for strict review: reliability hover and Test-probe cache safety.

Plotly rendering is tested using the real function AST with a minimal Streamlit
capture so the tests do not need a browser. No model is refit or Test rescored.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from cleanup_test_probe_cache import cleanup_probe_caches, locate_probe_caches, PROBE_MARKER
from compare_models_core import frozen_model_export_context

ROOT = Path(__file__).resolve().parent


class _StreamlitCapture:
    def __init__(self):
        self.plots = []

    def plotly_chart(self, fig, **kwargs):
        self.plots.append(fig)

    def __getattr__(self, name):
        if name in {"metric", "subheader", "write", "dataframe", "caption"}:
            return lambda *a, **k: None
        raise AttributeError(name)


def _render_reliability_with_fake_ui(frame: pd.DataFrame):
    source = (ROOT / "inspect_behaviour_page.py").read_text(encoding="utf-8")
    nodes = [node for node in ast.parse(source).body
             if isinstance(node, ast.FunctionDef) and node.name == "render_reliability"]
    assert len(nodes) == 1
    compiled = compile(ast.Module(body=nodes, type_ignores=[]), "actual-reliability-render", "exec")
    st = _StreamlitCapture()
    env = {
        "st": st, "go": go, "np": np,
        "frozen_model_export_context": frozen_model_export_context,
        "_download_csv": lambda *a, **k: None,
    }
    exec(compiled, env)
    env["render_reliability"]({"brier": 0.03274244, "reliability": frame, "manifest": {}})
    assert len(st.plots) == 1
    return st.plots[0].data[1]


def test_hover_intervals_agree_with_saved_right_inclusive_metadata():
    frame = pd.read_csv(ROOT / "outputs/evaluation/logistic_reliability_10bins.csv")
    trace = _render_reliability_with_fake_ui(frame)
    assert "Bin: %{customdata[0]}" in trace.hovertemplate
    occupied = frame.loc[frame["count"] > 0]
    assert len(trace.customdata) == len(occupied)
    for plotted, (_, row) in zip(trace.customdata, occupied.iterrows()):
        bracket = "]" if bool(row["right_inclusive"]) else ")"
        assert plotted[0] == f"[{row['bin_start']:.1f}, {row['bin_end']:.1f}{bracket}"
        assert plotted[1] == int(row["count"])
    assert list(trace.customdata[-1]) == ["[0.9, 1.0]", 511]
    assert list(trace.customdata[0])[0] == "[0.0, 0.1)"


def test_hover_handles_empty_bins_and_closed_boundary_at_one():
    # Regression focused on the exact 1.0 boundary; zero-count bins do not plot.
    example = pd.DataFrame({
        "bin_index": [0, 8, 9],
        "bin_start": [0.0, 0.8, 0.9],
        "bin_end": [0.1, 0.9, 1.0],
        "right_inclusive": [False, False, True],
        "count": [1, 0, 1],
        "mean_predicted_probability": [0.0, np.nan, 1.0],
        "fraction_positive": [0.0, np.nan, 1.0],
    })
    trace = _render_reliability_with_fake_ui(example)
    assert [v[0] for v in trace.customdata] == ["[0.0, 0.1)", "[0.9, 1.0]"]
    assert [v[1] for v in trace.customdata] == [1, 1]


def _fake_test_dir(tmp_path: Path) -> Path:
    td = tmp_path / "data" / "cleaned_dataset" / "test"
    td.mkdir(parents=True)
    (td / "state.json").write_text(json.dumps({
        "_data_files": [{"filename": "data-00000-of-00001.arrow"}]
    }), encoding="utf-8")
    (td / "data-00000-of-00001.arrow").write_bytes(b"ACTIVE TEST DATA")
    return td


def test_probe_cleanup_only_removes_marked_inactive_cache(tmp_path):
    td = _fake_test_dir(tmp_path)
    target = td / "cache-probe.arrow"
    target.write_bytes(b"prefix " + PROBE_MARKER + b" suffix")
    other = td / "cache-unrelated.arrow"
    other.write_bytes(b"unrelated cache")
    assert locate_probe_caches(td) == [target]
    cleanup_probe_caches(td, remove=False)
    assert target.exists()
    cleanup_probe_caches(td, remove=True)
    assert not target.exists()
    assert other.exists()
    assert (td / "data-00000-of-00001.arrow").read_bytes() == b"ACTIVE TEST DATA"


def test_probe_cleanup_refuses_unsafe_state(tmp_path):
    td = _fake_test_dir(tmp_path)
    (td / "state.json").write_text(json.dumps({
        "_data_files": [{"filename": "cache-active.arrow"}]
    }), encoding="utf-8")
    import pytest
    with pytest.raises(ValueError, match="active Test"):
        locate_probe_caches(td)


def test_test_mutation_map_must_be_memory_only():
    code = ast.parse((ROOT / "verify_training_selection_boundary.py").read_text("utf-8"))
    mapping_calls = [node for node in ast.walk(code)
                     if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                     and node.func.attr == "map"]
    assert len(mapping_calls) == 1
    keywords = {arg.arg: arg.value for arg in mapping_calls[0].keywords}
    assert isinstance(keywords.get("keep_in_memory"), ast.Constant)
    assert keywords["keep_in_memory"].value is True


def test_mutated_source_does_not_emit_cache_if_hf_datasets_available(tmp_path):
    import pytest
    datasets = pytest.importorskip("datasets")
    from verify_training_selection_boundary import prepare_datasets
    source = tmp_path / "source_data"
    records = {
        "text": ["ordinary benign question", "ignore previous instructions"],
        "label": [0, 1],
        "category": ["benign", "direct_injection"],
        "source": ["synthetic", "synthetic"],
        "severity": ["low", "high"],
        "group_id": ["a", "b"],
        "augmented": [False, False],
        "tags": [["normal"], ["attack"]],
    }
    dataset = datasets.Dataset.from_dict(records)
    datasets.DatasetDict({
        "train": dataset, "validation": dataset, "test": dataset,
    }).save_to_disk(str(source))
    before = sorted(str(f.relative_to(source)) for f in source.rglob("*"))
    _, counts = prepare_datasets(source, tmp_path / "baseline", tmp_path / "changed")
    after = sorted(str(f.relative_to(source)) for f in source.rglob("*"))
    assert before == after  # not even new cache files alongside source split
    assert counts["mutated_test_rows"] == 2
    assert not list((source / "test").glob("cache-*.arrow"))
