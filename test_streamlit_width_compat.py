"""Streamlit 1.67+ compatibility: avoid the deprecated use_container_width keyword.

This is a static regression check, requiring no Streamlit server and no model fit.
"""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent
UI_FILES = (
    "app.py",
    "ui_theme.py",
    "analyze_prompt_page.py",
    "compare_models_page.py",
    "inspect_behaviour_page.py",
)


def test_no_deprecated_streamlit_width_arguments():
    for filename in UI_FILES:
        source = (ROOT / filename).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=filename)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            keywords = {kw.arg: kw.value for kw in node.keywords}
            assert "use_container_width" not in keywords, (filename, node.lineno)
            if "width" in keywords:
                value = keywords["width"]
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    assert value.value in ("stretch", "content"), (filename, node.lineno)


def test_all_replaced_ui_modules_use_stretch_for_full_width():
    for filename in UI_FILES:
        tree = ast.parse((ROOT / filename).read_text(encoding="utf-8"))
        stretch_calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and any(kw.arg == "width" and isinstance(kw.value, ast.Constant)
                    and kw.value.value == "stretch" for kw in node.keywords)
        ]
        assert stretch_calls, f"No full-width Streamlit call found in {filename}"
