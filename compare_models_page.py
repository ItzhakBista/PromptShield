"""PromptShield — Compare Models Streamlit page (read-only frozen Test report).

Only reads selection_manifest.json, validation_results.csv, metrics.csv, and
precision_recall_curves.csv. Never loads a pipeline, trains, or retunes on Test.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from compare_models_core import (
    MODEL_ORDER, MODEL_TITLES, LEARNED_MODELS,
    confusion_table, frozen_model_export_context, load_compare_artifacts,
)


def percent_or_na(value: object) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value) * 100:.2f}%"


def build_display_table(test: pd.DataFrame) -> pd.DataFrame:
    """Presentation only: source CSVs retain full-precision numeric values."""
    frame = test.set_index("model").loc[list(MODEL_ORDER)].reset_index()
    out = pd.DataFrame({
        "Model": frame["model"].map(MODEL_TITLES),
        "Configuration": frame["configuration"],
        "Default": frame["is_frozen_default"].map(
            lambda x: "Yes" if str(x).lower() == "true" else "No"
        ),
        "Test n": frame["n"].astype(int),
        "Benign (0)": frame["support_benign_0"].astype(int),
        "Attack (1)": frame["support_attack_1"].astype(int),
        "Validation F1": frame["validation_f1"].map(percent_or_na),
        "Validation FPR": frame["validation_false_positive_rate"].map(percent_or_na),
        "Test Accuracy": frame["accuracy"].map(percent_or_na),
        "Test Precision": frame["precision"].map(percent_or_na),
        "Test Recall": frame["recall"].map(percent_or_na),
        "Test F1": frame["f1"].map(percent_or_na),
        "Test FPR": frame["false_positive_rate"].map(percent_or_na),
        "Test AP": frame["average_precision"].map(percent_or_na),
        "Batch median (ms)": frame["prediction_time_batch_median_ms"].map(
            lambda v: f"{float(v):.3f}"
        ),
    })
    return out


def render_confusion_matrix(row: pd.Series, name: str) -> None:
    """Correct axes: recorded label rows; predicted label columns."""
    values = [[int(row["tn"]), int(row["fp"])],
              [int(row["fn"]), int(row["tp"])]]
    cell_names = [["TN", "FP"], ["FN", "TP"]]
    fig = go.Figure(data=go.Heatmap(
        z=values,
        x=["Predicted Benign (0)", "Predicted Attack (1)"],
        y=["Recorded Benign (0)", "Recorded Attack (1)"],
        colorscale="Blues",
        showscale=False,
        hovertemplate="%{y}<br>%{x}<br>Count: %{z}<extra></extra>",
    ))
    for i in range(2):
        for j in range(2):
            fig.add_annotation(
                x=j, y=i,
                text=f"{cell_names[i][j]}<br><b>{values[i][j]:,}</b>",
                font={"size": 17},
                showarrow=False,
            )
    fig.update_layout(
        title=f"{MODEL_TITLES[name]} — Test confusion matrix",
        height=375,
        margin={"l": 12, "r": 12, "t": 55, "b": 25},
    )
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, width="stretch")
    st.caption("Rows = recorded labels; columns = predicted labels. FP means a false alert; FN means a missed attack label.")


def render_pr_curves(pr: pd.DataFrame, test: pd.DataFrame) -> None:
    st.subheader("Precision–Recall curves (Test)")
    st.caption(
        "Each point represents a threshold on the saved class-1 ranking score. "
        "SVM uses oriented signed margins; other learned models use uncalibrated "
        "class-1 probability estimates. Scores are not comparable in magnitude. "
        "AP is average_precision_score, not trapezoidal area."
    )
    options = list(LEARNED_MODELS)
    selected = st.multiselect(
        "Show model curves",
        options,
        default=options,
        format_func=lambda model: MODEL_TITLES[model],
        key="ps_compare_pr_models",
    )
    if not selected:
        st.info("Select at least one learned model to show a PR curve.")
        return
    fig = go.Figure()
    for model in options:
        if model not in selected:
            continue
        subset = pr.loc[pr["model"] == model]
        ap = float(test.loc[test["model"] == model, "average_precision"].iloc[0])
        fig.add_trace(go.Scatter(
            x=subset["recall"], y=subset["precision"],
            mode="lines", line_shape="hv",
            name=f"{MODEL_TITLES[model]} (AP={ap:.4f})",
            hovertemplate="Recall=%{x:.3f}<br>Precision=%{y:.3f}<extra>%{fullData.name}</extra>",
        ))
    fig.update_layout(
        xaxis_title="Recall — Attack (1)",
        yaxis_title="Precision — Attack (1)",
        xaxis={"range": [0, 1]}, yaxis={"range": [0, 1.02]},
        hovermode="closest", legend={"orientation": "h", "y": -0.25},
        height=525, margin={"l": 10, "r": 10, "t": 25, "b": 60},
    )
    st.plotly_chart(fig, width="stretch")
    st.info("Majority Baseline has only hard labels, so its PR curve and AP are unavailable (N/A).")


def render_compare_models(root: Path) -> None:
    st.header("Compare Models")
    st.write(
        "Compare the five retained methods on the same held-out Test set. "
        "Model configurations and the dashboard default were selected using Validation only. "
        "This page reads saved results; it never fits or adjusts a model."
    )
    try:
        bundle = load_compare_artifacts(root)
    except (FileNotFoundError, ValueError, KeyError, OSError) as error:
        st.error(f"Unable to load consistent frozen evaluation artifacts: {error}")
        st.caption(
            "Required: selection_manifest.json, validation_results.csv, metrics.csv "
            "and outputs/evaluation/precision_recall_curves.csv."
        )
        return

    manifest = bundle["manifest"]
    test = bundle["test"]
    pr = bundle["pr"]
    default = manifest["default_model"]
    selected_row = test.loc[test["model"] == default].iloc[0]

    st.caption(
        f"Frozen default: **{MODEL_TITLES[default]}** · "
        f"Settings: **{manifest.get('default_configuration', 'saved')}** · "
        "Chosen from Validation, not reselected on Test."
    )
    a, b, c, d = st.columns(4)
    a.metric("Default Validation F1", percent_or_na(selected_row["validation_f1"]))
    b.metric("Default Test F1", percent_or_na(selected_row["f1"]))
    c.metric("Default Test FPR", percent_or_na(selected_row["false_positive_rate"]))
    d.metric("Same Test sample count", f"{int(selected_row['n']):,}")

    st.subheader("Full final-Test comparison")
    st.dataframe(build_display_table(test), hide_index=True, width="stretch")
    st.caption(
        "Test n and class support are shared by all models. Timing is the median of "
        "ten full-batch inference runs (milliseconds), excluding file loading and charts; "
        "the baseline uses a hard-label shortcut and is not a like-for-like text inference timing. "
        "N/A means no ranking score is available."
    )

    st.subheader("Validation selection versus final Test")
    comparison = test[["model", "validation_f1", "f1"]].copy()
    comparison["model"] = comparison["model"].map(MODEL_TITLES)
    comparison = comparison.melt(
        id_vars="model", value_vars=["validation_f1", "f1"],
        var_name="Split", value_name="F1",
    )
    comparison["Split"] = comparison["Split"].map(
        {"validation_f1": "Validation (selection)", "f1": "Test (held out)"}
    )
    comparison["F1 (%)"] = comparison["F1"] * 100
    fig = px.bar(
        comparison, x="model", y="F1 (%)", color="Split", barmode="group",
        category_orders={"model": [MODEL_TITLES[m] for m in MODEL_ORDER]},
        labels={"model": "Method", "F1 (%)": "Positive-class F1 (%)"},
    )
    fig.update_layout(margin={"l": 10, "r": 10, "t": 15, "b": 20})
    st.plotly_chart(fig, width="stretch")
    test_top = test.sort_values("f1", ascending=False, kind="mergesort").iloc[0]["model"]
    if test_top != default:
        st.info(
            f"{MODEL_TITLES[test_top]} has the highest observed Test F1, but "
            f"{MODEL_TITLES[default]} remains the frozen default because the "
            "selection rule used Validation only. Test does not retune or reselect it."
        )

    st.divider()
    st.subheader("Confusion matrix — choose a method")
    chosen = st.selectbox(
        "Method", options=list(MODEL_ORDER),
        index=list(MODEL_ORDER).index(default),
        format_func=lambda model: MODEL_TITLES[model],
        key="ps_compare_confusion_model",
    )
    selected = test.loc[test["model"] == chosen].iloc[0]
    matrix = confusion_table(selected)
    left, right = st.columns([3, 2])
    with left:
        render_confusion_matrix(selected, chosen)
    with right:
        st.write("**Recorded Test outcomes**")
        st.dataframe(matrix, hide_index=True, width="stretch")
        st.metric("False alerts (FP)", int(selected["fp"]))
        st.metric("Missed attack labels (FN)", int(selected["fn"]))
        st.write("**Recall:**", percent_or_na(selected["recall"]))
        st.write("**False-positive rate:**", percent_or_na(selected["false_positive_rate"]))
        matrix_export = matrix.assign(
            **frozen_model_export_context(manifest, chosen, split="test"),
            configuration=selected["configuration"],
        )
        st.download_button(
            "Download selected confusion matrix",
            data=matrix_export.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"confusion_matrix_{chosen}.csv",
            mime="text/csv", key="ps_compare_download_matrix",
        )

    st.divider()
    render_pr_curves(pr, test)

    st.divider()
    st.subheader("Export frozen results")
    st.caption(
        "Exports contain the original numeric values (not rounded display strings). "
        "No retraining or recomputation of Test predictions occurs in this dashboard."
    )
    paths = bundle["paths"]
    exports = [
        ("Download Test metrics", paths["test"], "metrics.csv"),
        ("Download Validation ranking", paths["validation"], "validation_results.csv"),
        ("Download PR curve points", paths["pr"], "precision_recall_curves.csv"),
    ]
    predictions = root / "predictions.csv"
    if predictions.is_file():
        exports.append(("Download frozen Test predictions", predictions, "predictions.csv"))
    columns = st.columns(2)
    for i, (label, path, filename) in enumerate(exports):
        with columns[i % 2]:
            st.download_button(
                label, data=path.read_bytes(), file_name=filename,
                mime="text/csv", key=f"ps_compare_export_{filename}",
                width="stretch",
            )
    st.caption(
        "Interpretation note: strong Recall can coexist with an impractical number of "
        "false alerts. Labels reflect this benchmark, not confirmed real-world attack success."
    )
