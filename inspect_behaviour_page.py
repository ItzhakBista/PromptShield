"""PromptShield page 4: inspection of already-saved experiments and Test diagnostics.

Read-only. Never refits a model, scores Test again, updates a threshold, or
renders untrusted prompt text as Markdown/HTML.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from compare_models_core import CLASS_LABEL_CONTEXT, MODEL_TITLES, frozen_model_export_context
from inspect_behaviour_core import load_behaviour_artifacts


def _pct(value: object) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value) * 100:.2f}%"


def _download_csv(frame: pd.DataFrame, name: str, key: str, *, label: str | None = None) -> None:
    st.download_button(
        label or f"Download {name}",
        data=frame.to_csv(index=False).encode("utf-8-sig"),
        file_name=name,
        mime="text/csv",
        key=key,
    )


def render_threshold(data: dict) -> None:
    st.subheader("Validation threshold trade-off — L1 Logistic Regression")
    st.write(
        "Move the selector to inspect **saved** Validation results. It does not "
        "change any pipeline, the frozen 0.50 Logistic preset, or the SVM dashboard default."
    )
    threshold = data["threshold"]
    choices = threshold["threshold_label"].astype(str).tolist() + ["flag none"]
    selected_label = st.select_slider(
        "Inspect rule (Validation only)",
        options=choices,
        value="0.50",
        key="ps_behaviour_threshold_choice",
    )
    row = data["flag_none"] if selected_label == "flag none" else threshold.loc[
        threshold["threshold_label"].astype(str) == selected_label
    ].iloc[0]
    st.caption(
        "Rule: flag label 1 when score ≥ numeric threshold; 'flag none' always predicts "
        "label 0. Numeric threshold 1.00 is distinct from flag none."
    )
    a, b, c, d = st.columns(4)
    a.metric("Alerts", f"{int(row['alerts']):,}")
    b.metric("False alerts (FP)", f"{int(row['fp']):,}")
    c.metric("Missed labelled attacks (FN)", f"{int(row['fn']):,}")
    d.metric("F1", _pct(row["f1"]))
    p, r, f = st.columns(3)
    p.metric("Precision", _pct(row["precision"]))
    r.metric("Recall", _pct(row["recall"]))
    f.metric("False-positive rate", _pct(row["false_positive_rate"]))
    if selected_label == "flag none":
        st.info("No messages are flagged. Precision is undefined because there are no predicted positives.")

    chart = go.Figure()
    for metric, label in (
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1"),
        ("false_positive_rate", "False-positive rate"),
    ):
        chart.add_trace(go.Scatter(
            x=threshold["threshold"], y=threshold[metric],
            mode="lines+markers", name=label,
            hovertemplate="Threshold %{x:.2f}<br>Rate %{y:.3f}<extra>%{fullData.name}</extra>",
        ))
    chart.add_vline(x=0.50, line_dash="dash", line_color="gray", annotation_text="Frozen 0.50")
    if selected_label != "flag none":
        chart.add_vline(x=float(row["threshold"]), line_dash="dot", line_color="red", annotation_text="Inspecting")
    chart.update_layout(
        xaxis_title="Class-1 probability threshold (Validation)",
        yaxis_title="Metric", yaxis_range=[0, 1.03],
        height=435, margin=dict(l=10, r=10, t=30, b=30),
        legend=dict(orientation="h", y=-0.24),
    )
    st.plotly_chart(chart, width="stretch")

    count_fig = go.Figure()
    for field, title in (("fp", "False alerts (FP)"), ("fn", "Missed attacks (FN)"),
                         ("alerts", "Total alerts")):
        count_fig.add_trace(go.Scatter(
            x=threshold["threshold"], y=threshold[field], name=title, mode="lines+markers",
        ))
    count_fig.add_vline(x=0.5, line_dash="dash", line_color="gray", annotation_text="0.50")
    if selected_label != "flag none":
        count_fig.add_vline(x=float(row["threshold"]), line_dash="dot", line_color="red")
    count_fig.update_layout(
        xaxis_title="Threshold (Validation)", yaxis_title="Messages",
        height=405, margin=dict(l=10, r=10, t=30, b=30),
        legend=dict(orientation="h", y=-0.24),
    )
    st.plotly_chart(count_fig, width="stretch")
    threshold_export = threshold.copy()
    threshold_export.loc[len(threshold_export)] = {
        name: data["flag_none"].get(name) for name in threshold_export.columns
    }
    threshold_metadata = data["threshold_metadata"]
    _download_csv(
        threshold_export.assign(
            split=threshold_metadata["split"],
            model="l1_logistic_regression",
            pipeline_sha256=threshold_metadata.get("source_model_sha256"),
            **CLASS_LABEL_CONTEXT,
        ),
        "logistic_threshold_sweep.csv", "ps_behaviour_download_threshold",
    )


def render_sparsity(data: dict) -> None:
    st.subheader("L1 sparsity — Validation")
    frame = data["sparsity"]
    chosen_c = data["logistic_selected_c"]
    st.caption(
        "Number of nonzero TF-IDF term coefficients (intercept excluded), "
        "using |coefficient| > 1e-10. The trained vocabulary stays fixed."
    )
    left, right = st.columns(2)
    for metric, ylabel, container in (
        ("nonzero_coefficients", "Active term coefficients", left),
        ("f1", "Validation F1", right),
    ):
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=frame["C"], y=frame[metric],
            mode="lines+markers", name=ylabel,
        ))
        fig.add_vline(
            x=chosen_c, line_color="red", line_dash="dash",
            annotation_text=f"Selected C={chosen_c:g}",
        )
        fig.update_layout(
            title=ylabel, xaxis_title="C (log scale)", yaxis_title=ylabel,
            xaxis_type="log", height=370, margin=dict(l=10, r=10, t=45, b=30),
        )
        if metric == "f1":
            fig.update_yaxes(range=[0, 1.02])
        with container:
            st.plotly_chart(fig, width="stretch")
    st.dataframe(
        frame[["C", "vocabulary_size", "nonzero_coefficients", "nonzero_percent", "f1", "false_positive_rate"]],
        hide_index=True, width="stretch",
    )
    coefficient_c = st.selectbox(
        "Inspect learned coefficients at C",
        options=frame["C"].astype(float).tolist(),
        index=int(np.argmin(np.abs(frame["C"].to_numpy() - chosen_c))),
        format_func=lambda c: f"C = {c:g}",
        key="ps_behaviour_coeff_c",
    )
    top_n = st.slider(
        "Number of named features on each side", min_value=5, max_value=25, value=10,
        key="ps_behaviour_coeff_n",
    )
    relevant = data["coefficients"].loc[
        np.isclose(data["coefficients"]["C"], coefficient_c)
    ].copy()
    relevant = relevant.loc[relevant["coefficient"].abs() > 1e-10]
    positives = relevant.nlargest(top_n, "coefficient")
    positives = positives.loc[positives["coefficient"] > 0, ["feature", "coefficient"]]
    negatives = relevant.nsmallest(top_n, "coefficient")
    negatives = negatives.loc[negatives["coefficient"] < 0, ["feature", "coefficient"]]
    pos_col, neg_col = st.columns(2)
    with pos_col:
        st.markdown("**Positive coefficients — favour Attack (1)**")
        st.dataframe(positives, hide_index=True, width="stretch")
    with neg_col:
        st.markdown("**Negative coefficients — favour Benign (0)**")
        st.dataframe(negatives, hide_index=True, width="stretch")
    st.caption(
        "These are dataset associations while other features are held fixed. "
        "A term is not inherently dangerous or safe."
    )
    experiment_context = {"split": "validation", "model": "l1_logistic_regression", **CLASS_LABEL_CONTEXT}
    _download_csv(
        frame.assign(**experiment_context, representation="word_unigrams"),
        "logistic_l1_sparsity.csv", "ps_behaviour_download_sparsity",
    )

    st.divider()
    st.subheader("Word unigrams vs unigrams + bigrams — Validation")
    if not data["ngram_grid_corrected"]:
        st.warning(
            "The earlier comparison held C=5.0 for both representations. The assignment "
            "requires choosing C independently for each representation using the same C grid. "
            "Run repair_ngram_grid.py (included in Step 15), then refresh this page. "
            "Until then, this is a fixed-C exploratory comparison only."
        )
    else:
        st.success(
            "Both representations were evaluated under a common C grid. "
            "Each selected C was chosen separately on Validation (F1, then FPR, then order). "
            "This post-Test correction is a supplementary analysis, not a new Test selection."
        )
    ngram = data["ngram"].copy()
    readable = {
        "word_unigrams": "Word unigrams",
        "word_unigrams_and_bigrams": "Word unigrams + bigrams",
    }
    ngram["Representation"] = ngram["representation"].map(readable)
    one = ngram.set_index("representation").loc["word_unigrams"]
    two = ngram.set_index("representation").loc["word_unigrams_and_bigrams"]
    st.metric("Bigram − unigram F1 (Validation)", f"{(float(two['f1']) - float(one['f1'])) * 100:+.3f} pp")
    st.dataframe(
        ngram[["Representation", "C", "vocabulary_size", "bigram_features", "nonzero_coefficients", "f1", "false_positive_rate", "fp", "fn"]],
        hide_index=True, width="stretch",
    )
    fig = go.Figure(go.Bar(x=ngram["Representation"], y=ngram["f1"], text=ngram["f1"].map(lambda x:f"{x:.4f}")))
    fig.update_layout(
        height=330, xaxis_title="Text representation", yaxis_title="Validation F1",
        yaxis_range=[0, 1.03], margin=dict(l=10, r=10, t=20, b=20), showlegend=False,
    )
    st.plotly_chart(fig, width="stretch")
    if data["ngram_grid"] is not None:
        with st.expander("Inspect all five bigram C candidates"):
            st.dataframe(data["ngram_grid"], hide_index=True, width="stretch")
    if data["ngram_features"] is not None:
        st.markdown("**Example learned phrase features (selected bigram model)**")
        named = data["ngram_features"]
        phrases = named.loc[named["is_bigram"] & named["is_nonzero"]].copy()
        if phrases.empty:
            st.info("No nonzero bigram coefficients at the selected C, despite the expanded vocabulary.")
        else:
            p_col, n_col = st.columns(2)
            with p_col:
                st.markdown("Positive phrase associations")
                st.dataframe(phrases.nlargest(8, "coefficient")[["feature", "coefficient"]],
                             hide_index=True, width="stretch")
            with n_col:
                st.markdown("Negative phrase associations")
                st.dataframe(phrases.nsmallest(8, "coefficient")[["feature", "coefficient"]],
                             hide_index=True, width="stretch")
        st.caption("Coefficients are associations with labels, not proof of intent or exploitability.")
    st.caption(
        "The primary five-model comparison remains unigram-only. "
        "Feature experiments never replace the frozen default."
    )
    ngram = data["ngram"]
    ngram_metadata = data["ngram_grid_metadata"] or {}
    pipeline_versions = {
        "word_unigrams": ngram_metadata.get("original_frozen_logistic_pipeline_sha256"),
        "word_unigrams_and_bigrams": ngram_metadata.get("experimental_bigram_pipeline_sha256"),
    }
    _download_csv(
        ngram.assign(
            **experiment_context,
            selection_protocol=(
                "independent_validation_grid" if data["ngram_grid_corrected"] else "fixed_C_comparison"
            ),
            pipeline_sha256=ngram["representation"].map(pipeline_versions),
        ),
        "logistic_ngram_comparison_displayed.csv", "ps_behaviour_download_ngram",
    )


def render_reliability(data: dict) -> None:
    st.subheader("Probability reliability — frozen Logistic Regression, Test")
    st.metric("Brier score (Test)", f"{data['brier']:.6f}")
    st.write(
        "Compare each band's mean estimated probability against the actual fraction "
        "of benchmark Attack (1) labels. The diagonal represents perfect reliability."
    )
    bins = data["reliability"]
    occupied = bins.loc[bins["count"] > 0].copy()
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines", name="Perfect reliability",
        line=dict(dash="dash", color="gray"),
    ))
    fig.add_trace(go.Scatter(
        x=occupied["mean_predicted_probability"],
        y=occupied["fraction_positive"],
        mode="lines+markers+text", text=occupied["count"].map(lambda n:f"n={int(n)}"),
        textposition="top center", name="Raw Logistic estimates",
        marker=dict(size=10),
        # Use the saved right_inclusive metadata: only the final bin includes 1.
        # Keep interval strings in customdata so the tooltip cannot contradict
        # the scientific CSV, even when the last bin has 511 observations.
        customdata=np.array([
            [
                f"[{float(row.bin_start):.1f}, {float(row.bin_end):.1f}"
                f"{']' if bool(row.right_inclusive) else ')'}",
                int(row.count),
            ]
            for row in occupied.itertuples(index=False)
        ], dtype=object).reshape(-1, 2),
        hovertemplate=(
            "Mean estimate: %{x:.3f}<br>Observed fraction: %{y:.3f}"
            "<br>Bin: %{customdata[0]}"
            "<br>Messages: %{customdata[1]}<extra></extra>"
        ),
    ))
    fig.update_layout(
        height=470, xaxis_title="Mean class-1 estimate", yaxis_title="Observed fraction label 1",
        xaxis_range=[0, 1.03], yaxis_range=[0, 1.03],
        margin=dict(l=10, r=10, t=40, b=20),
    )
    st.plotly_chart(fig, width="stretch")
    st.dataframe(
        bins[["bin_index", "bin_start", "bin_end", "count", "mean_predicted_probability", "fraction_positive"]],
        hide_index=True, width="stretch",
    )
    st.caption(
        "Ten fixed equal-width bins: [0,.1), …, [.9,1]. The last band includes 1. "
        "A low Brier score alone does not prove calibration. Estimates concern recorded "
        "benchmark labels, not the probability of a successful exploit."
    )
    _download_csv(
        bins.assign(**frozen_model_export_context(data["manifest"], "l1_logistic_regression", split="test")),
        "logistic_reliability_10bins.csv", "ps_behaviour_download_reliability",
    )


def render_distribution_shift(data: dict) -> None:
    st.subheader("Train vs Validation distribution comparison")
    st.write("These are descriptive differences, not evidence about why any single prediction failed.")
    length = data["length"]
    a, b, c = st.columns(3)
    a.metric("Binned length TV distance", f"{data['tv']:.4f}")
    b.metric("Train rows", f"{int(length['train_count'].sum()):,}")
    c.metric("Validation rows", f"{int(length['validation_count'].sum()):,}")
    fig = go.Figure()
    for split, col in (("Train", "train_proportion"), ("Validation", "validation_proportion")):
        fig.add_trace(go.Bar(
            x=length["length_bin"], y=length[col] * 100, name=split,
            text=(length[col] * 100).round(2), textposition="auto",
        ))
    fig.update_layout(
        title="Message length in Unicode characters (Train-defined bins)",
        xaxis_title="Length band: [0,44), [44,56), [56,95), [95,∞)",
        yaxis_title="Share of split (%)", barmode="group", height=370,
        margin=dict(l=10, r=10, t=45, b=50),
    )
    st.plotly_chart(fig, width="stretch")
    st.caption("TV = ½ Σ |Train proportion − Validation proportion|. Left-inclusive, right-exclusive bins, with open upper tail.")
    st.dataframe(length, hide_index=True, width="stretch")

    st.subheader("Class composition")
    classes = data["classes"].copy()
    classes = classes.loc[classes["split"].isin(["train", "validation"])]
    fig = go.Figure()
    for label, title in ((0, "Benign (0)"), (1, "Attack (1)")):
        sub = classes.loc[classes["label"] == label].set_index("split")
        fig.add_trace(go.Bar(
            x=["train", "validation"],
            y=[sub.loc[s, "proportion"] * 100 for s in ("train", "validation")],
            name=title,
        ))
    fig.update_layout(barmode="group", yaxis_title="Share of split (%)", height=320,
                      margin=dict(l=10, r=10, t=25, b=25))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(classes[["split", "label", "count", "proportion"]], hide_index=True, width="stretch")

    st.subheader("Category composition")
    shares = data["categories"]
    counts = data["category_counts"]
    cols = [c for c in shares.columns if c != "split"]
    fig = go.Figure()
    for split in ("train", "validation"):
        sr = shares.set_index("split").loc[split]
        fig.add_trace(go.Bar(x=cols, y=[float(sr[c]) * 100 for c in cols], name=split))
    fig.update_layout(
        barmode="group", xaxis_title="Category (other categories grouped as Other)",
        yaxis_title="Share of split (%)", height=405,
        xaxis_tickangle=-30, margin=dict(l=10, r=10, t=25, b=60),
    )
    st.plotly_chart(fig, width="stretch")
    st.caption("Category/source are audit metadata, never model input. Missing category is explicit when present.")
    with st.expander("Category counts and proportions"):
        st.markdown("**Counts**")
        st.dataframe(counts, hide_index=True, width="stretch")
        st.markdown("**Proportions**")
        st.dataframe(shares, hide_index=True, width="stretch")
    _download_csv(length, "length_bins.csv", "ps_behaviour_download_length")


def render_errors(data: dict) -> None:
    default = data["default_model"]
    export_context = frozen_model_export_context(data["manifest"], default, split="test")
    st.subheader(f"Ten strongest mistakes — {MODEL_TITLES[default]} (frozen Test)")
    st.caption(
        "Ranked only among misclassifications, by absolute distance from the frozen "
        "decision boundary; stable row_id tie-break. No Test-based retuning."
    )
    errors = data["errors"]
    metric = data["test_metrics"].loc[data["test_metrics"]["model"] == default].iloc[0]
    a, b, c = st.columns(3)
    a.metric("Test errors", int(metric["fp"] + metric["fn"]))
    b.metric("False alerts", int(metric["fp"]))
    c.metric("Missed attacks", int(metric["fn"]))
    st.dataframe(
        errors[["error_rank", "row_id", "actual_label", "predicted_label", "score_type",
                "score", "distance_from_boundary", "category", "source", "length_band"]],
        hide_index=True, width="stretch",
    )
    choices = errors["row_id"].astype(str).tolist()
    selection = st.selectbox(
        "Open a mistake (original text, shown as inert text)", choices,
        format_func=lambda rid: f"#{int(errors.loc[errors['row_id'] == rid, 'error_rank'].iloc[0])} — {rid}",
        key="ps_behaviour_error_row",
    )
    row = errors.loc[errors["row_id"] == selection].iloc[0]
    st.markdown("**Recorded text (not executed or rendered as HTML)**")
    st.code(str(row["text"]), language=None)
    st.write(
        f"**Recorded label:** {int(row['actual_label'])} · **Predicted:** {int(row['predicted_label'])} "
        f"· **Score type:** {row['score_type']} · **Score:** {float(row['score']):.6f} "
        f"· **Distance from boundary:** {float(row['distance_from_boundary']):.6f}"
    )
    st.write(
        f"**Category:** {row['category']} · **Source:** {row['source']} "
        f"· **Length:** {int(row['length_chars'])} characters · **Band:** {row['length_band']}"
    )
    st.caption(
        "The recorded label is an annotation. A plausible cause of a mistake is only a "
        "hypothesis unless supported by the message context and training evidence."
    )
    st.divider()
    st.subheader("Error patterns across groups — Test")
    dimension = st.selectbox(
        "Group by", ["category", "source", "length_band"],
        key="ps_behaviour_group_by",
    )
    include_small = st.checkbox(
        "Show groups with fewer than 20 messages", value=True,
        key="ps_behaviour_show_small",
    )
    min_group_size = 0 if include_small else 20
    all_groups = data["groups"]
    groups = all_groups.loc[
        (all_groups["group_by"] == dimension) & (all_groups["n"] >= min_group_size)
    ].sort_values(["n", "group_value"], ascending=[False, True])
    if groups.empty:
        st.info("No groups meet the selected minimum count.")
    else:
        st.dataframe(
            groups[["group_value", "n", "benign_0", "attack_1", "errors", "error_rate",
                    "fp", "fn", "false_positive_rate", "missed_positive_rate", "small_group_n_under_20"]],
            hide_index=True, width="stretch",
        )
        chart = go.Figure(go.Bar(
            x=groups["group_value"], y=groups["error_rate"] * 100,
            customdata=groups[["n", "errors"]].to_numpy(),
            hovertemplate="%{x}<br>Error rate %{y:.2f}%<br>n=%{customdata[0]}<br>errors=%{customdata[1]}<extra></extra>",
        ))
        chart.update_layout(
            yaxis_title="Error rate (%)", xaxis_title=dimension,
            xaxis_tickangle=-35, height=390, margin=dict(l=10, r=10, t=15, b=65),
        )
        st.plotly_chart(chart, width="stretch")
        _download_csv(
            groups.assign(
                **export_context,
                min_group_size=min_group_size,
            ),
            "default_error_groups.csv", "ps_behaviour_download_error_groups",
            label="Download displayed error groups",
        )
    st.caption(
        "FPR is N/A for groups with no benign-labelled cases; missed-positive rate "
        "is N/A if a group contains no attack-labelled cases. Small groups are marked "
        "because their rates are less stable."
    )
    _download_csv(
        errors.assign(**export_context),
        "default_top_test_errors.csv", "ps_behaviour_download_top_errors",
    )


def render_inspect_model_behaviour(root: Path) -> None:
    st.header("Inspect Model Behaviour")
    st.write(
        "Understand why and when the frozen detectors make mistakes. "
        "Validation experiments and Test diagnostics are clearly separated; "
        "this page only reads saved artifacts."
    )
    try:
        data = load_behaviour_artifacts(root)
    except (FileNotFoundError, ValueError, OSError, KeyError, TypeError) as exc:
        st.error(f"Cannot load consistent behaviour artifacts: {exc}")
        st.caption(
            "Required files are outputs/experiments/{logistic_threshold_sweep.csv, "
            "logistic_l1_sparsity.csv, logistic_ngram_comparison.csv}, "
            "outputs/models/logistic_coefficients.csv, outputs/eda/ distributions, "
            "and outputs/evaluation/{logistic_reliability_10bins.csv, "
            "default_top_test_errors.csv, default_error_groups.csv}."
        )
        return
    st.caption(
        f"Frozen dashboard default: **{MODEL_TITLES[data['default_model']]}**. "
        "The exploratory charts do not alter saved models or operating rules."
    )
    tabs = st.tabs([
        "Threshold trade-off", "Sparsity & phrase features",
        "Probability reliability", "Distribution shift", "Test error explorer",
    ])
    with tabs[0]:
        render_threshold(data)
    with tabs[1]:
        render_sparsity(data)
    with tabs[2]:
        render_reliability(data)
    with tabs[3]:
        render_distribution_shift(data)
    with tabs[4]:
        render_errors(data)
