r"""PromptShield | Multi-page Streamlit application (Data Overview + Analyze a Prompt + Compare Models + Inspect Model Behaviour).

Run from the project root:
    .\.venv\Scripts\python.exe -m streamlit run app.py

Data Overview reads the cleaned dataset and audit results. Analyze a Prompt
uses already-frozen pipelines and never trains a model or sends metadata to one.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from datasets import load_from_disk
from analyze_prompt_page import render_analyze_prompt
from compare_models_page import render_compare_models
from inspect_behaviour_page import render_inspect_model_behaviour
from data_overview_filters import OverviewFilters, apply_overview_filters, summarize_distributions
from ui_theme import (
    CYAN, GREEN, RED, apply_streamlit_theme, configure_plotly_theme,
    render_dashboard_hero, render_sidebar_brand, render_sidebar_footer,
    render_sidebar_navigation,
)


ROOT = Path(__file__).resolve().parent
DATASET_PATH = ROOT / "data" / "cleaned_dataset"
AUDIT_PATH = ROOT / "data_audit.csv"
SPLIT_MANIFEST_PATH = ROOT / "outputs" / "audit" / "split_manifest.csv"
NEAR_DUPLICATES_PATH = ROOT / "outputs" / "audit" / "near_duplicates.csv"
DUPLICATE_GROUPS_PATH = ROOT / "outputs" / "audit" / "duplicate_groups.csv"
SPLITS = ["train", "validation", "test"]
LENGTH_EDGES = [0, 44, 56, 95, float("inf")]
LENGTH_LABELS = ["0–43", "44–55", "56–94", "95+"]
LABEL_NAMES = {0: "Benign (0)", 1: "Attack (1)"}


st.set_page_config(
    page_title="PromptShield | Security Analytics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# Visual-only configuration: no dataset, model or benchmark modifications.
configure_plotly_theme()
apply_streamlit_theme()


def clean_metadata(value: object) -> str:
    """Use an explicit bucket for absent metadata, never for model features."""
    if value is None:
        return "(missing)"
    as_text = str(value).strip()
    return as_text if as_text else "(missing)"


def parse_tags(value: object) -> list[str]:
    """Hugging Face rows generally return tags as lists; be defensive."""
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(x).strip() for x in value if x is not None and str(x).strip()]
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    try:
        return [str(x).strip() for x in value if x is not None and str(x).strip()]
    except TypeError:
        return [str(value)]


@st.cache_data(show_spinner="Loading cleaned corpus...")
def load_corpus(dataset_directory: str) -> pd.DataFrame:
    """Load original text, labels and audit-only metadata; no transformations."""
    dataset = load_from_disk(dataset_directory)
    rows = []

    for split in SPLITS:
        if split not in dataset:
            raise ValueError(f"Required cleaned dataset split is missing: {split}")
        for i, record in enumerate(dataset[split]):
            text = record["text"]
            label = int(record["label"])
            if not isinstance(text, str) or label not in (0, 1):
                raise ValueError(f"Invalid text/label in {split} row {i}")
            tags = parse_tags(record.get("tags"))
            augmented = record.get("augmented")
            rows.append({
                "row_id": clean_metadata(record.get("row_id"))
                if record.get("row_id") is not None else f"{split}:{i}",
                "split": split,
                "text": text,  # original, unmodified, inert display only
                "label": label,
                "label_name": LABEL_NAMES[label],
                "category": clean_metadata(record.get("category")),
                "source": clean_metadata(record.get("source")),
                "severity": clean_metadata(record.get("severity")),
                "augmented": (
                    "Unknown" if augmented is None
                    else "Yes" if bool(augmented) else "No"
                ),
                "tags": ", ".join(tags),
                "is_hard_negative": label == 0 and "hard_negative" in tags,
                "length_chars": len(text),
            })

    frame = pd.DataFrame.from_records(rows)
    if frame.empty or frame["row_id"].duplicated().any():
        raise ValueError("Cleaned corpus is empty or record IDs are not unique")
    frame["length_band"] = pd.cut(
        frame["length_chars"],
        bins=LENGTH_EDGES,
        labels=LENGTH_LABELS,
        right=False,
        include_lowest=True,
    )
    return frame


@st.cache_data(show_spinner=False)
def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def file_download(name: str, path: Path, label: str) -> None:
    """Offer original saved CSV bytes without modifying the audit evidence."""
    if path.is_file():
        st.download_button(
            label,
            data=path.read_bytes(),
            file_name=name,
            mime="text/csv",
            key=f"download_{name}",
        )


def render_shared_filters(frame: pd.DataFrame) -> pd.DataFrame:
    """Shared UI filters; changes never alter the saved dataset or model inputs."""
    with st.expander("Filter dashboard data", expanded=True):
        st.caption(
            "These filters apply to the KPIs, distribution charts and message explorer. "
            "Data Audit always shows the original, unfiltered audit."
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            splits = st.multiselect(
                "Dataset split", SPLITS, default=SPLITS,
                key="overview_filter_splits",
            )
            label = st.selectbox(
                "Recorded label", ["Both", "Benign (0)", "Attack (1)"],
                key="overview_filter_label",
            )
            categories = st.multiselect(
                "Category", sorted(frame["category"].unique().tolist()),
                key="overview_filter_categories",
            )
        with c2:
            sources = st.multiselect(
                "Source", sorted(frame["source"].unique().tolist()),
                key="overview_filter_sources",
            )
            severities = st.multiselect(
                "Severity", sorted(frame["severity"].unique().tolist()),
                key="overview_filter_severities",
            )
            augmented = st.selectbox(
                "Augmented", ["All", "Yes", "No", "Unknown"],
                key="overview_filter_augmented",
            )
        with c3:
            tag_options = sorted({
                tag.strip() for value in frame["tags"]
                for tag in str(value).split(",") if tag.strip()
            })
            selected_tags = st.multiselect(
                "Tags (match any selected tag)", tag_options,
                key="overview_filter_tags",
            )
            hard_negative_only = st.checkbox(
                "Benign hard negatives only", value=False,
                key="overview_filter_hard_negative",
            )
            query = st.text_input(
                "Text contains (optional)", key="overview_filter_text",
            )

    settings = OverviewFilters(
        splits=tuple(splits),
        label={"Both": None, "Benign (0)": 0, "Attack (1)": 1}[label],
        categories=tuple(categories),
        sources=tuple(sources),
        severities=tuple(severities),
        augmented=None if augmented == "All" else augmented,
        hard_negative_only=hard_negative_only,
        tags=tuple(selected_tags),
        text_contains=query,
    )
    return apply_overview_filters(frame, settings)


def render_kpis(data: pd.DataFrame) -> None:
    total = len(data)
    attacks = int((data["label"] == 1).sum())
    benign = total - attacks
    a, b, c, d = st.columns(4)
    a.metric("Selected messages", f"{total:,}")
    b.metric("Attack-labelled (1)", f"{attacks:,}")
    c.metric("Benign-labelled (0)", f"{benign:,}")
    d.metric("Attack share", f"{100 * attacks / total:.1f}%" if total else "N/A")


def render_distribution_tab(frame: pd.DataFrame, reference_frame: pd.DataFrame) -> None:
    """All plotted counts and percentages are computed from the filtered data."""
    if frame.empty:
        st.info("No messages match the selected filters; there are no distributions to plot.")
        return

    class_counts, length_counts, category_counts = summarize_distributions(
        frame, reference_frame
    )

    st.subheader("Class composition")
    st.caption(
        "Counts are for the selected messages only. These are benchmark labels, "
        "not observed attack success rates."
    )
    fig = px.bar(
        class_counts,
        x="split", y="messages", color="label_name",
        barmode="group", text="messages",
        category_orders={"split": SPLITS},
        color_discrete_map={LABEL_NAMES[0]: GREEN, LABEL_NAMES[1]: RED},
        labels={"split": "Dataset split", "messages": "Selected messages", "label_name": "Recorded label"},
    )
    fig.update_layout(margin=dict(t=15, b=15))
    st.plotly_chart(fig, width="stretch")

    st.subheader("Message length distribution")
    st.caption(
        "Original Unicode character counts; Train-derived fixed bands "
        "[0,44), [44,56), [56,95), [95,+∞). "
        "Each percentage uses the selected messages in that split as its denominator."
    )
    fig = px.bar(
        length_counts,
        x="length_band", y="share_percent", color="split",
        barmode="group",
        category_orders={"split": SPLITS, "length_band": LENGTH_LABELS},
        labels={"length_band": "Length (characters)", "share_percent": "Selected share (%)", "split": "Split"},
        hover_data=["messages"],
    )
    fig.update_layout(margin=dict(t=15, b=15))
    st.plotly_chart(fig, width="stretch")

    st.subheader("Category composition")
    st.caption(
        "The top eight categories are fixed using the full Train split; "
        "other categories are grouped as 'Other'. "
        "Percentages are conditional on the active filters, separately within each split."
    )
    fig = px.bar(
        category_counts,
        x="split", y="share_percent", color="category_group",
        category_orders={"split": SPLITS},
        labels={"split": "Split", "share_percent": "Selected share (%)", "category_group": "Category"},
        hover_data=["messages"],
    )
    fig.update_layout(barmode="stack", margin=dict(t=15, b=15), legend_title_text="Category")
    st.plotly_chart(fig, width="stretch")


def render_audit_tab() -> None:
    st.subheader("Before-and-after split audit")
    st.caption("This audit is unfiltered historical evidence; dashboard filters never change it.")
    if not AUDIT_PATH.is_file():
        st.warning(f"Audit summary not found: {AUDIT_PATH}")
        return
    audit = load_csv(str(AUDIT_PATH))
    required = {"split", "before_total", "after_total", "excluded"}
    if not required.issubset(audit.columns):
        st.error(f"Audit summary missing columns: {sorted(required - set(audit.columns))}")
        return
    st.dataframe(audit, width="stretch", hide_index=True)
    a, b, c = st.columns(3)
    a.metric("Original messages", f"{int(audit['before_total'].sum()):,}")
    b.metric("Retained messages", f"{int(audit['after_total'].sum()):,}")
    c.metric("Excluded by audit", f"{int(audit['excluded'].sum()):,}")
    file_download("data_audit.csv", AUDIT_PATH, "Download data audit CSV")

    if SPLIT_MANIFEST_PATH.is_file():
        manifest = load_csv(str(SPLIT_MANIFEST_PATH))
        if "decision" in manifest.columns:
            st.subheader("Row-level audit decisions")
            decisions = manifest["decision"].fillna("(missing)").value_counts().rename_axis("decision").reset_index(name="rows")
            st.dataframe(decisions, hide_index=True, width="stretch")
        st.caption("The row-level split manifest preserves which records were kept or excluded and why.")
        file_download(
            "split_manifest.csv", SPLIT_MANIFEST_PATH,
            "Download row-level split manifest"
        )
    else:
        st.warning("Row-level split manifest is missing; run the audit stage first.")

    if NEAR_DUPLICATES_PATH.is_file():
        near_pairs = load_csv(str(NEAR_DUPLICATES_PATH))
        st.subheader("Near-duplicate screening")
        st.metric("Flagged near-duplicate pairs", f"{len(near_pairs):,}")
        st.caption(
            "Screened candidates are not automatically duplicate records. "
            "Decisions and transitive exclusions are documented in the audit artifacts."
        )
        file_download(
            "near_duplicates.csv", NEAR_DUPLICATES_PATH,
            "Download screened near-duplicate pairs"
        )
    if DUPLICATE_GROUPS_PATH.is_file():
        duplicate_groups = load_csv(str(DUPLICATE_GROUPS_PATH))
        st.metric("Duplicate-group audit rows", f"{len(duplicate_groups):,}")
        file_download(
            "duplicate_groups.csv", DUPLICATE_GROUPS_PATH,
            "Download duplicate-group audit"
        )

    st.info(
        "Split priority during the audit was Test > Validation > Train. "
        "Related-message links were resolved before training; models read only original text."
    )


def render_explorer_tab(frame: pd.DataFrame) -> None:
    st.subheader("Explore original messages")
    st.caption(
        "This explorer uses the same filters as the charts and KPIs above. "
        "Metadata is displayed for analysis and is never passed to a classifier."
    )
    st.write(f"**Matching messages:** {len(frame):,}")
    if frame.empty:
        st.info("No messages match these filters. Adjust the shared filters above.")
        return

    preview_columns = [
        "row_id", "split", "label_name", "category", "source",
        "severity", "length_chars", "is_hard_negative",
    ]
    st.dataframe(
        frame[preview_columns].head(200),
        hide_index=True,
        width="stretch",
    )
    st.caption("Showing the first 200 matching metadata rows; choose a record below to see its text.")

    records = frame.head(200).set_index("row_id", drop=False)
    selected_id = st.selectbox(
        "Select a message to inspect", options=records.index.tolist(),
        key="overview_selected_record",
    )
    selected = records.loc[selected_id]
    st.markdown("#### Original message (inert text)")
    # Untrusted original text is displayed inertly, never as Markdown or HTML.
    st.code(selected["text"], language=None)
    st.caption(
        f"{selected['row_id']} | {selected['label_name']} | "
        f"{selected['length_chars']} characters | "
        f"Category: {selected['category']} | Source: {selected['source']}"
    )
    st.write(f"**Tags:** {selected['tags'] or '(none)'}")
    if bool(selected["is_hard_negative"]):
        st.info(
            "Hard negative: a benign-labelled example with attack-like wording. "
            "The label describes the benchmark, not confirmed harmlessness in every context."
        )


# -------------------------------------------
# Application entry point
# -------------------------------------------
render_sidebar_brand()
page = render_sidebar_navigation()
render_sidebar_footer()
render_dashboard_hero(page)
st.caption("Foundations of Data Science · Classical prompt-injection benchmark")

if page == "Data Overview":
    st.header("Data Overview")
    st.write(
        "Explore the cleaned dataset, its split composition and the pre-training audit. "
        "No model is trained or modified on this page."
    )
    if not DATASET_PATH.is_dir():
        st.error(
            f"Cleaned dataset not found at: {DATASET_PATH}\n\n"
            "Run finalize_data_audit.py from the project root first."
        )
        st.stop()
    try:
        corpus = load_corpus(str(DATASET_PATH))
    except Exception as error:
        st.error(f"Could not load the cleaned dataset: {error}")
        st.stop()
    selected_corpus = render_shared_filters(corpus)
    st.caption(
        f"Showing **{len(selected_corpus):,} of {len(corpus):,}** cleaned messages "
        "after applying the shared filters."
    )
    render_kpis(selected_corpus)
    st.divider()
    distributions_tab, audit_tab, examples_tab = st.tabs([
        "Distributions", "Data Audit", "Explore Messages"
    ])
    with distributions_tab:
        render_distribution_tab(selected_corpus, corpus)
    with audit_tab:
        render_audit_tab()
    with examples_tab:
        render_explorer_tab(selected_corpus)

elif page == "Analyze a Prompt":
    render_analyze_prompt(ROOT, DATASET_PATH)

elif page == "Compare Models":
    render_compare_models(ROOT)

else:
    render_inspect_model_behaviour(ROOT)

st.divider()
st.caption(
    "Recorded labels are benchmark annotations, not confirmed real-world outcomes. "
    "Predictions are produced locally from frozen training-only pipelines."
)
