"""Visual-only design system for PromptShield.

Does not read datasets, scores, frozen artefacts or run any model.
Importing this module only defines helpers; call configure_plotly_theme() in app.py.
"""
from __future__ import annotations

from copy import deepcopy
from html import escape

import plotly.graph_objects as go
import plotly.io as pio


BG = "#080F1C"
SURFACE = "#111D30"
CARD = "#17263D"
SIDEBAR = "#0A1628"
BORDER = "#294059"
TEXT = "#E8F2FF"
MUTED = "#9AB0CC"
CYAN = "#41DCE5"
PURPLE = "#A58BFA"
GREEN = "#46DAB0"
RED = "#FF748B"
AMBER = "#F3BB67"
BLUE = "#7AAFFB"
CHART_COLORS = [CYAN, PURPLE, AMBER, GREEN, RED, BLUE, "#6FD3A8", "#C48EFF"]


PAGE_META = {
    "Data Overview": ("01 / 04", "DATA INTELLIGENCE", "Inspect the cleaned corpus, audit trail, and distribution of recorded labels."),
    "Analyze a Prompt": ("02 / 04", "THREAT ANALYSIS", "Run saved classifiers on new text or replay a held-out example safely."),
    "Compare Models": ("03 / 04", "MODEL BENCHMARK", "Compare frozen Validation and Test evidence across five classifiers."),
    "Inspect Model Behaviour": ("04 / 04", "MODEL FORENSICS", "Explore decision thresholds, sparsity, calibration and recorded errors."),
}


def configure_plotly_theme() -> None:
    """Register a plotly_dark-based theme used by both Express and graph_objects.

    Existing figure-specific colours/layout values retain precedence.
    """
    template = deepcopy(pio.templates["plotly_dark"])
    template.layout.update(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,29,48,0.50)",
        colorway=CHART_COLORS,
        font=dict(family="Segoe UI, Arial, sans-serif", color=TEXT, size=12),
        title=dict(font=dict(color=TEXT, size=17)),
        xaxis=dict(
            gridcolor="rgba(154,176,204,0.12)",
            zerolinecolor=BORDER,
            linecolor="rgba(154,176,204,0.25)",
            tickfont=dict(color=MUTED),
            title_font=dict(color=MUTED),
        ),
        yaxis=dict(
            gridcolor="rgba(154,176,204,0.12)",
            zerolinecolor=BORDER,
            linecolor="rgba(154,176,204,0.25)",
            tickfont=dict(color=MUTED),
            title_font=dict(color=MUTED),
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=MUTED),
            title_font=dict(color=MUTED),
        ),
        hoverlabel=dict(bgcolor=CARD, bordercolor=BORDER, font=dict(color=TEXT)),
    )
    pio.templates["promptshield_dark"] = go.layout.Template(template)
    pio.templates.default = "promptshield_dark"


def theme_css() -> str:
    """Static CSS; no user content is interpolated and no external resources loaded."""
    return r"""
<style>
:root {
    --ps-cyan: #41DCE5;
    --ps-surface: #111D30;
    --ps-card: #17263D;
    --ps-border: #294059;
    --ps-ink: #E8F2FF;
    --ps-muted: #9AB0CC;
}
.stApp {
    background:
        radial-gradient(circle at 74% -18%, rgba(65,220,229,0.075), transparent 37%),
        radial-gradient(circle at 9% 32%, rgba(165,139,250,0.055), transparent 33%),
        #080F1C;
}
[data-testid="stAppViewBlockContainer"] > .block-container {
    max-width: 1450px;
    padding-top: 1.6rem;
    padding-bottom: 3rem;
}
/* Native app sidebar and navigation */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0A1628, #0B1525 62%, #0A1321);
    border-right: 1px solid #294059;
}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: .9rem;
}
.ps-sidebar-brand {
    border: 1px solid #294059;
    border-radius: 15px;
    padding: 16px 14px;
    background: linear-gradient(145deg, rgba(65,220,229,.10), rgba(165,139,250,.07));
    margin: 8px 0 14px;
}
.ps-brand-row { display:flex; align-items:center; gap:11px; }
.ps-brand-icon {
    display:flex; align-items:center; justify-content:center;
    width:41px; height:41px; flex:0 0 41px;
    background:rgba(65,220,229,.13); border:1px solid rgba(65,220,229,.28);
    border-radius:12px; font-size:21px;
}
.ps-brand-name { font-size:1.15rem; font-weight:800; letter-spacing:.1px; color:#E8F2FF; }
.ps-brand-sub { color:#9AB0CC; font-size:.72rem; margin-top:2px; letter-spacing:.08em; }
.ps-sidebar-foot {
    margin-top: .7rem; padding: .8rem 0 0; border-top:1px solid #294059;
    color:#9AB0CC; font-size:.76rem; line-height:1.55;
}
.ps-sidebar-foot strong {color:#46DAB0; font-weight:600;}
/* Navigation alignment v3: anchor text and icons to fixed pixel positions.
   Previous flex-only rules still left the contents centred in Streamlit's
   nested button markup. Absolute anchors are independent of label width. */
.ps-nav-caption {
    padding: 2px 12px 7px;
    color: #8EA3C2;
    font-size: .68rem;
    font-weight: 750;
    letter-spacing: .15em;
}
/* Keep the scope to our four page-navigation buttons. */
[data-testid="stSidebar"] [class*="st-key-ps_nav_"] button {
    position: relative !important;
    display: block !important;
    width: 100% !important;
    min-height: 43px !important;
    margin: 1px 0 !important;
    padding: 0 !important;
    border-radius: 10px !important;
    border: 1px solid transparent !important;
    background: transparent !important;
    color: #B5C3DA !important;
    box-shadow: none !important;
    font-size: .88rem !important;
    font-weight: 500 !important;
    text-align: left !important;
    transition: background-color .16s ease, border-color .16s ease, color .16s ease !important;
}
/* Key fix: position the markdown label at a FIXED offset from the button's
   left edge, instead of trying to adjust Streamlit's centred flex content. */
[data-testid="stSidebar"] [class*="st-key-ps_nav_"] button [data-testid="stMarkdownContainer"] {
    position: absolute !important;
    inset: 0 10px 0 54px !important;
    width: auto !important;
    min-width: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    display: flex !important;
    flex-direction: row !important;
    justify-content: flex-start !important;
    align-items: center !important;
    text-align: left !important;
    transform: none !important;
}
[data-testid="stSidebar"] [class*="st-key-ps_nav_"] button [data-testid="stMarkdownContainer"] p {
    position: static !important;
    display: block !important;
    flex: 0 1 auto !important;
    width: 100% !important;
    margin: 0 !important;
    padding: 0 !important;
    color: inherit !important;
    font-size: .88rem !important;
    font-weight: inherit !important;
    line-height: 1.25 !important;
    text-align: left !important;
    white-space: normal !important;
    transform: none !important;
}
/* The icons are anchored to the button itself, NOT placed inside a centred
   paragraph. All four have exactly the same x-position. */
[data-testid="stSidebar"] [class*="st-key-ps_nav_"] button::before {
    position: absolute !important;
    left: 17px !important;
    top: 50% !important;
    transform: translateY(-50%) !important;
    display: flex !important;
    justify-content: center !important;
    align-items: center !important;
    width: 22px !important;
    height: 22px !important;
    margin: 0 !important;
    font-family: "Segoe UI Symbol", "Arial Unicode MS", sans-serif;
    font-size: 1rem !important;
    font-weight: 400 !important;
    line-height: 1 !important;
    color: #A58BFA !important;
    pointer-events: none !important;
}
[data-testid="stSidebar"] .st-key-ps_nav_data_overview button::before { content: "▦"; }
[data-testid="stSidebar"] .st-key-ps_nav_analyze_a_prompt button::before { content: "⌕"; }
[data-testid="stSidebar"] .st-key-ps_nav_compare_models button::before { content: "▤"; }
[data-testid="stSidebar"] .st-key-ps_nav_inspect_model_behaviour button::before { content: "⬡"; }
/* Suppress any inherited icon on the paragraph from an older theme rule. */
[data-testid="stSidebar"] [class*="st-key-ps_nav_"] button p::before { content: none !important; }
[data-testid="stSidebar"] [class*="st-key-ps_nav_"] button:hover {
    background: rgba(153, 107, 230, .11) !important;
    border-color: rgba(165, 139, 250, .23) !important;
    color: #F3EEFF !important;
}
[data-testid="stSidebar"] [class*="st-key-ps_nav_"] button[kind="primary"],
[data-testid="stSidebar"] [class*="st-key-ps_nav_"] button[data-testid="baseButton-primary"] {
    background: linear-gradient(90deg, #4A287D 0%, #2B1F50 100%) !important;
    border-color: rgba(189, 154, 255, .32) !important;
    color: #F8F4FF !important;
    font-weight: 700 !important;
    box-shadow: 0 4px 15px rgba(99, 56, 170, .16) !important;
}
[data-testid="stSidebar"] [class*="st-key-ps_nav_"] button[kind="primary"]::before,
[data-testid="stSidebar"] [class*="st-key-ps_nav_"] button[data-testid="baseButton-primary"]::before {
    color: #EAD9FF !important;
}
[data-testid="stSidebar"] [class*="st-key-ps_nav_"] button[kind="primary"]:hover,
[data-testid="stSidebar"] [class*="st-key-ps_nav_"] button[data-testid="baseButton-primary"]:hover {
    background: linear-gradient(90deg, #5B3398 0%, #352462 100%) !important;
    border-color: rgba(208, 180, 255, .5) !important;
}
[data-testid="stSidebar"] [class*="st-key-ps_nav_"] button:focus-visible {
    outline: 2px solid #A58BFA !important;
    outline-offset: 2px !important;
}
/* Branded top hero */
.ps-hero {
    padding: 24px 26px 22px; margin: 3px 0 26px;
    background: linear-gradient(116deg, rgba(20,38,61,.94), rgba(16,29,50,.91) 62%, rgba(27,35,65,.91));
    border:1px solid #294059; border-radius:19px;
    position:relative; overflow:hidden;
    box-shadow: 0 12px 38px rgba(0,0,0,.14);
}
.ps-hero::after {
    content:""; pointer-events:none; position:absolute;
    width:310px; height:310px; border-radius:50%;
    right:-100px; top:-190px; border:35px solid rgba(65,220,229,.065);
}
.ps-topline {display:flex; gap:12px; flex-wrap:wrap; align-items:center; margin-bottom:12px;}
.ps-eyebrow {font-size:.72rem; font-weight:750; letter-spacing:.16em; color:#41DCE5;}
.ps-step {font-size:.72rem; color:#9AB0CC; letter-spacing:.10em;}
.ps-hero-title {font-size:clamp(1.8rem,3vw,2.55rem); color:#E8F2FF; font-weight:800; line-height:1.13; letter-spacing:-.035em;}
.ps-hero-title span {color:#41DCE5;}
.ps-hero-text {font-size:.93rem; max-width:700px; line-height:1.55; color:#A9BED9; margin-top:10px;}
.ps-hero-bottom {display:flex; gap:8px; flex-wrap:wrap; margin-top:18px;}
.ps-chip {display:inline-flex; align-items:center; gap:7px; font-size:.70rem; font-weight:650;
    text-transform:uppercase; letter-spacing:.055em; padding:7px 10px;
    border:1px solid #294059; background:rgba(8,15,28,.38);
    color:#B6CBE2; border-radius:100px;}
.ps-dot {display:inline-block; height:7px; width:7px; background:#46DAB0; border-radius:100%; box-shadow:0 0 9px rgba(70,218,176,.3);}
/* Metrics: high-contrast dashboard tiles */
[data-testid="stMetric"] {
    background: linear-gradient(155deg, #17263D, #101D30);
    border: 1px solid #294059; border-radius:14px;
    padding: 15px 17px 13px;
    min-height:114px;
    box-shadow:0 4px 14px rgba(0,0,0,.1);
}
[data-testid="stMetricLabel"] { color:#9AB0CC; }
[data-testid="stMetricValue"] {color:#E8F2FF; font-weight:760; letter-spacing:-.035em;}
[data-testid="stMetricDelta"] {font-weight:600;}
/* Native Streamlit components: avoid changing their internals */
[data-testid="stPlotlyChart"] {
    background:rgba(17,29,48,.66);
    border:1px solid #294059;
    border-radius:14px;
    padding:8px 8px 2px;
    overflow:hidden;
}
[data-testid="stDataFrame"] {
    border:1px solid #294059;
    border-radius:12px; overflow:hidden;
}
[data-testid="stAlert"] {border-radius:11px; border-width:1px;}
[data-testid="stCode"] {border-radius:11px; border:1px solid #294059;}
[data-testid="stExpander"] {border-color:#294059; border-radius:11px;}
[data-testid="stTabs"] [role="tablist"] {
    border-bottom:1px solid #294059; gap:.3rem;
}
[data-testid="stTabs"] button[role="tab"] {
    border-radius:10px 10px 0 0; padding:9px 15px; font-weight:600;
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    background:rgba(65,220,229,.075); color:#41DCE5;
}
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {
    border-radius:10px; font-weight:750;
}
.stButton > button, .stDownloadButton > button {border-radius:10px;}
/* Strong but restrained section hierarchy */
h1, h2, h3 {letter-spacing:-.027em;}
h2 {margin-top:.85rem;}
a {text-underline-offset:3px;}
@media (max-width: 720px) {
    [data-testid="stAppViewBlockContainer"] > .block-container {padding:1rem .85rem 2rem;}
    .ps-hero {padding:18px 18px 17px; border-radius:14px; margin-bottom:19px;}
    .ps-hero-text {font-size:.87rem;}
    [data-testid="stMetric"] {padding:11px; min-height:92px;}
}
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {scroll-behavior:auto !important; transition:none !important; animation:none !important;}
}
</style>
"""


def apply_streamlit_theme() -> None:
    """Inject static visual styles using Streamlit's HTML-capable Markdown."""
    import streamlit as st
    st.markdown(theme_css(), unsafe_allow_html=True)


def render_sidebar_brand() -> None:
    import streamlit as st
    st.sidebar.markdown(
        """<div class="ps-sidebar-brand">
<div class="ps-brand-row"><div class="ps-brand-icon" aria-hidden="true">🛡️</div>
<div><div class="ps-brand-name">PromptShield</div>
<div class="ps-brand-sub">AI SECURITY ANALYTICS</div></div></div></div>""",
        unsafe_allow_html=True,
    )


def _set_active_page(page: str) -> None:
    """Native button callback; Streamlit runs it before the next app render."""
    import streamlit as st
    st.session_state["ps_selected_page"] = page


def render_sidebar_navigation() -> str:
    """Display accessible, full-width sidebar navigation tiles.

    Only the navigation UI changes. The returned page names match the original
    app routing, so every data/model/experiment page remains untouched.
    """
    import streamlit as st

    # Show text labels only; CSS renders each icon in a fixed-width slot.
    # This prevents variable-width Unicode glyphs from shifting the text.
    pages = [
        "Data Overview",
        "Analyze a Prompt",
        "Compare Models",
        "Inspect Model Behaviour",
    ]
    names = set(pages)

    # Preserve the user's selected page when upgrading from st.sidebar.radio.
    if "ps_selected_page" not in st.session_state:
        previous = st.session_state.get("ps_current_page", "Data Overview")
        st.session_state["ps_selected_page"] = (
            previous if previous in names else "Data Overview"
        )
    if st.session_state["ps_selected_page"] not in names:
        st.session_state["ps_selected_page"] = "Data Overview"

    st.sidebar.markdown(
        '<div class="ps-nav-caption">WORKSPACE</div>',
        unsafe_allow_html=True,
    )
    for name in pages:
        st.sidebar.button(
            name,
            key=f"ps_nav_{name.lower().replace(' ', '_')}",
            type="primary" if st.session_state["ps_selected_page"] == name else "secondary",
            width="stretch",
            on_click=_set_active_page,
            args=(name,),
        )

    return st.session_state["ps_selected_page"]


def render_sidebar_footer() -> None:
    import streamlit as st
    st.sidebar.markdown(
        """<div class="ps-sidebar-foot"><strong>● Frozen model benchmark</strong><br>
Local inference · Original saved evidence · No dashboard retraining</div>""",
        unsafe_allow_html=True,
    )


def render_dashboard_hero(page: str) -> None:
    import streamlit as st
    step, section, message = PAGE_META.get(page, ("", "ANALYTICS", ""))
    # Only static, app-controlled strings become HTML. No prompt or dataset text.
    st.markdown(
        f"""<section class="ps-hero" aria-label="PromptShield application header">
<div class="ps-topline"><span class="ps-eyebrow">{escape(section)}</span>
<span class="ps-step">{escape(step)}</span></div>
<div class="ps-hero-title">PROMPT<span>SHIELD</span></div>
<div class="ps-hero-text">{escape(message)}</div>
<div class="ps-hero-bottom"><span class="ps-chip"><span class="ps-dot"></span>Frozen pipelines</span>
<span class="ps-chip">Read-only evidence</span><span class="ps-chip">On-device inference</span></div>
</section>""",
        unsafe_allow_html=True,
    )
