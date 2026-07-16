"""
utils/styling.py
-----------------
Theme CSS + small HTML-rendering helpers used across the sections:

    kpi_card(title, value, subtitle)   -> a metric card
    badge(kind, label)                 -> a small colored status pill
    risk_banner(risk_level, disease, probability) -> the big color-coded
                                          risk banner on the Risk Prediction page

Every color comes from config.THEME so the whole app re-skins from one
place. The sidebar gets explicit !important rules because Streamlit's
own [theme] block in .streamlit/config.toml also controls sidebar
background -- being explicit here removes any ambiguity about which wins.
"""

import streamlit as st

from config import THEME

# --------------------------------------------------------------------------
# Badge kind -> (background, text) color pulled from THEME
# --------------------------------------------------------------------------
_BADGE_COLORS = {
    "live": (THEME["low"], "#052E16"),
    "simulated": (THEME["moderate"], "#3A2A05"),
    "demo": (THEME["muted"], "#12161D"),
}

# Risk level -> THEME color key
_RISK_COLORS = {
    "low": THEME["low"],
    "moderate": THEME["moderate"],
    "high": THEME["high"],
}


def inject_global_css() -> None:
    css = f"""
    <style>
    :root {{
        --app-bg: {THEME['bg']};
        --app-card-bg: {THEME['card_bg']};
        --app-border: {THEME['border']};
        --app-primary: {THEME['primary']};
        --app-accent: {THEME['accent']};
        --app-text: {THEME['text']};
        --app-muted: {THEME['muted']};
        --app-low: {THEME['low']};
        --app-moderate: {THEME['moderate']};
        --app-high: {THEME['high']};
    }}

    .stApp {{
        background-color: var(--app-bg) !important;
        color: var(--app-text) !important;
    }}

    /* ---- Sidebar: explicit override, wins over any stray theme ---- */
    section[data-testid="stSidebar"] {{
        background-color: var(--app-bg) !important;
        border-right: 1px solid var(--app-border) !important;
    }}
    section[data-testid="stSidebar"] * {{
        color: var(--app-text) !important;
    }}
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {{
        color: var(--app-primary) !important;
    }}
    section[data-testid="stSidebar"] hr {{
        border-color: var(--app-border) !important;
    }}
    section[data-testid="stSidebar"] [data-testid="stAlert"] {{
        background-color: var(--app-card-bg) !important;
        border: 1px solid var(--app-border) !important;
        border-radius: 8px !important;
    }}

    h1 {{ color: var(--app-primary) !important; font-weight: 700 !important; }}
    h2, h3 {{ color: var(--app-accent) !important; }}
    h4, h5 {{ color: var(--app-primary) !important; }}
    a, a:visited {{ color: var(--app-primary) !important; }}

    /* Streamlit subheaders (st.subheader) render as h3 — give them a
       small accent bar on the left so section titles stand out from
       body copy, not just a color change */
    div[data-testid="stMarkdownContainer"] h3 {{
        border-left: 4px solid var(--app-accent);
        padding-left: 10px;
    }}

    .section-intro {{
        background-color: var(--app-card-bg);
        border: 1px solid var(--app-border);
        border-radius: 10px;
        padding: 14px 16px;
        color: var(--app-text);
        margin-bottom: 4px;
    }}

    div[data-testid="stMetric"] {{
        background-color: var(--app-card-bg) !important;
        border: 1px solid var(--app-border) !important;
        border-radius: 10px !important;
        padding: 12px 14px !important;
    }}

    .stButton > button {{
        background-color: var(--app-primary) !important;
        color: #0A0E14 !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }}
    .stButton > button:hover {{ opacity: 0.9; }}

    .stTextInput input, .stNumberInput input {{
        background-color: var(--app-card-bg) !important;
        color: var(--app-text) !important;
        border-color: var(--app-border) !important;
    }}

    div[data-testid="stDataFrame"] {{ background-color: var(--app-card-bg) !important; }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def kpi_card(title: str, value: str, subtitle: str = "", accent: str = None) -> None:
    """Renders a single KPI metric card (title / big value / small subtitle).

    `accent` colors the big value — pass a different THEME['palette'][i]
    per card in a row so neighboring KPIs don't all render the same color.
    Defaults to THEME['primary'] if not given.
    """
    color = accent or THEME["primary"]
    st.markdown(
        f"""
        <div style="
            background-color:{THEME['card_bg']};
            border:1px solid {THEME['border']};
            border-radius:10px;
            padding:14px 16px;
            min-height:96px;
        ">
            <div style="font-size:12.5px;color:{THEME['muted']};margin-bottom:6px;">{title}</div>
            <div style="font-size:22px;font-weight:600;color:{color};line-height:1.2;">{value}</div>
            <div style="font-size:11.5px;color:{THEME['slate']};margin-top:4px;">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def badge(kind: str, label: str) -> None:
    """Renders a small colored status pill. kind: 'live' | 'simulated' | 'demo'."""
    bg, text_color = _BADGE_COLORS.get(kind, _BADGE_COLORS["demo"])
    st.markdown(
        f"""
        <span style="
            display:inline-block;
            background-color:{bg};
            color:{text_color};
            font-size:12px;
            font-weight:600;
            padding:3px 12px;
            border-radius:999px;
        ">{label}</span>
        """,
        unsafe_allow_html=True,
    )


def risk_banner(risk_level: str, predicted_disease: str, predicted_probability: float) -> None:
    """Big color-coded banner for the top predicted condition."""
    color = _RISK_COLORS.get(risk_level, THEME["muted"])
    st.markdown(
        f"""
        <div style="
            background-color:{THEME['card_bg']};
            border-left:6px solid {color};
            border-radius:8px;
            padding:16px 18px;
        ">
            <div style="font-size:12.5px;color:{THEME['muted']};text-transform:uppercase;letter-spacing:0.04em;">
                {risk_level} risk
            </div>
            <div style="font-size:22px;font-weight:600;color:{THEME['text']};margin-top:4px;">
                {predicted_disease.title()}
            </div>
            <div style="font-size:14px;color:{color};margin-top:4px;font-weight:600;">
                {predicted_probability*100:.1f}% confidence
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
