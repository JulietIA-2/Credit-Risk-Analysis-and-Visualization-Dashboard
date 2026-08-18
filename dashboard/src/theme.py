"""Shared color palette and CSS injection — matches the wireframe mockups
so the real app looks identical to what's already been agreed on."""

import streamlit as st

BG = "#0A0D18"
CARD_BG = "#141830"
CARD_BG_ALT = "#171C38"
BORDER = "#242A48"
INDIGO = "#6C63F5"
TEAL = "#00D9A3"
AMBER = "#FFB800"
CORAL = "#FF5C6C"
BLUE = "#4FC3F7"
TEXT = "#F1F2F8"
TEXT_DIM = "#9195B5"
TEXT_DIMMER = "#5C6088"

PLOTLY_TEMPLATE = {
    "layout": {
        "paper_bgcolor": CARD_BG,
        "plot_bgcolor": CARD_BG,
        "font": {"color": TEXT_DIM, "family": "Inter, sans-serif", "size": 11},
        "xaxis": {"gridcolor": BORDER, "zerolinecolor": BORDER},
        "yaxis": {"gridcolor": BORDER, "zerolinecolor": BORDER},
        "legend": {"font": {"color": TEXT_DIM}},
        "margin": {"t": 30, "b": 30, "l": 40, "r": 20},
    }
}


def inject_css():
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
        html, body, [class*="css"] {{ font-family: 'Inter', -apple-system, sans-serif; }}

        .stApp {{ background-color: {BG}; }}
        section[data-testid="stSidebar"] {{ background-color: {BG}; border-right: 1px solid {BORDER}; }}

        /* Metric cards */
        div[data-testid="stMetric"] {{
            background-color: {CARD_BG}; border: 1px solid {BORDER}; border-radius: 12px;
            padding: 14px 16px; border-left: 3px solid {INDIGO};
        }}
        div[data-testid="stMetricLabel"] {{ color: {TEXT_DIMMER}; font-size: 11px; text-transform: uppercase; letter-spacing: 0.4px; }}
        div[data-testid="stMetricValue"] {{ font-weight: 800; }}

        /* Native bordered containers (st.container(border=True)) styled as cards */
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: {CARD_BG} !important; border-color: {BORDER} !important; border-radius: 12px !important;
        }}

        /* Headings */
        h1, h2, h3 {{ color: {TEXT}; font-weight: 700; }}
        p, .stMarkdown {{ color: {TEXT_DIM}; }}

        /* Sidebar page nav */
        [data-testid="stSidebarNav"] a {{
            border-radius: 8px; margin-bottom: 2px; color: {TEXT_DIM} !important; font-weight: 600; font-size: 13.5px;
        }}
        [data-testid="stSidebarNav"] a:hover {{ background-color: {CARD_BG_ALT}; }}
        [data-testid="stSidebarNav"] a[aria-current="page"] {{ background-color: {INDIGO} !important; color: white !important; }}

        /* Tabs */
        button[data-baseweb="tab"] {{ color: {TEXT_DIM}; }}
        button[data-baseweb="tab"][aria-selected="true"] {{ color: {INDIGO}; border-bottom-color: {INDIGO} !important; }}

        /* Buttons */
        div[data-testid="stFormSubmitButton"] button, .stButton button {{
            background-color: {INDIGO}; color: white; border: none; border-radius: 8px; font-weight: 600;
        }}

        .block-container {{ padding-top: 1.5rem; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_brand():
    """Consistent branded header at the top of the sidebar — Streamlit
    doesn't share layout across pages automatically, so each page calls
    this rather than relying on a persisted shell."""
    st.sidebar.markdown(
        f"""
        <div style="display:flex; align-items:center; gap:10px; padding:4px 4px 18px;">
            <div style="width:32px; height:32px; border-radius:8px;
                        background:linear-gradient(135deg,{INDIGO},#9B8CFF);
                        display:flex; align-items:center; justify-content:center;
                        font-weight:800; font-size:15px; color:white;">C</div>
            <div>
                <div style="font-size:13.5px; font-weight:700; color:{TEXT}; line-height:1.2;">CreditRisk</div>
                <div style="font-size:9px; letter-spacing:1px; color:{TEXT_DIMMER}; font-weight:700;">DISSERTATION PROJECT</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
